"""Review masked AOI frames and edit product/uncertain boxes in a local GUI."""
from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from common import DEFAULT_FRAMES, KINDS, LEGACY_LABELS, PHASE2_CLASSES, atomic_json, read_csv

COLORS = {"Cylinder": "#00e676", "Cuboid": "#66bb6a", "Pouch": "#26c6da",
          "Flat_Pack": "#ab47bc", "Irregular": "#ff7043", "Phone": "#42a5f5",
          "other_products": "#ffee58", "ignore": "#ff5252",
          "multi_item_ambiguous": "#ffca28", "reflection": "#b388ff"}
RULES = (
    "每件可辨商品分别紧贴可见边缘标框；先按主体结构选 Cylinder / Cuboid / Pouch / Flat_Pack / Irregular。\n"
    "other_products：确认是商品，但不属于前五类；旧 product 草稿暂放这里，需逐框复核。Phone 单独标。\n"
    "ignore / multi_item_ambiguous 所在帧暂不导出训练；reflection 是确认的倒影。无目标帧也需保存审核。"
)


class AnnotationApp:
    def __init__(self, root: tk.Tk, frames_dir: Path, rows: list[dict], start: int = 0,
                 parent: tk.Widget | None = None):
        self.root, self.frames_dir, self.rows = root, frames_dir, rows
        self.annotations = frames_dir / "annotations"
        self.drafts = frames_dir / "drafts"
        self.index = start
        self.boxes: list[dict] = []
        self.selected = -1
        self.mode = tk.StringVar(value="Cylinder")
        self.show_raw = tk.BooleanVar(value=False)
        self.status = tk.StringVar()
        self.dirty = False
        self.drag_mode = ""
        self.drag_start = (0.0, 0.0)
        self.drag_original = None
        self.scale = 1.0
        self.image = None
        self.photo = None
        self.loaded_path = None
        self.photo_key = None
        self.image_w = 1
        self.image_h = 1

        container = parent or root
        if parent is None:
            root.title("AOI product annotation")
            root.geometry("1390x900")
        toolbar = ttk.Frame(container)
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="Prev  P", command=lambda: self.navigate(-1)).pack(side="left")
        ttk.Button(toolbar, text="Save + Next  Ctrl+S", command=self.save_next).pack(side="left")
        ttk.Button(toolbar, text="Next  N", command=lambda: self.navigate(1)).pack(side="left")
        ttk.Button(toolbar, text="撤销审核", command=self.revoke_review).pack(side="left")
        ttk.Button(toolbar, text="Delete box  Del", command=self.delete_selected).pack(side="left")
        labelbar = ttk.Frame(container)
        labelbar.pack(fill="x", padx=6)
        labels = list(PHASE2_CLASSES) + ["ignore", "multi_item_ambiguous", "reflection"]
        for index, label in enumerate(labels):
            key = str(index + 1) if index < 9 else "0"
            ttk.Radiobutton(labelbar, text=f"{key}: {label}", variable=self.mode, value=label,
                            command=lambda value=label: self.choose_label(value)).pack(side="left")
        ttk.Checkbutton(toolbar, text="View raw frame", variable=self.show_raw, command=self.render).pack(side="left")
        ttk.Label(container, text=RULES, justify="left").pack(anchor="w", padx=8)
        ttk.Label(container, textvariable=self.status).pack(anchor="w", padx=8)
        self.canvas = tk.Canvas(container, background="#202020", cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Configure>", lambda _e: self.render())
        active = lambda: parent is None or parent.winfo_ismapped()
        root.bind("<Control-s>", lambda _e: self.save_next() if active() else None)
        root.bind("<Key-p>", lambda _e: self.navigate(-1) if active() else None)
        root.bind("<Key-n>", lambda _e: self.navigate(1) if active() else None)
        for index, label in enumerate(labels):
            key = str(index + 1) if index < 9 else "0"
            root.bind(f"<Key-{key}>", lambda _e, value=label: self.choose_label(value) if active() else None)
        root.bind("<Delete>", lambda _e: self.delete_selected() if active() else None)
        if parent is None:
            root.protocol("WM_DELETE_WINDOW", self.close)
        self.load()

    def row_path(self, folder: str) -> Path:
        return self.frames_dir / folder / self.rows[self.index]["image"]

    def json_path(self, folder: Path) -> Path:
        return folder / (Path(self.rows[self.index]["image"]).stem + ".json")

    def load(self) -> None:
        name = self.rows[self.index]["image"]
        image_path = self.row_path("frames")
        with Image.open(image_path) as im:
            self.image_w, self.image_h = im.size
        reviewed = self.json_path(self.annotations)
        draft = self.json_path(self.drafts)
        source = reviewed if reviewed.is_file() else draft if draft.is_file() else None
        data = json.loads(source.read_text(encoding="utf-8-sig")) if source else {}
        self.phase2_review_required = bool(data.get("phase2_review_required"))
        self.boxes = []
        for shape in data.get("shapes", []):
            label = LEGACY_LABELS.get(shape.get("label"), shape.get("label"))
            if shape.get("label") in LEGACY_LABELS:
                self.phase2_review_required = True
            if label not in KINDS or len(shape.get("points", [])) != 2:
                continue
            (x1, y1), (x2, y2) = shape["points"]
            self.boxes.append({"label": label, "box": [float(x1), float(y1), float(x2), float(y2)]})
        self.selected = -1
        self.dirty = False
        self.loaded_path = None
        self.photo_key = None
        state = "reviewed" if reviewed.is_file() else "draft" if draft.is_file() else "unreviewed"
        if self.phase2_review_required:
            state += " / 七类待逐框复核"
        self.status.set(
            f"{self.index + 1}/{len(self.rows)}  {state}  {name}  "
            f"cabinet={self.rows[self.index].get('cabinet_id', '?')}  boxes={len(self.boxes)}"
        )
        self.render()

    def render(self) -> None:
        if not self.rows:
            return
        folder = "raw_frames" if self.show_raw.get() else "frames"
        path = self.row_path(folder)
        if not path.is_file():
            self.status.set(f"Missing image: {path}")
            return
        if self.loaded_path != path:
            with Image.open(path) as im:
                self.image = im.convert("RGB")
            self.loaded_path = path
            self.photo_key = None
        cw = max(1, self.canvas.winfo_width() - 4)
        ch = max(1, self.canvas.winfo_height() - 4)
        self.scale = min(cw / self.image_w, ch / self.image_h, 1.0)
        sw = max(1, round(self.image_w * self.scale))
        sh = max(1, round(self.image_h * self.scale))
        key = (path, sw, sh)
        if self.photo_key != key:
            resized = self.image.resize((sw, sh), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(resized)
            self.photo_key = key
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for i, item in enumerate(self.boxes):
            x1, y1, x2, y2 = [v * self.scale for v in item["box"]]
            color = COLORS[item["label"]]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=3 if i == self.selected else 2)
            self.canvas.create_text(x1 + 2, y1 + 2, text=item["label"], fill=color, anchor="nw")
            if i == self.selected:
                for x, y in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                    self.canvas.create_rectangle(x - 4, y - 4, x + 4, y + 4, fill=color)

    def point(self, event) -> tuple[float, float]:
        return (max(0.0, min(self.image_w, event.x / self.scale)),
                max(0.0, min(self.image_h, event.y / self.scale)))

    def hit(self, x: float, y: float) -> tuple[int, str]:
        radius = 9 / self.scale
        for i in range(len(self.boxes) - 1, -1, -1):
            x1, y1, x2, y2 = self.boxes[i]["box"]
            for corner, px, py in [("nw", x1, y1), ("ne", x2, y1), ("sw", x1, y2), ("se", x2, y2)]:
                if abs(x - px) <= radius and abs(y - py) <= radius:
                    return i, corner
            if x1 <= x <= x2 and y1 <= y <= y2:
                return i, "move"
        return -1, "draw"

    def on_press(self, event) -> None:
        x, y = self.point(event)
        i, action = self.hit(x, y)
        self.drag_start = x, y
        self.drag_mode = action
        self.selected = i
        if action == "draw":
            self.boxes.append({"label": self.mode.get(), "box": [x, y, x, y]})
            self.selected = len(self.boxes) - 1
        self.drag_original = self.boxes[self.selected]["box"].copy()
        self.render()

    def on_drag(self, event) -> None:
        if self.selected < 0 or not self.drag_original:
            return
        x, y = self.point(event)
        sx, sy = self.drag_start
        x1, y1, x2, y2 = self.drag_original
        action = self.drag_mode
        if action == "draw":
            coords = [min(sx, x), min(sy, y), max(sx, x), max(sy, y)]
        elif action == "move":
            dx = max(-x1, min(self.image_w - x2, x - sx))
            dy = max(-y1, min(self.image_h - y2, y - sy))
            coords = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        else:
            coords = [x1, y1, x2, y2]
            if "w" in action:
                coords[0] = min(x, x2 - 2)
            if "e" in action:
                coords[2] = max(x, x1 + 2)
            if "n" in action:
                coords[1] = min(y, y2 - 2)
            if "s" in action:
                coords[3] = max(y, y1 + 2)
            coords = [max(0, coords[0]), max(0, coords[1]),
                      min(self.image_w, coords[2]), min(self.image_h, coords[3])]
        self.boxes[self.selected]["box"] = coords
        self.dirty = True
        self.render()

    def on_release(self, _event) -> None:
        if self.selected < 0:
            return
        x1, y1, x2, y2 = self.boxes[self.selected]["box"]
        if x2 - x1 < 4 or y2 - y1 < 4:
            if self.drag_mode == "draw":
                self.boxes.pop(self.selected)
            self.selected = -1
        else:
            self.dirty = True
        self.render()

    def choose_label(self, label: str) -> None:
        self.mode.set(label)
        if self.selected >= 0:
            self.boxes[self.selected]["label"] = label
            self.dirty = True
            self.render()

    def delete_selected(self) -> None:
        if self.selected >= 0:
            self.boxes.pop(self.selected)
            self.selected = -1
            self.dirty = True
            self.render()

    def save(self) -> bool:
        shapes = [
            {"label": item["label"], "points": [
                [round(item["box"][0], 2), round(item["box"][1], 2)],
                [round(item["box"][2], 2), round(item["box"][3], 2)]
            ], "shape_type": "rectangle"}
            for item in self.boxes
        ]
        payload = {
            "imagePath": self.rows[self.index]["image"],
            "imageWidth": self.image_w, "imageHeight": self.image_h,
            "reviewed": True, "annotation_schema_version": 3,
            "phase2_reviewed": True, "shapes": shapes,
        }
        atomic_json(self.json_path(self.annotations), payload)
        self.json_path(self.drafts).unlink(missing_ok=True)
        self.load()
        return True

    def save_next(self) -> None:
        if self.save() and self.index < len(self.rows) - 1:
            self.index += 1
            self.load()

    def revoke_review(self) -> None:
        """Remove the active human review so the frame returns to the review queue."""
        if self.dirty and not messagebox.askyesno(
            "Unsaved edits", "当前帧有未保存修改。撤销审核并丢弃这些修改？"
        ):
            return
        reviewed = self.json_path(self.annotations)
        if not reviewed.is_file():
            messagebox.showinfo("未撤销", "当前帧没有已保存的人工审核标注。")
            return
        draft = self.json_path(self.drafts)
        if not messagebox.askyesno(
            "撤销审核",
            "撤销当前帧的人工审核标注，并保留其框为待复核草稿？",
        ):
            return
        data = json.loads(reviewed.read_text(encoding="utf-8-sig"))
        data["reviewed"] = False
        data["phase2_reviewed"] = False
        data["phase2_review_required"] = True
        atomic_json(draft, data)
        reviewed.unlink()
        self.load()
        messagebox.showinfo(
            "已撤销审核",
            "当前帧已回到未审核状态；重新勾选“仅未审核”即可再次加载。",
        )

    def navigate(self, delta: int) -> None:
        if self.dirty and not messagebox.askyesno("Unsaved edits", "Discard edits to this frame?"):
            return
        new_index = self.index + delta
        if 0 <= new_index < len(self.rows):
            self.index = new_index
            self.load()

    def close(self) -> None:
        if not self.dirty or messagebox.askyesno("Unsaved edits", "Close without saving edits?"):
            self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--cabinet", help="Only show this cabinet")
    parser.add_argument("--start", type=int, default=0, help="Zero-based starting row")
    parser.add_argument("--only-unreviewed", action="store_true")
    parser.add_argument("--candidate-csv", type=Path,
                        help="Review only images listed in a candidate manifest")
    args = parser.parse_args()
    rows = read_csv(args.frames_dir / "frames.csv")
    candidate_csv = args.candidate_csv
    if candidate_csv:
        candidate_rows = read_csv(candidate_csv)
        candidate_images = {row["image"] for row in candidate_rows}
        rows = [row for row in rows if row["image"] in candidate_images]
    if args.cabinet:
        rows = [r for r in rows if r["cabinet_id"] == args.cabinet]
    if args.only_unreviewed:
        rows = [r for r in rows if not (args.frames_dir / "annotations" / (Path(r["image"]).stem + ".json")).is_file()]
    if not rows:
        parser.error("No matching frames")
    if not 0 <= args.start < len(rows):
        parser.error("--start is outside the selected frame list")
    root = tk.Tk()
    AnnotationApp(root, args.frames_dir.resolve(), rows, args.start)
    root.mainloop()


if __name__ == "__main__":
    main()
