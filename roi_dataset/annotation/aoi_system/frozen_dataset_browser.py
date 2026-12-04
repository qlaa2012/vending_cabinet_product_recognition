"""Browse the delivered YOLO ROI datasets without extracted-frame caches."""
from __future__ import annotations

import csv
import tkinter as tk
from collections import Counter
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

DATA_ROOT = Path(__file__).resolve().parents[3] / "roi_dataset/datasets"
DATASETS = (
    ("域内", "roi_6class_domain_fixed400test200val_20261123"),
    ("域外", "roi_external_test_469imgs_20261123"),
)
CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")
COLORS = ("#00e676", "#66bb6a", "#26c6da", "#ab47bc", "#ff7043", "#42a5f5")


def scan_dataset(root: Path = DATA_ROOT) -> list[dict]:
    """Resolve each exported image against its matching YOLO label."""
    records = []
    for domain, dirname in DATASETS:
        directory = root / dirname
        manifest = directory / "export_manifest.csv"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing training-library manifest: {manifest}")
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                split = row["split"]
                image = directory / "images" / split / row["image"]
                label = directory / "labels" / split / (Path(row["image"]).stem + ".txt")
                if not image.is_file() or not label.is_file():
                    raise FileNotFoundError(f"Missing training-library image or label: {image} / {label}")
                boxes = []
                for line in label.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5 or not 0 <= int(parts[0]) < len(CLASSES):
                        raise ValueError(f"Invalid YOLO label: {label}")
                    boxes.append((int(parts[0]), *(float(v) for v in parts[1:])))
                records.append({"domain": domain, "split": split, "cabinet": row["cabinet_id"],
                                "image": image, "label": label, "boxes": boxes})
    return records


class FrozenDatasetPanel:
    """Read-only inspection of the exact images and labels used for training/testing."""

    def __init__(self, parent: ttk.Frame, root: Path = DATA_ROOT):
        self.parent = parent
        self.root = root
        self.records = []
        self.visible = []
        self.photo = None
        self.scope = tk.StringVar(value="全部")
        self.split = tk.StringVar(value="全部")
        self.cabinet = tk.StringVar(value="全部")
        self.category = tk.StringVar(value="全部")
        self.status = tk.StringVar(value="等待加载训练库")
        bar = ttk.Frame(parent)
        bar.pack(fill="x", padx=8, pady=6)
        for label, variable, choices, width in (
            ("数据域", self.scope, ("全部", "域内", "域外"), 8),
            ("划分", self.split, ("全部", "train", "val", "test"), 8),
            ("类别", self.category, ("全部", "无目标框", *CLASSES), 15),
        ):
            ttk.Label(bar, text=label).pack(side="left", padx=(8, 2))
            box = ttk.Combobox(bar, textvariable=variable, values=choices, width=width, state="readonly")
            box.pack(side="left")
            box.bind("<<ComboboxSelected>>", lambda _event: self.filter_records())
        ttk.Label(bar, text="柜号").pack(side="left", padx=(8, 2))
        self.cabinet_box = ttk.Combobox(bar, textvariable=self.cabinet, values=("全部",), width=30, state="readonly")
        self.cabinet_box.pack(side="left")
        self.cabinet_box.bind("<<ComboboxSelected>>", lambda _event: self.filter_records())
        ttk.Button(bar, text="刷新训练库", command=self.reload).pack(side="left", padx=10)
        ttk.Label(parent, textvariable=self.status).pack(anchor="w", padx=12)
        content = ttk.Frame(parent)
        content.pack(fill="both", expand=True, padx=8, pady=6)
        self.listbox = tk.Listbox(content, width=75, exportselection=False)
        self.listbox.pack(side="left", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.show_selection)
        self.canvas = tk.Canvas(content, background="#202020")
        self.canvas.pack(side="left", fill="both", expand=True, padx=8)
        self.canvas.bind("<Configure>", lambda _event: self.show_selection())
        self.reload()

    def reload(self) -> None:
        try:
            self.records = scan_dataset(self.root)
        except (FileNotFoundError, ValueError) as exc:
            self.records = []
            self.visible = []
            self.listbox.delete(0, "end")
            self.status.set(str(exc))
            return
        self.cabinet_box["values"] = ["全部", *sorted({r["cabinet"] for r in self.records})]
        if self.cabinet.get() not in self.cabinet_box["values"]:
            self.cabinet.set("全部")
        self.filter_records()

    def filter_records(self) -> None:
        self.visible = [r for r in self.records
                        if (self.scope.get() == "全部" or r["domain"] == self.scope.get())
                        and (self.split.get() == "全部" or r["split"] == self.split.get())
                        and (self.cabinet.get() == "全部" or r["cabinet"] == self.cabinet.get())
                        and (self.category.get() == "全部" or
                             (self.category.get() == "无目标框" and not r["boxes"]) or
                             any(CLASSES[b[0]] == self.category.get() for b in r["boxes"]))]
        self.listbox.delete(0, "end")
        for r in self.visible:
            self.listbox.insert("end", f"{r['domain']} / {r['split']} / {r['cabinet']} / {r['image'].name}")
        counts = Counter((r["domain"], r["split"]) for r in self.visible)
        breakdown = "  ".join(f"{domain} {split}: {n}" for (domain, split), n in sorted(counts.items()))
        self.status.set(f"已加载 {len(self.records)} 张；当前 {len(self.visible)} 张。{breakdown}。只读浏览。")
        self.canvas.delete("all")
        if self.visible:
            self.listbox.selection_set(0)
            self.show_selection()

    def show_selection(self, _event=None) -> None:
        selected = self.listbox.curselection()
        if not selected or selected[0] >= len(self.visible):
            return
        record = self.visible[selected[0]]
        with Image.open(record["image"]) as source:
            original = source.convert("RGB")
        width, height = original.size
        cw = max(1, self.canvas.winfo_width() - 10)
        ch = max(1, self.canvas.winfo_height() - 10)
        scale = min(cw / width, ch / height, 1.0)
        shown = original.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for class_id, x, y, w, h in record["boxes"]:
            x1, y1 = (x - w / 2) * width * scale, (y - h / 2) * height * scale
            x2, y2 = (x + w / 2) * width * scale, (y + h / 2) * height * scale
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=COLORS[class_id], width=2)
            self.canvas.create_text(x1 + 2, y1 + 2, text=CLASSES[class_id], fill=COLORS[class_id], anchor="nw")
