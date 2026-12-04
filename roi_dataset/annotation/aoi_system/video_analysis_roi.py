"""Small view-specific polygon editor for analysis-only videos."""
from __future__ import annotations
import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
import cv2
from PIL import Image, ImageTk
from video_analysis import ROOT, stamp
from video_frames import read_video_frame


class AnalysisROIEditor(tk.Toplevel):
    def __init__(self, parent, video, existing, on_saved):
        super().__init__(parent)
        self.title("视频解析：检查 / 绘制柜内 ROI")
        self.geometry("1050x780")
        self.video, self.on_saved = Path(video), on_saved
        self.points, self.other_shapes, self.reference = [], [], None
        self.existing = Path(existing) if existing else None
        self.frame = None
        self.scale, self.offset = 1.0, (0, 0)
        self.position = tk.DoubleVar(value=0)
        self.label = tk.StringVar()
        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=8, pady=6)
        ttk.Label(controls, text="左键加点，右键撤销；沿真实柜内固定背景描边。灰色填充不参与推理。").pack(side="left")
        ttk.Button(controls, text="清空重画", command=self.clear).pack(side="right")
        ttk.Button(controls, text="保存并应用到选中视频", command=self.save).pack(side="right", padx=8)
        self.canvas = tk.Canvas(self, background="#222222", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8)
        self.canvas.bind("<Button-1>", self.add)
        self.canvas.bind("<Button-3>", self.undo)
        self.canvas.bind("<Configure>", lambda _e: self.render())
        timeline = ttk.Frame(self)
        timeline.pack(fill="x", padx=8, pady=8)
        ttk.Button(timeline, text="中间帧", command=self.middle).pack(side="left")
        self.slider = ttk.Scale(timeline, from_=0, to=1, variable=self.position)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.slider.bind("<ButtonRelease-1>", lambda _e: self.load(round(self.position.get())))
        ttk.Label(timeline, textvariable=self.label).pack(side="right")
        try:
            self.load(None)
            self.reference = (self.frame.shape[1], self.frame.shape[0])
            if self.existing and self.existing.is_file():
                from common import roi_polygons
                data = json.loads(self.existing.read_text(encoding="utf-8-sig"))
                polygons = roi_polygons(self.existing, *self.reference)
                self.points = polygons[0].astype(float).tolist()
                self.other_shapes = [{"label": "exclude", "shape_type": "polygon", "points": p.astype(float).tolist()} for p in polygons[1:]]
            self.render()
        except Exception as exc:
            messagebox.showerror("无法打开 ROI 编辑器", str(exc), parent=self)
            self.destroy()

    def load(self, index):
        self.frame, number, seconds, self.fps, self.count, _end = read_video_frame(self.video, frame_index=index)
        self.position.set(number)
        self.slider.configure(to=max(1, self.count - 1))
        self.label.set(f"{seconds:.2f}s  frame {number}/{self.count}")
        self.render()

    def middle(self):
        self.load(max(0, (self.count - 1) // 2))

    def clear(self):
        self.points, self.other_shapes = [], []
        self.render()

    def undo(self, _event=None):
        if self.points:
            self.points.pop()
            self.render()

    def add(self, event):
        x, y = (event.x - self.offset[0]) / self.scale, (event.y - self.offset[1]) / self.scale
        if 0 <= x < self.frame.shape[1] and 0 <= y < self.frame.shape[0]:
            self.points.append([round(x, 2), round(y, 2)])
            self.render()

    def render(self):
        if self.frame is None:
            return
        width, height = max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())
        h, w = self.frame.shape[:2]
        self.scale = min(width / w, height / h)
        size = max(1, round(w * self.scale)), max(1, round(h * self.scale))
        self.offset = ((width - size[0]) / 2, (height - size[1]) / 2)
        rgb = cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS), master=self)
        self.canvas.delete("all")
        self.canvas.create_image(*self.offset, anchor="nw", image=self.photo)
        for points, color in [(s["points"], "#ffaa00") for s in self.other_shapes] + [(self.points, "#ff4040")]:
            coords = [(x * self.scale + self.offset[0], y * self.scale + self.offset[1]) for x, y in points]
            if len(coords) >= 3:
                self.canvas.create_polygon(coords, outline=color, fill="", width=2)
            elif len(coords) == 2:
                self.canvas.create_line(coords, fill=color, width=2)
            for x, y in coords:
                self.canvas.create_oval(x-3, y-3, x+3, y+3, fill=color, outline=color)

    def save(self):
        if len(self.points) < 3:
            messagebox.showerror("ROI 至少3个点", "请沿柜内背景至少标出3个顶点。", parent=self)
            return
        folder = ROOT / "roi_dataset/resources/video_analysis_settings/rois"
        path = folder / f"{self.video.stem}_{stamp()}.json"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            data = {"imageWidth": self.reference[0], "imageHeight": self.reference[1],
                    "imagePath": str(self.video), "source_video": str(self.video),
                    "shapes": [{"label": "container", "shape_type": "polygon", "points": self.points}] + self.other_shapes}
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            self.on_saved(path)
            self.destroy()
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=self)
