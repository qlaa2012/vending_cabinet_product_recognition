"""Prediction frame review and image export for the analysis tab."""
from __future__ import annotations
import json
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk
from video_analysis import absolute, display, stamp
from video_analysis_frames import PredictionFrames, export_frames
from video_analysis_render import overlay_frame


class AnalysisFrameReview(tk.Toplevel):
    def __init__(self, parent, result_dir, video=None, roi=None):
        self.source = PredictionFrames(result_dir, video, roi)
        super().__init__(parent)
        self.title("模型视频解析 · 逐帧检查 / 抽帧")
        self.geometry("1380x900")
        self.minsize(950, 700)
        self.frame = self.prediction = self.photo = None
        self.index = 0
        self.events, self.cancelled = queue.Queue(), threading.Event()
        self.exporting = self.closing = False
        self.output_root = tk.StringVar(value=display(self.source.result_dir / "review_frames"))
        self.show_boxes = tk.BooleanVar(value=True)
        self.full_size = tk.BooleanVar(value=False)
        self.position = tk.DoubleVar(value=0)
        self.jump_index = tk.StringVar(value="0")
        self.start_frame = tk.StringVar(value="0")
        self.end_frame = tk.StringVar(value=str(self.source.count - 1))
        self.stride = tk.StringVar(value="1")
        self.content = tk.StringVar(value="带框图")
        self.status = tk.StringVar()
        self.export_status = tk.StringVar(value="每次导出新建子目录；帧号从0开始，起止帧均包含。")
        self.last_export = None
        self.poll_id = self.resize_id = None
        self.build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<Destroy>", self.on_destroy, add="+")
        self.bind("<Left>", lambda e: self.arrow(e, -1))
        self.bind("<Right>", lambda e: self.arrow(e, 1))
        self.bind("<Home>", lambda e: self.edge(e, 0))
        self.bind("<End>", lambda e: self.edge(e, self.source.count - 1))
        try:
            if not self.load(0):
                raise RuntimeError("无法读取首帧，请检查源视频与解析结果是否对应。")
        except Exception:
            self.destroy()
            raise
        self.poll_id = self.after(100, self.poll)

    def build(self):
        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text=f"{self.source.video.name}   共 {self.source.count} 帧", wraplength=1000).pack(side="left")
        ttk.Checkbutton(top, text="显示预测框", variable=self.show_boxes, command=self.redraw).pack(side="right", padx=6)
        ttk.Checkbutton(top, text="原始尺寸（可滚动）", variable=self.full_size, command=self.render).pack(side="right")
        controls = ttk.Frame(self, padding=6)
        controls.pack(fill="x")
        for label, action in (("首帧", lambda: self.load(0)), ("上一帧 ←", lambda: self.step(-1)),
                              ("下一帧 →", lambda: self.step(1)), ("末帧", lambda: self.load(self.source.count - 1))):
            ttk.Button(controls, text=label, command=action).pack(side="left", padx=2)
        ttk.Label(controls, text="跳转帧号").pack(side="left", padx=(12, 3))
        entry = ttk.Entry(controls, textvariable=self.jump_index, width=9)
        entry.pack(side="left")
        entry.bind("<Return>", lambda e: self.jump())
        ttk.Button(controls, text="跳转", command=self.jump).pack(side="left", padx=3)
        ttk.Label(controls, textvariable=self.status).pack(side="right")
        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=6)
        visual = ttk.Frame(panes)
        detail = ttk.Frame(panes)
        panes.add(visual, weight=4)
        panes.add(detail, weight=2)
        self.canvas = tk.Canvas(visual, background="#222222", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        xs = ttk.Scrollbar(visual, orient="horizontal", command=self.canvas.xview)
        ys = ttk.Scrollbar(visual, orient="vertical", command=self.canvas.yview)
        xs.grid(row=1, column=0, sticky="ew")
        ys.grid(row=0, column=1, sticky="ns")
        visual.rowconfigure(0, weight=1)
        visual.columnconfigure(0, weight=1)
        self.canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        self.canvas.bind("<Configure>", self.schedule_render)
        ttk.Label(detail, text="当前帧预测（源帧时间；不重新推理）").pack(anchor="w")
        self.details = tk.Text(detail, wrap="word", width=42, state="disabled")
        scroll = ttk.Scrollbar(detail, orient="vertical", command=self.details.yview)
        self.details.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.details.pack(fill="both", expand=True)
        timeline = ttk.Scale(self, from_=0, to=max(1, self.source.count - 1), variable=self.position)
        timeline.pack(fill="x", padx=12, pady=6)
        timeline.bind("<ButtonRelease-1>", lambda e: self.load(round(self.position.get())))
        options = ttk.LabelFrame(self, text="抽帧导出（复用已有预测，保留源分辨率）", padding=6)
        options.pack(fill="x", padx=6, pady=6)
        row = ttk.Frame(options)
        row.pack(fill="x")
        for label, variable in (("起始帧", self.start_frame), ("结束帧", self.end_frame), ("每N帧取1张", self.stride)):
            ttk.Label(row, text=label).pack(side="left", padx=(6, 3))
            ttk.Entry(row, textvariable=variable, width=8).pack(side="left")
        ttk.Combobox(row, textvariable=self.content, values=("带框图", "原图", "原图+带框图"), state="readonly", width=14).pack(side="left", padx=8)
        ttk.Button(row, text="当前帧设为起点", command=lambda: self.start_frame.set(str(self.index))).pack(side="left", padx=3)
        ttk.Button(row, text="当前帧设为终点", command=lambda: self.end_frame.set(str(self.index))).pack(side="left")
        row = ttk.Frame(options)
        row.pack(fill="x", pady=6)
        ttk.Label(row, text="输出目录").pack(side="left")
        ttk.Entry(row, textvariable=self.output_root).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row, text="选择目录", command=self.choose_output).pack(side="left")
        row = ttk.Frame(options)
        row.pack(fill="x")
        self.save_current_button = ttk.Button(row, text="保存当前帧", command=lambda: self.start_export(current=True))
        self.save_current_button.pack(side="left")
        self.export_button = ttk.Button(row, text="按设置抽帧", command=self.start_export)
        self.export_button.pack(side="left", padx=6)
        ttk.Button(row, text="停止导出", command=self.cancelled.set).pack(side="left")
        ttk.Button(row, text="打开导出目录", command=self.open_export).pack(side="left", padx=6)
        ttk.Label(row, textvariable=self.export_status, wraplength=720).pack(side="left", padx=6)

    def arrow(self, event, delta):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return
        self.step(delta)
        return "break"

    def edge(self, event, index):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Text)):
            return
        self.load(index)
        return "break"

    def step(self, delta):
        self.load(max(0, min(self.source.count - 1, self.index + delta)))

    def jump(self):
        try:
            index = int(self.jump_index.get())
            if not 0 <= index < self.source.count:
                raise ValueError(f"帧号范围：0 到 {self.source.count - 1}")
        except ValueError as exc:
            messagebox.showerror("帧号无效", str(exc), parent=self)
            return
        self.load(index)

    def load(self, index):
        try:
            frame, row = self.source.read(index)
            self.frame, self.prediction, self.index = frame, row, index
            self.position.set(index)
            self.jump_index.set(str(index))
            self.status.set(f"帧 {index}/{self.source.count - 1}   源时间 {row['timestamp_s']:.6f}s")
            self.details.configure(state="normal")
            self.details.delete("1.0", "end")
            self.details.insert("end", json.dumps(row, ensure_ascii=False, indent=2))
            self.details.configure(state="disabled")
            self.redraw()
            return True
        except Exception as exc:
            self.position.set(self.index)
            self.jump_index.set(str(self.index))
            messagebox.showerror("无法读取精确帧", str(exc), parent=self)
            return False

    def redraw(self):
        if self.frame is not None:
            self.display_frame = overlay_frame(self.frame, self.prediction, self.source.polygons) if self.show_boxes.get() else self.frame
            self.render()

    def schedule_render(self, _event=None):
        if self.resize_id:
            self.after_cancel(self.resize_id)
        self.resize_id = self.after(75, self.render)

    def render(self):
        self.resize_id = None
        if self.frame is None:
            return
        width, height = self.source.width, self.source.height
        if not self.full_size.get():
            ratio = min(max(1, self.canvas.winfo_width()) / width, max(1, self.canvas.winfo_height()) / height)
            width, height = max(1, round(width * ratio)), max(1, round(height * ratio))
        image = Image.fromarray(cv2.cvtColor(self.display_frame, cv2.COLOR_BGR2RGB))
        if image.size != (width, height):
            image = image.resize((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image, master=self)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, width, height))

    def choose_output(self):
        path = filedialog.askdirectory(parent=self, initialdir=str(self.source.result_dir), title="选择抽帧输出根目录")
        if path:
            self.output_root.set(display(path))

    def start_export(self, current=False):
        if self.exporting:
            return
        try:
            start, end, step = (self.index, self.index, 1) if current else (int(self.start_frame.get()), int(self.end_frame.get()), int(self.stride.get()))
            if step <= 0 or not 0 <= start <= end < self.source.count:
                raise ValueError(f"起止范围为0到{self.source.count - 1}，间隔必须是正整数。")
            if not self.output_root.get().strip():
                raise ValueError("请选择输出目录。")
            output = absolute(self.output_root.get()) / ("frames_" + stamp())
            content = {"带框图": "boxed", "原图": "original", "原图+带框图": "both"}[self.content.get()]
        except (ValueError, KeyError) as exc:
            messagebox.showerror("无法抽帧", str(exc), parent=self)
            return
        self.exporting = True
        self.cancelled.clear()
        self.last_export = output
        self.save_current_button.configure(state="disabled")
        self.export_button.configure(state="disabled")
        self.export_status.set(f"准备导出 {len(range(start, end + 1, step))} 帧…")
        args = (str(self.source.result_dir), str(output), str(self.source.video), str(self.source.roi), start, end, step, content)
        threading.Thread(target=self.export_worker, args=args, daemon=True).start()

    def export_worker(self, result, output, video, roi, start, end, step, content):
        try:
            def progress(done, total):
                if done == total or done % 10 == 0:
                    self.events.put(("progress", (done, total)))
            manifest = export_frames(result, output, video=video, roi=roi, start=start, end=end, step=step,
                                     content=content, cancel=self.cancelled, progress=progress)
            self.events.put(("done", manifest))
        except Exception as exc:
            self.events.put(("error", f"{type(exc).__name__}: {exc}"))

    def poll(self):
        self.poll_id = None
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "progress":
                    self.export_status.set(f"正在导出 {value[0]}/{value[1]} 帧")
                else:
                    self.exporting = False
                    self.save_current_button.configure(state="normal")
                    self.export_button.configure(state="normal")
                    if kind == "error":
                        self.export_status.set("导出失败：" + value)
                    else:
                        label = "导出完成" if value["status"] == "completed" else "已停止，保留已导出帧"
                        self.export_status.set(f"{label}：{value['exported_frames']}/{value['requested_frames']} 帧")
                    if self.closing:
                        self.destroy()
                        return
        except queue.Empty:
            pass
        self.poll_id = self.after(100, self.poll)

    def open_export(self):
        path = self.last_export or absolute(self.output_root.get())
        try:
            if not path.is_dir():
                raise FileNotFoundError("尚无导出目录，请先抽帧。")
            os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror("打开失败", str(exc), parent=self)

    def close(self):
        if self.exporting:
            self.closing = True
            self.cancelled.set()
            self.export_status.set("正在停止导出并关闭…")
        else:
            self.destroy()

    def on_destroy(self, event):
        if event.widget is self:
            self.cancelled.set()
            self.source.close()
            for callback in (self.poll_id, self.resize_id):
                if callback:
                    self.after_cancel(callback)
