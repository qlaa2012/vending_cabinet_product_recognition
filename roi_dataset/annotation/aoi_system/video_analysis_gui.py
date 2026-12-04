"""Dedicated video analysis tab; runs the existing local perception stack."""
from __future__ import annotations
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from video_analysis import (DEFAULT_CONFIG, DEFAULT_INPUT, DEFAULT_OUTPUT, WEIGHTS_ROOT,
                            absolute, discover_videos, display, load_configuration, stamp)
HERE = Path(__file__).resolve().parent
SETTINGS = HERE.parents[1] / "resources/video_analysis_settings/settings.json"


class VideoAnalysisPanel(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=10)
        self.pack(fill="both", expand=True)
        self.app, self.running, self.process = app, False, None
        self.events, self.cancel_requested = queue.Queue(), threading.Event()
        self.last_batch = None
        try:
            self.settings = json.loads(SETTINGS.read_text(encoding="utf-8-sig"))
            if not isinstance(self.settings, dict):
                self.settings = {}
            # Old saved paths refer to a different workspace. Only retain
            # settings that were written for this handoff layout.
            if self.settings.get("handoff_layout") != 2:
                self.settings = {}
        except (OSError, ValueError):
            self.settings = {}
        self.assignments = self.settings.get("roi_by_video", {})
        if not isinstance(self.assignments, dict):
            self.assignments = {}
        self.weights, self.rois, self.video_paths = {}, {}, {}
        defaults = {"input_dir": display(DEFAULT_INPUT), "output_dir": display(DEFAULT_OUTPUT),
                    "weights": "", "roi": "", "device": "0", "roi_conf": "0.15",
                    "hand_conf": "0.25", "sku_min_score": "-2000", "roi_imgsz": "960",
                    "frame_batch": "4", "roi_batch": "4", "motion_mode": "shadow"}
        self.values = {k: tk.StringVar(value=self.settings.get(k, v)) for k, v in defaults.items()}
        self.status = tk.StringVar(value="选择视频并指定对应柜子/视角的 ROI，然后开始解析。")
        self.build()
        self.refresh_weights()
        self.refresh_rois()
        self.refresh_videos()
        self.after(100, self.poll)

    def build(self):
        for label, key, chooser in (("视频目录", "input_dir", self.choose_input), ("输出目录", "output_dir", self.choose_output)):
            row = ttk.Frame(self)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label, width=12).pack(side="left")
            ttk.Entry(row, textvariable=self.values[key]).pack(side="left", fill="x", expand=True)
            ttk.Button(row, text="浏览", command=chooser).pack(side="left", padx=4)
        row = ttk.Frame(self)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="ROI 检测权重", width=12).pack(side="left")
        self.weight_box = ttk.Combobox(row, textvariable=self.values["weights"], width=60)
        self.weight_box.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="刷新权重", command=self.refresh_weights).pack(side="left", padx=3)
        ttk.Button(row, text="选择权重", command=self.choose_weight).pack(side="left")
        ttk.Label(row, text="设备").pack(side="left", padx=(10, 3))
        ttk.Entry(row, textvariable=self.values["device"], width=8).pack(side="left")
        ttk.Label(row, text="0 / cpu").pack(side="left", padx=4)
        options = ttk.LabelFrame(self, text="六类 ROI + 手部 + SKU 完整管线参数")
        options.pack(fill="x", pady=5)
        for label, key, width in (("商品阈值", "roi_conf", 6), ("手部阈值", "hand_conf", 6),
                                   ("SKU 最低分", "sku_min_score", 9), ("检测尺寸", "roi_imgsz", 6),
                                   ("帧批量", "frame_batch", 5), ("ROI 批量", "roi_batch", 5)):
            ttk.Label(options, text=label).pack(side="left", padx=(8, 2), pady=5)
            ttk.Entry(options, textvariable=self.values[key], width=width).pack(side="left")
        motion_row = ttk.Frame(self)
        motion_row.pack(fill="x", pady=3)
        ttk.Label(motion_row, text="运动证据").pack(side="left", padx=(8, 4))
        ttk.Combobox(motion_row, textvariable=self.values["motion_mode"],
                     values=("shadow", "soft", "off"), state="readonly", width=9).pack(side="left")
        ttk.Label(motion_row, text="shadow 仅记录；soft 降低静态背景候选权重；off 关闭").pack(side="left", padx=8)

        row = ttk.Frame(self)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="柜内区域 ROI").pack(side="left")
        self.roi_box = ttk.Combobox(row, textvariable=self.values["roi"], width=40)
        self.roi_box.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(row, text="绘制/检查 ROI", command=self.edit_roi).pack(side="left")
        ttk.Button(row, text="选择 JSON", command=self.choose_roi).pack(side="left", padx=3)
        ttk.Button(row, text="使用第1页当前柜 ROI", command=self.use_current_roi).pack(side="left")
        ttk.Button(row, text="赋给选中视频", command=self.assign_roi).pack(side="left", padx=4)
        ttk.Label(self, text="按 Ctrl / Shift 多选。不同柜子需分别指定 ROI；同尺寸不代表同一视角。权重必须为当前六类检测器。").pack(anchor="w")
        table = ttk.Frame(self)
        table.pack(fill="both", expand=True, pady=5)
        self.tree = ttk.Treeview(table, columns=("video", "roi", "status"), show="headings", selectmode="extended", height=9)
        for key, label, width in (("video", "待解析视频（相对视频目录）", 530), ("roi", "柜子/视角 ROI", 360), ("status", "状态", 170)):
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, minwidth=80)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scroll.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scroll.set)
        row = ttk.Frame(self)
        row.pack(fill="x", pady=3)
        ttk.Button(row, text="刷新视频", command=self.refresh_videos).pack(side="left")
        ttk.Button(row, text="打开视频目录", command=lambda: self.open_folder(self.values["input_dir"].get())).pack(side="left", padx=3)
        self.start_selected = ttk.Button(row, text="解析选中视频", command=lambda: self.start(False))
        self.start_selected.pack(side="left", padx=8)
        self.start_all = ttk.Button(row, text="解析目录全部视频", command=lambda: self.start(True))
        self.start_all.pack(side="left")
        ttk.Button(row, text="停止解析", command=self.cancel).pack(side="left", padx=8)
        results_row = ttk.Frame(self)
        results_row.pack(fill="x", pady=3)
        ttk.Label(results_row, text="解析完成后自动生成：时间戳文本 + 带检测框视频").pack(side="left")
        ttk.Button(results_row, text="打开本次结果", command=self.open_results).pack(side="right")
        ttk.Button(results_row, text="打开带框视频", command=self.open_video).pack(side="right", padx=5)
        ttk.Button(results_row, text="打开选中文本", command=self.open_text).pack(side="right", padx=5)
        review_row = ttk.Frame(self)
        review_row.pack(fill="x", pady=3)
        ttk.Button(review_row, text="逐帧检查 / 抽帧", command=self.open_frame_review).pack(side="left")
        ttk.Button(review_row, text="打开历史解析结果", command=lambda: self.open_frame_review(True)).pack(side="left", padx=6)
        ttk.Label(review_row, text="单帧前后翻看、跳转、查看预测详情；支持原图/带框图抽帧导出").pack(side="left", padx=6)
        ttk.Label(self, textvariable=self.status, wraplength=1250).pack(anchor="w", pady=3)
        ttk.Label(self, text="输出完整文本和带框视频：商品/手机、手部框、柜区轮廓与 SKU；按源帧对齐，视频不含音频。").pack(anchor="w")
        self.log = tk.Text(self, height=12, wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(4, 0))

    def append_log(self, value):
        self.log.configure(state="normal")
        self.log.insert("end", value + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def save_settings(self):
        data = {k: v.get() for k, v in self.values.items()}
        data["roi_by_video"] = self.assignments
        data["handoff_layout"] = 2
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        tmp = SETTINGS.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(SETTINGS)

    def refresh_videos(self):
        if self.running:
            return
        self.tree.delete(*self.tree.get_children())
        self.video_paths = {}
        root = absolute(self.values["input_dir"].get())
        for index, path in enumerate(discover_videos(root)):
            key = str(index)
            self.video_paths[key] = path
            roi = self.assignments.get(str(path), "")
            valid = bool(roi and absolute(roi).is_file())
            self.tree.insert("", "end", iid=key, values=(path.relative_to(root).as_posix(), Path(roi).name if roi else "未指定", "就绪" if valid else "待指定 ROI"))
        self.status.set(f"发现 {len(self.video_paths)} 个视频；{display(root)}")

    def refresh_weights(self):
        self.weights = {display(p): p.resolve() for p in sorted(WEIGHTS_ROOT.glob("*.pt")) if p.is_file()}
        selected = self.values["weights"].get().strip()
        if selected and absolute(selected).is_file():
            self.weights[selected] = absolute(selected)
        self.weight_box["values"] = list(self.weights)
        if not selected:
            try:
                self.values["weights"].set(display(load_configuration()["assets"]["roi_weights"]))
            except (OSError, ValueError, KeyError):
                if self.weights:
                    self.values["weights"].set(next(iter(self.weights)))

    def refresh_rois(self):
        self.rois = {p.name: p.resolve() for p in sorted(self.app.roi_dir.glob("*.json"))}
        self.roi_box["values"] = list(self.rois)

    def choose_input(self):
        value = filedialog.askdirectory(initialdir=str(absolute(self.values["input_dir"].get())), title="选择待解析视频目录")
        if value:
            self.values["input_dir"].set(display(value))
            self.refresh_videos()

    def choose_output(self):
        value = filedialog.askdirectory(initialdir=str(absolute(self.values["output_dir"].get())), title="选择解析输出目录")
        if value:
            self.values["output_dir"].set(display(value))

    def choose_weight(self):
        value = filedialog.askopenfilename(initialdir=str(WEIGHTS_ROOT), filetypes=[("PyTorch 权重", "*.pt")])
        if value:
            self.values["weights"].set(display(value))
            self.refresh_weights()

    def choose_roi(self):
        value = filedialog.askopenfilename(initialdir=str(self.app.roi_dir), filetypes=[("ROI JSON", "*.json")])
        if value:
            self.values["roi"].set(display(value))

    def use_current_roi(self):
        if self.app.dirty:
            messagebox.showerror("ROI 尚未保存", "请先在第1页保存当前 ROI。", parent=self)
            return
        from common import roi_file
        path = roi_file(self.app.roi_dir, *self.app.selected_key())
        if not path.is_file():
            messagebox.showerror("ROI 缺失", "请先在第1页保存对应柜子/视角 ROI，或选择 JSON。", parent=self)
            return
        self.values["roi"].set(display(path))

    def assign_roi(self):
        if self.running:
            return
        selected = self.tree.selection()
        raw = self.values["roi"].get().strip()
        path = self.rois.get(raw) or absolute(raw)
        if not selected or not raw or not path.is_file():
            messagebox.showerror("指定 ROI", "先选择视频，再选择对应视角的 ROI JSON。", parent=self)
            return
        for key in selected:
            self.assignments[str(self.video_paths[key])] = display(path)
            self.tree.set(key, "roi", path.name)
            self.tree.set(key, "status", "就绪")
        try:
            self.save_settings()
        except OSError as exc:
            self.append_log(f"[设置保存失败] {exc}")
        self.status.set(f"已为 {len(selected)} 个视频指定 {path.name}")

    def start(self, all_videos=False):
        if self.running or self.app.running:
            messagebox.showwarning("任务正在运行", "请等待当前任务结束，或先停止。", parent=self)
            return
        keys = tuple(self.video_paths) if all_videos else self.tree.selection()
        if not keys:
            messagebox.showerror("未选择视频", "将视频放入目录并刷新，然后选择待解析视频。", parent=self)
            return
        try:
            raw = self.values["weights"].get().strip()
            if not raw or not absolute(raw).is_file():
                raise ValueError("请选择本地训练的六类 ROI 权重。")
            videos = []
            for key in keys:
                video = self.video_paths[key]
                roi = self.assignments.get(str(video))
                if not roi or not absolute(roi).is_file():
                    raise ValueError(f"请先为视频指定柜子/视角 ROI：{video.name}")
                videos.append({"video": str(video), "roi": str(absolute(roi))})
            request = {"videos": videos, "weights": str(absolute(raw)),
                       "config": str(DEFAULT_CONFIG), "device": self.values["device"].get().strip()}
            for name in ("roi_conf", "hand_conf", "sku_min_score"):
                request[name] = float(self.values[name].get())
            request["motion_mode"] = self.values["motion_mode"].get()
            for name in ("roi_imgsz", "frame_batch", "roi_batch"):
                request[name] = int(self.values[name].get())
            batch = absolute(self.values["output_dir"].get()) / stamp()
            batch.mkdir(parents=True, exist_ok=False)
            request_path = batch / "request.json"
            request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            self.save_settings()
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法开始解析", str(exc), parent=self)
            return
        self.last_batch = batch
        self.running = True
        self.cancel_requested.clear()
        self.start_selected.configure(state="disabled")
        self.start_all.configure(state="disabled")
        self.status.set(f"正在解析 {len(videos)} 个视频；输出：{display(batch)}")
        self.append_log(f"[开始] {len(videos)} videos; weights={display(raw)}")
        for key in keys:
            self.tree.set(key, "status", "队列中")
        command = [sys.executable, "-B", "-u", str(HERE / "video_analysis.py"), "--request", str(request_path)]
        threading.Thread(target=self.worker, args=(command,), daemon=True).start()

    def worker(self, command):
        try:
            env = os.environ.copy()
            env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
            self.process = subprocess.Popen(command, cwd=str(HERE.parents[1]), stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
            if self.cancel_requested.is_set():
                self.process.terminate()
            for line in self.process.stdout:
                self.events.put(("log", line.rstrip()))
            self.events.put(("done", self.process.wait()))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "log":
                    self.append_log(payload)
                else:
                    self.running = False
                    self.process = None
                    cancelled = self.cancel_requested.is_set()
                    self.start_selected.configure(state="normal")
                    self.start_all.configure(state="normal")
                    self.finish_status(cancelled)
                    label = "已停止" if cancelled else ("解析完成" if kind == "done" and payload == 0 else "解析失败，请查看日志")
                    self.status.set(f"{label}；输出：{display(self.last_batch)}")
                    self.append_log(f"[{label}] {payload}")
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def finish_status(self, cancelled=False):
        path = self.last_batch / "batch_manifest.json"
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if cancelled:
                    data["status"] = "cancelled"
                    for item in data["videos"]:
                        if item["status"] in {"pending", "running", "rendering"}:
                            item["status"] = "cancelled"
                            phase = "render_status" if item.get("text_status") == "completed" else "text_status"
                            item[phase] = "cancelled"
                    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                labels = {"completed": "文本+视频完成", "render_failed": "文本完成/视频失败", "failed": "失败",
                          "cancelled": "已停止", "running": "中断", "rendering": "视频生成中断", "pending": "未开始"}
                by_video = {item["video"]: labels.get(item["status"], item["status"]) for item in data["videos"]}
                for key, video in self.video_paths.items():
                    if str(video) in by_video:
                        self.tree.set(key, "status", by_video[str(video)])
                return
            except (OSError, ValueError, KeyError) as exc:
                self.append_log(f"[读取清单失败] {exc}")
        for key in self.tree.get_children():
            if self.tree.set(key, "status") == "队列中":
                self.tree.set(key, "status", "已停止" if cancelled else "失败")

    def cancel(self):
        if not self.running:
            return
        self.cancel_requested.set()
        if self.process and self.process.poll() is None:
            self.process.terminate()
        self.status.set("正在停止解析，已完成的视频结果会保留。")

    def open_folder(self, value):
        try:
            path = absolute(value)
            path.mkdir(parents=True, exist_ok=True)
            os.startfile(str(path))
        except OSError as exc:
            messagebox.showerror("打开失败", str(exc), parent=self)

    def open_results(self):
        self.open_folder(self.last_batch or self.values["output_dir"].get())

    def open_text(self):
        self.open_artifact("text")

    def open_video(self):
        self.open_artifact("annotated_video")

    def open_artifact(self, kind):
        title = "文本" if kind == "text" else "带框视频"
        try:
            selected = self.tree.selection()
            if len(selected) != 1 or self.last_batch is None:
                raise ValueError("请选择一个本次已解析的视频。")
            manifest = json.loads((self.last_batch / "batch_manifest.json").read_text(encoding="utf-8"))
            video = str(self.video_paths[selected[0]])
            item = next((v for v in manifest["videos"] if v["video"] == video), None)
            phase = "text_status" if kind == "text" else "render_status"
            if not item or item.get(phase, item["status"]) != "completed" or not item.get(kind):
                raise ValueError(f"该视频的{title}尚未生成完成，请查看日志。")
            path = Path(item[kind])
            if not path.is_file():
                raise FileNotFoundError(f"结果文件不存在：{display(path)}")
            os.startfile(str(path))
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror(f"无法打开{title}", str(exc), parent=self)

    def open_frame_review(self, browse=False):
        try:
            item = None
            selected = self.tree.selection()
            if not browse and len(selected) == 1 and self.last_batch is not None:
                manifest = json.loads((self.last_batch / "batch_manifest.json").read_text(encoding="utf-8"))
                video = str(self.video_paths[selected[0]])
                item = next((v for v in manifest["videos"] if v["video"] == video), None)
                if not item or item.get("text_status", item["status"]) != "completed":
                    raise ValueError("该视频尚未完成逐帧解析，请先查看日志。")
                folder = Path(item["output"])
            else:
                chosen = filedialog.askdirectory(parent=self, initialdir=str(self.last_batch or absolute(self.values["output_dir"].get())),
                                                 title="选择单个视频的解析目录（包含summary.json和tracked_frames.jsonl）")
                if not chosen:
                    return
                folder = Path(chosen)
            from video_analysis_review import AnalysisFrameReview
            AnalysisFrameReview(self, folder, video=item["video"] if item else None, roi=item["roi"] if item else None)
        except Exception as exc:
            messagebox.showerror("无法打开逐帧检查", str(exc), parent=self)

    def edit_roi(self):
        if self.running:
            return
        keys = self.tree.selection()
        if not keys:
            messagebox.showerror("ROI", "请先选择视频。", parent=self)
            return
        from video_analysis_roi import AnalysisROIEditor
        video = self.video_paths[keys[0]]
        existing = self.assignments.get(str(video))
        def saved(path):
            self.values["roi"].set(display(path))
            self.tree.selection_set(keys)
            self.assign_roi()
        AnalysisROIEditor(self, video, absolute(existing) if existing else None, saved)
