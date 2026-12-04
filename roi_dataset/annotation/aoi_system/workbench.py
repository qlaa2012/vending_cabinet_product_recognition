"""Single-window AOI workbench: cabinet ROI, frame review, and YOLO workflow."""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from annotate import AnnotationApp
from common import DEFAULT_FRAMES, DEFAULT_ROIS, DEFAULT_VIDEOS, atomic_json, read_csv, roi_file
from dataset_library import read_optional
from external_test_policy import external_test_cabinets
from frozen_dataset_browser import FrozenDatasetPanel
from roi_setup import available_videos
from reviewed_annotations import reviewed_labels
from video_frames import read_video_frame
from video_analysis_gui import VideoAnalysisPanel

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
DATA_ROOT = PROJECT_ROOT / "roi_dataset"
TRAINING_ROOT = PROJECT_ROOT / "roi_detection"
REVIEW_ALL_CABINETS = "全部柜子"
REVIEW_ALL_CLASSES = "全部类别"
REVIEW_EMPTY_FRAMES = "无目标框"
REVIEW_EXTERNAL_SCOPE = "永久外测柜"
REVIEW_DEVELOPMENT_SCOPE = "非外测柜"


def project_display_path(path: Path) -> str:
    """Show project files without the long Windows/WSL workspace prefix."""
    path = path.expanduser().resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def project_input_path(value: str) -> Path:
    """Resolve GUI paths against the project, independent of the launch directory."""
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


class Workbench:
    def __init__(self, root: tk.Tk, videos_root: Path, roi_dir: Path, frames_dir: Path):
        self.root = root
        self.videos_root = videos_root.resolve()
        self.roi_dir = roi_dir.resolve()
        self.frames_dir = frames_dir.resolve()
        self.groups = available_videos(self.videos_root / "source_manifest.csv", self.videos_root)
        self.external_test_cabinets = external_test_cabinets()
        self.cabinets = self.discover_cabinets()
        self.cabinet = ""
        self.camera = tk.StringVar(value="main")
        self.video_name = tk.StringVar()
        self.time_sec = tk.StringVar(value="0.0")
        self.time_position = tk.DoubleVar(value=0.0)
        self.duration_label = tk.StringVar(value="")
        self.video_fps = 25.0
        self.video_frame_index = 0
        self.video_frame_count = 0
        self.show_fill = tk.BooleanVar(value=False)
        self.enhance = tk.BooleanVar(value=False)
        self.roi_status = tk.StringVar(value="Choose a cabinet")
        self.data_status = tk.StringVar(value="")
        self.sample_fps = tk.StringVar(value="8")
        self.max_videos = tk.StringVar(value="20")
        self.max_frames = tk.StringVar(value="0")
        self.extract_current_video_only = tk.BooleanVar(value=False)
        self.output_dir = tk.StringVar(value=project_display_path(
            TRAINING_ROOT / "runs/datasets/roi_6class_gui_v1"))
        self.weights = tk.StringVar(value="")
        self.weights_box = None
        self.weight_paths: dict[str, Path] = {}
        self.device = tk.StringVar(value="0")
        self.prelabel_video = tk.StringVar(value="")
        self.prelabel_video_box = None
        self.polygons: list[list[list[float]]] = []
        self.active_polygon = 0
        self.selected_vertex: tuple[int, int] | None = None
        self.dragging = False
        self.dirty = False
        self.frame_image = None
        self.photo = None
        self.photo_key = None
        self.scale = 1.0
        self.frame_w = 1
        self.frame_h = 1
        self.job_queue: queue.Queue = queue.Queue()
        self.process = None
        self.running = False
        self.annotation_app = None
        self.review_scope = tk.StringVar(value=REVIEW_ALL_CABINETS)
        self.review_cabinet = tk.StringVar(value=REVIEW_ALL_CABINETS)
        self.review_class = tk.StringVar(value="全部类别")
        self.review_cabinet_box = None
        self.review_scope_box = None
        self.review_status = tk.StringVar(value="选择柜子和类别后载入已审核帧。")

        root.title("AOI 商品标注与辅助标注工作台")
        root.geometry("1450x950")
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True)
        self.roi_tab = ttk.Frame(self.notebook)
        self.annotation_tab = ttk.Frame(self.notebook)
        self.review_tab = ttk.Frame(self.notebook)
        self.workflow_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.roi_tab, text="1  柜子与 ROI")
        self.notebook.add(self.annotation_tab, text="2  商品框标注")
        self.notebook.add(self.review_tab, text="3  已审核帧复核")
        self.notebook.add(self.workflow_tab, text="4  数据与模型")
        self.library_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.library_tab, text="训练库浏览")
        self.build_roi_tab()
        self.build_annotation_tab()
        self.build_review_tab()
        self.build_workflow_tab()
        self.dataset_browser = FrozenDatasetPanel(self.library_tab)
        self.video_analysis_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.video_analysis_tab, text="5  模型视频解析")
        self.video_analysis = VideoAnalysisPanel(self.video_analysis_tab, self)
        root.after(100, self.poll_jobs)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if self.cabinets:
            self.cabinet_list.selection_set(0)
            self.select_cabinet()
        else:
            self.roi_status.set("No downloaded videos found in source_manifest.csv")

    def build_roi_tab(self) -> None:
        outer = ttk.Frame(self.roi_tab)
        outer.pack(fill="both", expand=True)
        left = ttk.Frame(outer, width=280)
        left.pack(side="left", fill="y", padx=8, pady=8)
        ttk.Label(left, text="柜号（已注册视频或帧）").pack(anchor="w")
        ttk.Button(left, text="刷新柜号", command=self.refresh_cabinets).pack(anchor="w", pady=(2, 4))
        self.cabinet_list = tk.Listbox(left, width=44, height=22, exportselection=False)
        self.cabinet_list.pack(fill="y")
        for cabinet in self.cabinets:
            n = sum(len(videos) for (key, _), videos in self.groups.items() if key == cabinet)
            role = "  [永久外测]" if cabinet in self.external_test_cabinets else ""
            self.cabinet_list.insert("end", f"{cabinet}  ({n}){role}")
        self.cabinet_list.bind("<<ListboxSelect>>", lambda _e: self.select_cabinet())
        ttk.Label(left, text="当前 ROI 状态").pack(anchor="w", pady=(12, 0))
        ttk.Label(left, textvariable=self.roi_status, wraplength=260, justify="left").pack(anchor="w")
        ttk.Label(left, textvariable=self.data_status, wraplength=260, justify="left").pack(anchor="w", pady=(8, 0))
        ttk.Label(left, text=(
            "红线内只放真实柜内固定商品区；镜面倒影单独标注。\n"
            "预览可换视频与时间，确认不同交易时仍对齐。\n"
            "左键加点或拖动顶点；右键撤销最后一点。\n"
            "默认只画边线；增强只影响显示。"
        ), wraplength=260, justify="left").pack(anchor="w", pady=(20, 0))

        right = ttk.Frame(outer)
        right.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        controls = ttk.Frame(right)
        controls.pack(fill="x")
        ttk.Label(controls, text="机位").pack(side="left")
        self.camera_box = ttk.Combobox(controls, textvariable=self.camera, width=9, state="readonly")
        self.camera_box.pack(side="left", padx=4)
        self.camera_box.bind("<<ComboboxSelected>>", lambda _e: self.change_camera())
        ttk.Label(controls, text="视频").pack(side="left", padx=(8, 0))
        self.video_box = ttk.Combobox(controls, textvariable=self.video_name, width=58, state="readonly")
        self.video_box.pack(side="left", padx=4, fill="x", expand=True)
        self.video_box.bind("<<ComboboxSelected>>", lambda _e: self.select_video())
        ttk.Button(controls, text="上一条", command=lambda: self.step_video(-1)).pack(side="left")
        ttk.Button(controls, text="下一条", command=lambda: self.step_video(1)).pack(side="left")
        controls2 = ttk.Frame(right)
        controls2.pack(fill="x", pady=5)
        ttk.Label(controls2, text="视频秒数").pack(side="left")
        self.time_entry = ttk.Entry(controls2, textvariable=self.time_sec, width=8)
        self.time_entry.pack(side="left", padx=4)
        self.time_entry.bind("<Return>", lambda _e: self.load_frame())
        ttk.Button(controls2, text="刷新画面", command=self.load_frame).pack(side="left")
        ttk.Checkbutton(controls2, text="显示增强", variable=self.enhance, command=self.render_roi).pack(side="left", padx=8)
        ttk.Checkbutton(controls2, text="半透明填充", variable=self.show_fill, command=self.render_roi).pack(side="left")
        ttk.Button(controls2, text="新增多边形", command=self.add_polygon).pack(side="left", padx=5)
        ttk.Button(controls2, text="删选中点", command=self.remove_vertex).pack(side="left")
        ttk.Button(controls2, text="删当前多边形", command=self.remove_polygon).pack(side="left")
        ttk.Button(controls2, text="保存 ROI", command=self.save_roi).pack(side="right")
        timeline = ttk.Frame(right)
        timeline.pack(fill="x", pady=(0, 5))
        ttk.Button(timeline, text="\u524d\u4e00\u5e27", command=lambda: self.step_frame(-1)).pack(side="left")
        ttk.Button(timeline, text="\u4e2d\u95f4\u5e27", command=self.middle_frame).pack(side="left", padx=4)
        ttk.Button(timeline, text="\u540e\u4e00\u5e27", command=lambda: self.step_frame(1)).pack(side="left")
        self.timeline = ttk.Scale(timeline, from_=0.0, to=1.0, variable=self.time_position,
                                  command=self.slider_changed)
        self.timeline.pack(side="left", fill="x", expand=True, padx=10)
        self.timeline.bind("<ButtonRelease-1>", lambda _e: self.load_frame())
        ttk.Label(timeline, textvariable=self.duration_label, width=18).pack(side="left")
        self.roi_canvas = tk.Canvas(right, background="#1d1d1d", cursor="crosshair")
        self.roi_canvas.pack(fill="both", expand=True)
        self.roi_canvas.bind("<Configure>", lambda _e: self.render_roi())
        self.roi_canvas.bind("<ButtonPress-1>", self.roi_press)
        self.roi_canvas.bind("<B1-Motion>", self.roi_drag)
        self.roi_canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "dragging", False))
        self.roi_canvas.bind("<ButtonPress-3>", self.roi_undo)

    def build_annotation_tab(self) -> None:
        header = ttk.Frame(self.annotation_tab)
        header.pack(fill="x", padx=8, pady=6)
        ttk.Label(header, text="标注当前柜子。空框帧只有点击保存才成为已审核负样本。").pack(side="left")
        self.only_unreviewed = tk.BooleanVar(value=True)
        ttk.Checkbutton(header, text="仅未审核", variable=self.only_unreviewed).pack(side="left", padx=12)
        self.only_draft_unreviewed = tk.BooleanVar(value=False)
        ttk.Checkbutton(header, text="仅有草稿（未审核）", variable=self.only_draft_unreviewed).pack(side="left", padx=4)
        self.only_candidates = tk.BooleanVar(value=False)
        ttk.Checkbutton(header, text="仅候选帧", variable=self.only_candidates).pack(side="left", padx=4)
        ttk.Button(header, text="载入当前柜帧", command=self.load_annotations).pack(side="left")
        self.annotation_host = ttk.Frame(self.annotation_tab)
        self.annotation_host.pack(fill="both", expand=True)
        ttk.Label(self.annotation_host, text="先在“数据与模型”页抽帧，然后点击上方按钮。").pack(pady=60)

    def build_review_tab(self) -> None:
        review_bar = ttk.Frame(self.review_tab)
        review_bar.pack(fill="x", padx=8, pady=6)
        ttk.Label(review_bar, text="数据范围").pack(side="left")
        self.review_scope_box = ttk.Combobox(
            review_bar, textvariable=self.review_scope,
            values=[REVIEW_ALL_CABINETS, REVIEW_EXTERNAL_SCOPE, REVIEW_DEVELOPMENT_SCOPE],
            width=14, state="readonly",
        )
        self.review_scope_box.pack(side="left", padx=5)
        self.review_scope_box.bind("<<ComboboxSelected>>", lambda _event: self.review_scope_changed())
        ttk.Label(review_bar, text="已审核复核范围").pack(side="left")
        self.review_cabinet_box = ttk.Combobox(
            review_bar, textvariable=self.review_cabinet,
            values=self.review_cabinet_options(), width=29, state="readonly",
        )
        self.review_cabinet_box.pack(side="left", padx=5)
        ttk.Label(review_bar, text="包含类别").pack(side="left", padx=(8, 0))
        ttk.Combobox(review_bar, textvariable=self.review_class,
                     values=[REVIEW_ALL_CLASSES, REVIEW_EMPTY_FRAMES, "Cylinder", "Cuboid", "Pouch",
                             "Flat_Pack", "Irregular", "Phone", "other_products",
                             "reflection", "ignore", "multi_item_ambiguous"],
                     width=23, state="readonly").pack(side="left", padx=5)
        ttk.Button(review_bar, text="载入已审核帧", command=self.review_library_annotations).pack(side="left")
        ttk.Label(self.review_tab, text="按框类别筛选整帧，其他框仍会显示；修改或撤销审核后保存，再次载入可更新筛选结果。") \
            .pack(anchor="w", padx=8)
        ttk.Label(self.review_tab, textvariable=self.review_status).pack(anchor="w", padx=8, pady=4)
        self.review_host = ttk.Frame(self.review_tab)
        self.review_host.pack(fill="both", expand=True)
        ttk.Label(self.review_host, text="选择柜号和类别，然后点击“载入已审核帧”。").pack(pady=60)

    def build_workflow_tab(self) -> None:
        outer = ttk.Frame(self.workflow_tab)
        outer.pack(fill="both", expand=True, padx=10, pady=10)
        extract = ttk.LabelFrame(outer, text="A. 从当前柜子抽帧（检测使用原图，ROI 在后处理过滤）")
        extract.pack(fill="x", pady=5)
        for label, var, width in [("每秒帧数", self.sample_fps, 6),
                                  ("最多视频数", self.max_videos, 6),
                                  ("每视频最多帧数（0=不限）", self.max_frames, 6)]:
            ttk.Label(extract, text=label).pack(side="left", padx=(8, 2))
            ttk.Entry(extract, textvariable=var, width=width).pack(side="left")
        ttk.Button(extract, text="抽取当前柜帧", command=self.extract_frames).pack(side="left", padx=10)
        ttk.Checkbutton(extract, text="仅当前视频", variable=self.extract_current_video_only).pack(side="left")
        ttk.Button(extract, text="生成候选帧", command=self.select_candidates).pack(side="left", padx=4)
        ttk.Button(extract, text="转到标注", command=self.go_annotation).pack(side="left")
        export = ttk.LabelFrame(outer, text="B. 导出人工审核数据")
        export.pack(fill="x", pady=5)
        ttk.Label(export, text="六类导出 / 固定测试订单").pack(side="left", padx=8)
        ttk.Label(export, text="导出目录").pack(side="left", padx=(8, 2))
        ttk.Entry(export, textvariable=self.output_dir, width=48).pack(side="left", fill="x", expand=True)
        ttk.Button(export, text="导出 YOLO", command=self.export_dataset).pack(side="left", padx=8)
        ttk.Button(export, text="刷新数据集库", command=self.refresh_dataset_library).pack(side="left", padx=4)

        pre = ttk.LabelFrame(outer, text="C. 选择模型进行辅助预标注（训练在 WSL 独立脚本中执行）")
        pre.pack(fill="x", pady=5)
        ttk.Label(pre, text="旧双类或新六类权重").pack(side="left", padx=8)
        self.weights_box = ttk.Combobox(pre, textvariable=self.weights, width=42, state="normal")
        self.weights_box.pack(side="left", fill="x", expand=True)
        ttk.Button(pre, text="刷新权重", command=self.refresh_weights).pack(side="left")
        ttk.Button(pre, text="浏览", command=lambda: self.choose_file(self.weights)).pack(side="left")
        ttk.Label(pre, text="视频ID（空=当前柜全部）").pack(side="left", padx=(8, 2))
        self.prelabel_video_box = ttk.Combobox(pre, textvariable=self.prelabel_video,
                                               width=34, state="normal")
        self.prelabel_video_box.pack(side="left", padx=3)
        ttk.Label(pre, text="设备").pack(side="left", padx=(8, 2))
        ttk.Entry(pre, textvariable=self.device, width=5).pack(side="left")
        ttk.Button(pre, text="开始预标", command=self.prelabel).pack(side="left", padx=8)
        draft_controls = ttk.Frame(outer)
        draft_controls.pack(fill="x", pady=(0, 5))
        ttk.Button(draft_controls, text="清除模型草稿", command=self.clear_drafts).pack(side="left", padx=8)
        ttk.Label(draft_controls, text="范围：当前柜或指定视频；保留旧人工审核迁移草稿。") \
            .pack(side="left")
        ttk.Label(outer, text=(
            "工作台只负责抽帧、ROI、预标草稿和人工审核；训练请在 WSL 运行 "
            "roi_detection/training/train_yolo_detector.py。正式测试视频冻结后不要再用于预标训练。"
        )).pack(anchor="w", pady=4)
        logbar = ttk.Frame(outer)
        logbar.pack(fill="x")
        ttk.Label(logbar, text="运行日志").pack(side="left")
        ttk.Button(logbar, text="取消当前任务", command=self.cancel_job).pack(side="right")
        self.log = tk.Text(outer, height=22, wrap="word")
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")
        self.refresh_weights()

    def refresh_weights(self) -> None:
        """List local trained weights without preventing manual paths from another machine."""
        if self.weights_box is None:
            return
        runs_dir = TRAINING_ROOT / "runs/train"
        self.weight_paths = {label: path for label, path in self.weight_paths.items() if path.is_file()}
        choices = []
        for name in ("best.pt", "last.pt"):
            for path in sorted(runs_dir.glob(f"*/weights/{name}")):
                label = f"{path.parent.parent.name} / {path.name}"
                self.weight_paths[label] = path.resolve()
                choices.append(label)
        for path in sorted((TRAINING_ROOT / "artifacts/weights").glob("*.pt")):
            label = path.name
            self.weight_paths[label] = path.resolve()
            if label not in choices:
                choices.append(label)
        choices.extend(label for label in self.weight_paths if label not in choices)
        self.weights_box["values"] = choices
        if not self.weights.get() and choices:
            self.weights.set(choices[0])

    def selected_key(self) -> tuple[str, str]:
        return self.cabinet, self.camera.get()

    def discover_cabinets(self) -> list[str]:
        """Use both video registry and frame index, including image-only cabinets."""
        cabinets = {cabinet for cabinet, _camera in self.groups}
        cabinets.update(row["cabinet_id"] for row in read_optional(self.frames_dir / "frames.csv"))
        return sorted(cabinets, key=lambda cabinet: (cabinet in self.external_test_cabinets, cabinet))

    def review_cabinet_options(self) -> list[str]:
        scope = self.review_scope.get()
        cabinets = self.cabinets
        if scope == REVIEW_EXTERNAL_SCOPE:
            cabinets = [cabinet for cabinet in cabinets if cabinet in self.external_test_cabinets]
        elif scope == REVIEW_DEVELOPMENT_SCOPE:
            cabinets = [cabinet for cabinet in cabinets if cabinet not in self.external_test_cabinets]
        return [REVIEW_ALL_CABINETS] + cabinets

    def review_scope_changed(self) -> None:
        options = self.review_cabinet_options()
        self.review_cabinet_box["values"] = options
        if self.review_cabinet.get() not in options:
            self.review_cabinet.set(REVIEW_ALL_CABINETS)

    def refresh_cabinets(self) -> None:
        if self.dirty:
            messagebox.showwarning("ROI 尚未保存", "请先保存或放弃当前 ROI 修改。")
            return
        current = self.cabinet
        self.groups = available_videos(self.videos_root / "source_manifest.csv", self.videos_root)
        self.external_test_cabinets = external_test_cabinets()
        self.cabinets = self.discover_cabinets()
        self.cabinet_list.delete(0, "end")
        for cabinet in self.cabinets:
            n = sum(len(videos) for (key, _), videos in self.groups.items() if key == cabinet)
            role = "  [永久外测]" if cabinet in self.external_test_cabinets else ""
            self.cabinet_list.insert("end", f"{cabinet}  ({n}){role}")
        if self.review_cabinet_box is not None:
            self.review_scope_changed()
        if self.cabinets:
            index = self.cabinets.index(current) if current in self.cabinets else 0
            self.cabinet_list.selection_set(index)
            self.cabinet = ""
            self.select_cabinet()

    def select_cabinet(self) -> None:
        selection = self.cabinet_list.curselection()
        if not selection:
            return
        cabinet = self.cabinets[selection[0]]
        if cabinet == self.cabinet:
            return
        if self.dirty and not messagebox.askyesno("未保存 ROI", "放弃当前 ROI 修改并切换柜子？"):
            prior = self.cabinets.index(self.cabinet)
            self.cabinet_list.selection_clear(0, "end")
            self.cabinet_list.selection_set(prior)
            return
        self.cabinet = cabinet
        cameras = {camera for key, camera in self.groups if key == cabinet}
        cameras.update(row["camera"] for row in read_optional(self.frames_dir / "frames.csv")
                       if row["cabinet_id"] == cabinet)
        cameras = sorted(cameras) or ["main"]
        self.camera_box["values"] = cameras
        self.camera.set("main" if "main" in cameras else cameras[0])
        self.change_camera()
        self.refresh_prelabel_videos()
        self.refresh_counts()

    def change_camera(self) -> None:
        videos = self.groups.get(self.selected_key(), [])
        self.video_box["values"] = [p.name for p in videos]
        self.video_name.set(videos[0].name if videos else "")
        if not videos:
            self.frame_image = None
            self.video_frame_count = 0
            self.duration_label.set("无已注册视频")
        self.load_roi()
        self.select_video()

    def current_video(self) -> Path | None:
        for video in self.groups.get(self.selected_key(), []):
            if video.name == self.video_name.get():
                return video
        return None

    def step_video(self, delta: int) -> None:
        videos = self.groups.get(self.selected_key(), [])
        current = self.current_video()
        if not videos or current not in videos:
            return
        self.video_name.set(videos[max(0, min(len(videos) - 1, videos.index(current) + delta))].name)
        self.select_video()

    def select_video(self) -> None:
        self.load_frame(at_middle=True)

    def slider_changed(self, position: str) -> None:
        self.time_sec.set(f"{float(position):.3f}")

    def middle_frame(self) -> None:
        self.load_frame(at_middle=True)

    def step_frame(self, delta: int) -> None:
        self.load_frame(frame_index=self.video_frame_index + delta)

    def load_roi(self) -> None:
        self.polygons = []
        path = roi_file(self.roi_dir, *self.selected_key())
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            self.polygons = [
                [[float(x), float(y)] for x, y in shape.get("points", [])]
                for shape in data.get("shapes", []) if shape.get("label") == "container"
            ]
        self.active_polygon = 0
        self.selected_vertex = None
        self.dirty = False
        self.roi_status.set(f"{'已保存' if path.is_file() else '待标注'}  {path.name}  多边形数={len(self.polygons)}")
        self.render_roi()

    def load_frame(self, at_middle: bool = False, frame_index: int | None = None) -> None:
        video = self.current_video()
        if video is None:
            return
        try:
            seconds = None if at_middle or frame_index is not None else float(self.time_sec.get())
            if seconds is not None and seconds < 0:
                raise ValueError("Time must be nonnegative")
            frame, index, actual_time, fps, count, end_time = read_video_frame(
                video, seconds=seconds, frame_index=frame_index)
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("\u89c6\u9891\u53d6\u5e27\u5931\u8d25", str(exc))
            return
        self.video_fps = fps
        self.video_frame_index = index
        self.video_frame_count = count
        self.duration_label.set(f"{actual_time:.2f} / {end_time:.2f} s")
        self.timeline.configure(to=max(end_time, 1.0 / fps))
        self.time_position.set(actual_time)
        self.time_sec.set(f"{actual_time:.3f}")
        self.frame_h, self.frame_w = frame.shape[:2]
        self.frame_image = frame
        self.photo_key = None
        self.render_roi()

    def render_roi(self) -> None:
        if self.frame_image is None:
            self.roi_canvas.delete("all")
            self.roi_canvas.create_text(20, 20, anchor="nw", fill="#eeeeee",
                                        text="该柜暂无已注册视频；可直接在商品框标注页审核已入库图片。")
            return
        cw = max(1, self.roi_canvas.winfo_width() - 4)
        ch = max(1, self.roi_canvas.winfo_height() - 4)
        self.scale = min(1.0, cw / self.frame_w, ch / self.frame_h)
        sw, sh = max(1, round(self.frame_w * self.scale)), max(1, round(self.frame_h * self.scale))
        key = (id(self.frame_image), sw, sh, self.enhance.get())
        if self.photo_key != key:
            image = self.frame_image
            if self.enhance.get():
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(l)
                image = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(image).resize((sw, sh), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(pil)
            self.photo_key = key
        self.roi_canvas.delete("all")
        self.roi_canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for pi, polygon in enumerate(self.polygons):
            points = [coord * self.scale for point in polygon for coord in point]
            if len(polygon) >= 3:
                self.roi_canvas.create_polygon(
                    *points, outline="#ff2626", width=3,
                    fill="#727272" if self.show_fill.get() else "",
                    stipple="gray50" if self.show_fill.get() else "")
            elif len(polygon) == 2:
                self.roi_canvas.create_line(*points, fill="#ff2626", width=3)
            for vi, (x, y) in enumerate(polygon):
                sx, sy = x * self.scale, y * self.scale
                color = "#ffff00" if self.selected_vertex == (pi, vi) else "#00ffff" if pi == self.active_polygon else "#ff2626"
                self.roi_canvas.create_oval(sx - 5, sy - 5, sx + 5, sy + 5, fill=color)
        self.roi_canvas.create_text(8, 8, text=f"{self.cabinet}  {self.video_name.get()}  t={self.time_sec.get()}s",
                                    fill="#00ffff", anchor="nw")

    def frame_point(self, event) -> list[float]:
        return [max(0.0, min(self.frame_w - 1, event.x / self.scale)),
                max(0.0, min(self.frame_h - 1, event.y / self.scale))]

    def roi_press(self, event) -> None:
        if self.frame_image is None:
            return
        x, y = self.frame_point(event)
        radius = 10 / self.scale
        for pi, polygon in enumerate(self.polygons):
            for vi, (px, py) in enumerate(polygon):
                if abs(x - px) <= radius and abs(y - py) <= radius:
                    self.active_polygon = pi
                    self.selected_vertex = pi, vi
                    self.dragging = True
                    self.render_roi()
                    return
        if not self.polygons:
            self.polygons.append([])
        self.active_polygon = min(self.active_polygon, len(self.polygons) - 1)
        self.polygons[self.active_polygon].append([x, y])
        self.selected_vertex = self.active_polygon, len(self.polygons[self.active_polygon]) - 1
        self.dragging = True
        self.dirty = True
        self.render_roi()

    def roi_drag(self, event) -> None:
        if not self.dragging or self.selected_vertex is None:
            return
        pi, vi = self.selected_vertex
        self.polygons[pi][vi] = self.frame_point(event)
        self.dirty = True
        self.render_roi()

    def roi_undo(self, _event=None) -> None:
        if self.polygons and self.polygons[self.active_polygon]:
            self.polygons[self.active_polygon].pop()
            self.selected_vertex = None
            self.dirty = True
            self.render_roi()

    def add_polygon(self) -> None:
        self.polygons.append([])
        self.active_polygon = len(self.polygons) - 1
        self.selected_vertex = None
        self.dirty = True
        self.render_roi()

    def remove_vertex(self) -> None:
        if self.selected_vertex is None:
            return
        pi, vi = self.selected_vertex
        self.polygons[pi].pop(vi)
        self.selected_vertex = None
        self.dirty = True
        self.render_roi()

    def remove_polygon(self) -> None:
        if not self.polygons:
            return
        self.polygons.pop(self.active_polygon)
        self.active_polygon = max(0, min(self.active_polygon, len(self.polygons) - 1))
        self.selected_vertex = None
        self.dirty = True
        self.render_roi()

    def save_roi(self) -> None:
        video = self.current_video()
        if video is None or self.frame_image is None:
            return
        polygons = [polygon for polygon in self.polygons if polygon]
        if not polygons or any(len(polygon) < 3 for polygon in polygons):
            messagebox.showerror("ROI 不完整", "每个多边形至少需要 3 个点")
            return
        path = roi_file(self.roi_dir, *self.selected_key())
        if path.is_file():
            if not messagebox.askyesno("覆盖已有 ROI", f"将备份并更新 {path.name}。确定保存？"):
                return
            backup = path.with_name(path.name + ".bak_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
            shutil.copy2(path, backup)
        payload = {
            "version": "4.0.0", "flags": {},
            "shapes": [{"label": "container", "points": [[round(x, 2), round(y, 2)] for x, y in polygon],
                        "shape_type": "polygon", "flags": {}} for polygon in polygons],
            "imagePath": video.name, "imageData": None,
            "imageHeight": self.frame_h, "imageWidth": self.frame_w,
            "sourceVideo": str(video), "sourceTimeSec": float(self.time_sec.get()),
        }
        atomic_json(path, payload)
        self.dirty = False
        self.roi_status.set(f"已保存  {path.name}  多边形数={len(polygons)}")
        if (self.frames_dir / "frames.csv").is_file():
            messagebox.showinfo("ROI 已更新", "已有抽帧仍使用旧 ROI。若该柜已有帧，请使用新的帧集目录重新抽取。")
        else:
            messagebox.showinfo("ROI 已保存", f"已保存 {path.name}。请换几条视频和时间复查边界。")

    def refresh_counts(self) -> None:
        self.refresh_prelabel_videos()
        path = self.frames_dir / "frames.csv"
        rows = read_csv(path) if path.is_file() else []
        current = [row for row in rows if row.get("cabinet_id") == self.cabinet]
        candidate_path = self.frames_dir / "annotation_candidates.csv"
        candidate_images = ({row["image"] for row in read_csv(candidate_path)}
                            if candidate_path.is_file() else set())
        candidate_count = sum(row["image"] in candidate_images for row in current)
        annotated = sum((self.frames_dir / "annotations" / (Path(row["image"]).stem + ".json")).is_file()
                        for row in current)
        drafts = sum((self.frames_dir / "drafts" / (Path(row["image"]).stem + ".json")).is_file()
                     for row in current)
        candidate_text = f"  候选 {candidate_count}" if candidate_path.is_file() else ""
        self.data_status.set(f"抽帧 {len(current)}{candidate_text}  已审核 {annotated}  草稿 {drafts}")

    def refresh_prelabel_videos(self) -> None:
        if self.prelabel_video_box is None:
            return
        path = self.frames_dir / "frames.csv"
        values = []
        if path.is_file():
            values = sorted({row["video_id"] for row in read_csv(path)
                             if row.get("cabinet_id") == self.cabinet})
        self.prelabel_video_box["values"] = [""] + values
        if self.prelabel_video.get() not in values:
            self.prelabel_video.set("")

    def load_annotations(self) -> None:
        path = self.frames_dir / "frames.csv"
        if not path.is_file():
            messagebox.showerror("没有帧", "请先给当前柜子画 ROI 并抽帧")
            return
        rows = [row for row in read_csv(path) if row.get("cabinet_id") == self.cabinet]
        if self.only_candidates.get():
            candidate_path = self.frames_dir / "annotation_candidates.csv"
            if not candidate_path.is_file():
                messagebox.showerror("缺少候选清单", "请先运行 select_annotation_frames.py 生成 annotation_candidates.csv")
                return
            candidate_images = {row["image"] for row in read_csv(candidate_path)}
            rows = [row for row in rows if row["image"] in candidate_images]
        if self.only_unreviewed.get():
            rows = [row for row in rows
                    if not (self.frames_dir / "annotations" / (Path(row["image"]).stem + ".json")).is_file()]
        if self.only_draft_unreviewed.get():
            rows = [row for row in rows
                    if (self.frames_dir / "drafts" / (Path(row["image"]).stem + ".json")).is_file()
                    and not (self.frames_dir / "annotations" / (Path(row["image"]).stem + ".json")).is_file()]
        if not rows:
            messagebox.showinfo("没有待标帧", "当前筛选范围没有帧。可取消“仅未审核”以复查。")
            return
        self.show_annotation_rows(rows)

    def review_library_annotations(self) -> None:
        """Open reviewed frames from the library's live annotations for visual QA."""
        path = self.frames_dir / "frames.csv"
        if not path.is_file():
            messagebox.showerror("没有帧", "帧库中没有 frames.csv；请先抽帧或导入数据。")
            return
        cabinet = self.review_cabinet.get()
        selected_class = self.review_class.get()
        scope = self.review_scope.get()
        rows = []
        box_count = 0
        for row in read_csv(path):
            row_cabinet = row.get("cabinet_id")
            if scope == REVIEW_EXTERNAL_SCOPE and row_cabinet not in self.external_test_cabinets:
                continue
            if scope == REVIEW_DEVELOPMENT_SCOPE and row_cabinet in self.external_test_cabinets:
                continue
            if cabinet != REVIEW_ALL_CABINETS and row_cabinet != cabinet:
                continue
            labels = reviewed_labels(self.frames_dir, row["image"])
            if labels is None:
                continue
            if selected_class == REVIEW_EMPTY_FRAMES and labels:
                continue
            if selected_class not in (REVIEW_ALL_CLASSES, REVIEW_EMPTY_FRAMES) and selected_class not in labels:
                continue
            rows.append(row)
            box_count += len(labels) if selected_class == REVIEW_ALL_CLASSES else labels.count(selected_class)
        if not rows:
            self.review_status.set(f"{scope} / {cabinet} / {selected_class}：0 张已审核帧")
            messagebox.showinfo("没有已审核帧", f"{scope} / {cabinet} / {selected_class} 当前没有已审核帧。")
            return
        rows.sort(key=lambda row: (row["cabinet_id"], row["video_id"], int(row["frame_index"])))
        if self.show_annotation_rows(rows, self.review_host, self.review_tab):
            self.review_status.set(
                f"{scope} / {cabinet} / {selected_class}：{len(rows)} 张已审核帧，{box_count} 个筛选类标注框"
            )

    def show_annotation_rows(self, rows: list[dict], host: ttk.Frame | None = None,
                             tab: ttk.Frame | None = None) -> bool:
        if self.annotation_app is not None and self.annotation_app.dirty:
            if not messagebox.askyesno("未保存修改", "当前标注有未保存的修改，确定放弃并载入新列表吗？"):
                return False
        host = host or self.annotation_host
        tab = tab or self.annotation_tab
        # Keep one editor alive: its root-level keyboard shortcuts always target the visible queue.
        for child in self.annotation_host.winfo_children():
            child.destroy()
        for child in self.review_host.winfo_children():
            child.destroy()
        self.annotation_app = AnnotationApp(self.root, self.frames_dir, rows, parent=host)
        self.notebook.select(tab)
        self.refresh_counts()
        return True

    def go_annotation(self) -> None:
        self.notebook.select(self.annotation_tab)
        self.load_annotations()

    def choose_file(self, variable: tk.StringVar) -> None:
        path = filedialog.askopenfilename(filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            selected = Path(path).resolve()
            if variable is self.weights:
                try:
                    run = selected.relative_to(TRAINING_ROOT / "runs/train")
                    label = f"{run.parts[0]} / {selected.name}"
                except ValueError:
                    label = selected.name
                    if label in self.weight_paths and self.weight_paths[label] != selected:
                        label = f"{selected.parent.name} / {selected.name}"
                self.weight_paths[label] = selected
                self.weights.set(label)
                self.refresh_weights()
            else:
                variable.set(project_display_path(selected))

    def append_log(self, line: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start_job(self, title: str, cmd: list[str]) -> None:
        if self.running or self.video_analysis.running:
            messagebox.showwarning("任务正在运行", "请先等当前任务结束或取消")
            return
        self.running = True
        self.append_log(f"[开始] {title}")
        self.notebook.select(self.workflow_tab)
        def worker() -> None:
            try:
                env = os.environ.copy()
                env["PYTHONIOENCODING"] = "utf-8"
                self.process = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                                errors="replace", bufsize=1, env=env)
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    self.job_queue.put(("log", line.rstrip()))
                rc = self.process.wait()
                self.job_queue.put(("done", (title, rc)))
            except Exception as exc:
                self.job_queue.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def poll_jobs(self) -> None:
        while True:
            try:
                kind, payload = self.job_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.append_log(payload)
            elif kind == "done":
                title, rc = payload
                self.append_log(f"[结束] {title}  exit_code={rc}")
                self.running = False
                self.process = None
                self.refresh_counts()
                if rc != 0:
                    messagebox.showerror("任务失败", f"{title} 失败，请查看日志")
            else:
                self.append_log(f"[错误] {payload}")
                self.running = False
                self.process = None
                messagebox.showerror("任务失败", str(payload))
        self.root.after(100, self.poll_jobs)

    def cancel_job(self) -> None:
        if self.process and self.process.poll() is None:
            if messagebox.askyesno("取消任务", "终止当前任务？已生成的数据和检查点会保留。"):
                self.process.terminate()

    def extract_frames(self) -> None:
        is_external = self.cabinet in self.external_test_cabinets
        if not is_external and not roi_file(self.roi_dir, *self.selected_key()).is_file():
            messagebox.showerror("ROI 缺失", "先在第 1 页完成当前柜子的 ROI")
            return
        try:
            fps = float(self.sample_fps.get())
            videos = int(self.max_videos.get())
            frames = int(self.max_frames.get())
            if fps < 0 or videos < 0 or frames < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("参数错误", "抽帧参数必须是非负数")
            return
        cmd = [sys.executable, str(HERE / "prepare_frames.py"),
               "--videos-root", str(self.videos_root), "--roi-dir", str(self.roi_dir),
               "--output", str(self.frames_dir), "--cabinet", self.cabinet,
               "--sample-fps", str(fps), "--max-videos-per-cabinet", str(videos),
               "--max-frames-per-video", str(frames)]
        if is_external:
            cmd.append("--allow-no-roi-external")
        if self.extract_current_video_only.get():
            video = self.current_video()
            if video is None:
                messagebox.showerror("没有视频", "该柜暂无已注册视频，请先注册视频。")
                return
            cmd += ["--video-path", str(video)]
        if (self.frames_dir / "frames.csv").is_file():
            cmd.append("--append")
        self.start_job(f"抽帧 {self.cabinet}", cmd)

    def select_candidates(self) -> None:
        """Build the review queue while retaining every extracted frame."""
        frames_csv = self.frames_dir / "frames.csv"
        if not frames_csv.is_file():
            messagebox.showerror("没有帧", "请先抽取当前柜帧")
            return
        cmd = [sys.executable, str(HERE / "select_annotation_frames.py"),
               "--frames-dir", str(self.frames_dir)]
        self.start_job("生成候选帧清单", cmd)

    def export_dataset(self) -> None:
        if not (self.frames_dir / "frames.csv").is_file():
            raise FileNotFoundError("先抽帧并完成人工审核，再导出训练集")
        from frozen_handoff_split import reserved_video_ids
        try:
            reserved = reserved_video_ids()
        except FileNotFoundError:
            reserved = set()
        from common import read_csv as read_frame_csv
        from frozen_handoff_split import frozen_image_names
        try:
            frozen_images = frozen_image_names()
        except FileNotFoundError:
            frozen_images = set()
        safe = [row["image"] for row in read_frame_csv(self.frames_dir / "frames.csv")
                if row["video_id"] not in reserved and row["image"] not in frozen_images]
        if not safe:
            raise ValueError("No training candidates remain after reserving frozen video groups")
        include_file = TRAINING_ROOT / "runs/handoff_train_candidates.txt"
        include_file.parent.mkdir(parents=True, exist_ok=True)
        include_file.write_text(chr(10).join(safe) + chr(10), encoding="utf-8")
        # The historical frozen 300-frame split is not part of this handoff.
        # Export fresh train/validation data; keep the delivered 400-frame
        # internal test and external test archives untouched.
        output = project_input_path(self.output_dir.get())
        if output.exists() and any(output.iterdir()):
            i = 2
            base = output.parent / output.name
            while (base.parent / f"{base.name}_v{i}").exists():
                i += 1
            output = base.parent / f"{base.name}_v{i}"
            self.output_dir.set(project_display_path(output))
        cmd = [sys.executable, str(HERE / "export_yolo_phase2.py"),
               "--frames-dir", str(self.frames_dir), "--output", str(output),
               "--split-group", "transaction", "--val-fraction", "0.05",
               "--test-fraction", "0", "--omit-other-products",
               "--include-image-list", str(include_file)]
        self.start_job("导出 YOLO 训练验证集", cmd)

    def refresh_dataset_library(self) -> None:
        """Update the catalog snapshot after a batch of manual reviews."""
        cmd = [sys.executable, str(HERE / "dataset_library.py"),
               "--frames-dir", str(self.frames_dir), "refresh"]
        self.start_job("刷新数据集库", cmd)

    def prelabel(self) -> None:
        selected = self.weights.get().strip()
        weights = self.weight_paths.get(selected) or project_input_path(selected)
        if not weights.is_file():
            messagebox.showerror("缺少权重", "请选择已训练的旧双类或新六类权重")
            return
        cmd = [sys.executable, str(HERE / "prelabel.py"),
               "--frames-dir", str(self.frames_dir), "--weights", str(weights.resolve()),
               "--cabinet", self.cabinet, "--device", self.device.get()]
        if self.prelabel_video.get().strip():
            cmd += ["--video-id", self.prelabel_video.get().strip()]
        self.start_job(f"预标注 {self.cabinet}", cmd)

    def clear_drafts(self) -> None:
        """Delete only draft JSON files indexed by the selected cabinet/video."""
        if self.running or self.video_analysis.running:
            messagebox.showwarning("任务正在运行", "请先等待或取消当前任务，再清除草稿。")
            return
        if self.annotation_app is not None and self.annotation_app.dirty:
            messagebox.showwarning("标注尚未保存", "请先保存或放弃当前帧的修改，再清除草稿。")
            return
        if not self.cabinet:
            messagebox.showwarning("未选择柜子", "请先选择柜子。")
            return
        index_path = self.frames_dir / "frames.csv"
        if not index_path.is_file():
            messagebox.showerror("没有帧索引", f"缺少 {index_path}")
            return
        video_id = self.prelabel_video.get().strip()
        rows = [row for row in read_csv(index_path)
                if row.get("cabinet_id") == self.cabinet
                and (not video_id or row.get("video_id") == video_id)]
        if not rows:
            messagebox.showinfo("没有匹配帧", "当前柜子或视频 ID 没有匹配的帧；请检查上方视频 ID。")
            return
        draft_dir = self.frames_dir / "drafts"
        paths = sorted({draft_dir / (Path(row["image"]).stem + ".json") for row in rows})
        paths = [path for path in paths if path.is_file() and
                 not json.loads(path.read_text(encoding="utf-8-sig")).get("phase2_review_required")]
        if not paths:
            messagebox.showinfo("没有模型草稿", "当前范围没有可清除的模型草稿；人工待复核草稿会保留。")
            return
        scope = f"柜子 {self.cabinet}" + (f" / 视频 {video_id}" if video_id else " / 全部视频")
        if not messagebox.askyesno(
            "确认清除草稿",
            f"{scope}\n将删除 {len(paths)} 个模型草稿 JSON。"
            "此操作无法撤销；已审核标注不会删除。\n确定继续？",
        ):
            return
        deleted = 0
        try:
            for path in paths:
                path.unlink(missing_ok=True)
                deleted += 1
        except OSError as exc:
            messagebox.showerror("清除中断", f"已处理 {deleted} 个草稿；删除 {path.name} 时失败：{exc}")
        finally:
            self.refresh_counts()
            if self.annotation_app is not None:
                self.annotation_app.load()
            self.append_log(f"[清除草稿] {scope}  已处理 {deleted}/{len(paths)}")

    def close(self) -> None:
        if self.running or self.video_analysis.running:
            messagebox.showwarning("任务正在运行", "请先等待或取消当前任务，再关闭工作台")
            return
        if self.dirty and not messagebox.askyesno("未保存 ROI", "当前 ROI 修改尚未保存，确定退出？"):
            return
        if self.annotation_app is not None and self.annotation_app.dirty:
            if not messagebox.askyesno("未保存标注", "当前标注尚未保存，确定退出？"):
                return
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--roi-dir", type=Path, default=DEFAULT_ROIS)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--self-check", action="store_true", help="Initialize GUI without opening a persistent window")
    args = parser.parse_args()
    root = tk.Tk()
    if args.self_check:
        root.withdraw()
    app = Workbench(root, args.videos_root, args.roi_dir, args.frames_dir)
    if args.self_check:
        root.update_idletasks()
        if app.video_frame_count:
            midpoint = (app.video_frame_count - 1) // 2
            assert app.video_frame_index == midpoint, (app.video_frame_index, midpoint)
            app.step_frame(-1)
            assert app.video_frame_index == max(0, midpoint - 1)
            app.middle_frame()
            assert app.video_frame_index == midpoint
            app.time_sec.set("0")
            app.load_frame()
            app.step_frame(-1)
            assert app.video_frame_index == 0
            app.middle_frame()
            assert app.video_frame_index == midpoint
            print(f"AOI workbench GUI initialized at middle frame {midpoint}/{app.video_frame_count}")
        else:
            print("AOI workbench GUI initialized without local video")
        root.destroy()
    else:
        root.mainloop()


if __name__ == "__main__":
    main()


