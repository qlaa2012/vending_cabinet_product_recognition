"""GUI/CLI adapter: original videos -> perception text and frame-aligned detection video.

Never writes annotation drafts or training samples. Each video needs an explicit
cabinet/view ROI. Timestamps and all model semantics belong to perception_stack.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STACK = ROOT / "pipeline/settlement/implementation/perception_stack"
DEFAULT_INPUT = ROOT / "roi_dataset/videos"
DEFAULT_OUTPUT = ROOT / "roi_dataset/runs/video_analysis"
DEFAULT_CONFIG = STACK / "configs/default.json"
WEIGHTS_ROOT = ROOT / "roi_detection/artifacts/weights"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm", ".ts"}


def absolute(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def display(path):
    path = absolute(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def discover_videos(folder):
    folder = absolute(folder)
    return sorted((p.resolve() for p in folder.rglob("*") if p.is_file()
                   and p.suffix.lower() in VIDEO_EXTENSIONS), key=lambda p: str(p).lower()) if folder.is_dir() else []


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def load_configuration(path=DEFAULT_CONFIG):
    path = absolute(path)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    root = (path.parent / cfg["asset_root"]).resolve()
    cfg["assets"] = {k: str((Path(v) if Path(v).is_absolute() else root / v).resolve())
                     for k, v in cfg["assets"].items()}
    return cfg


def prepare_request(request):
    """Check all video/ROI assignments and assets before expensive model loading."""
    cfg = load_configuration(request.get("config", DEFAULT_CONFIG))
    cfg["assets"]["roi_weights"] = str(absolute(request.get("weights") or cfg["assets"]["roi_weights"]))
    device = str(request.get("device", "0")).strip()
    device = "0" if device == "cuda" else device.removeprefix("cuda:")
    if device != "cpu" and not device.isdigit():
        raise ValueError("Device must be cpu, cuda, cuda:N or a GPU index such as 0")
    cfg["inference"].update(device="cpu" if device == "cpu" else "cuda:" + device, detector_device=device)
    for name in ("roi_conf", "hand_conf", "sku_min_score"):
        value = float(request.get(name, cfg["inference"][name]))
        if not math.isfinite(value) or (name != "sku_min_score" and not 0 < value < 1):
            raise ValueError(f"Invalid {name}: {value}")
        cfg["inference"][name] = value
    for name in ("roi_imgsz", "frame_batch", "roi_batch"):
        raw = request.get(name, cfg["inference"][name])
        value = int(raw)
        if float(raw) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer")
        cfg["inference"][name] = value
    if str(STACK) not in sys.path: sys.path.insert(0, str(STACK))
    from perception.visual_motion import motion_config
    cfg['visual_motion'] = motion_config({**cfg.get('visual_motion', {}),
        **({'mode': request['motion_mode']} if request.get('motion_mode') else {})})
    cfg.setdefault("strategy", {})["session_complete"] = False
    for key, path in cfg["assets"].items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing {key}: {path}")
    if not isinstance(request.get("videos"), list) or not request["videos"]:
        raise ValueError("Select at least one video and assign its view-specific ROI JSON")
    if str(STACK) not in sys.path:
        sys.path.insert(0, str(STACK))
    import cv2
    from perception.io import roi_polygons
    planned, seen = [], set()
    for item in request["videos"]:
        if not item.get("video") or not item.get("roi"):
            raise ValueError("Each video requires an explicit ROI assignment")
        video, roi = absolute(item["video"]), absolute(item["roi"])
        if video in seen:
            raise ValueError(f"Duplicate video: {video}")
        seen.add(video)
        if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
            raise FileNotFoundError(f"Missing/unsupported video: {video}")
        if not roi.is_file():
            raise FileNotFoundError(f"Missing view-specific ROI JSON: {roi}")
        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open video: {video}")
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid video dimensions/FPS: {video}")
            roi_polygons(roi, width, height)
        finally:
            capture.release()
        planned.append({"video": str(video), "roi": str(roi)})
    return cfg, planned


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def run_batch(request, batch_dir, analyzer=None, renderer=None):
    cfg, planned = prepare_request(request)
    batch_dir = absolute(batch_dir)
    if batch_dir.exists() and any(p.name != "request.json" for p in batch_dir.iterdir()):
        raise FileExistsError(f"Use a new batch output directory: {batch_dir}")
    batch_dir.mkdir(parents=True, exist_ok=True)
    if analyzer is None:
        from perception.engine import analyze
        analyzer = analyze
    if renderer is None:
        from video_analysis_render import render_analysis
        renderer = render_analysis
    manifest = {"schema_version": 2, "status": "running", "started": datetime.now().isoformat(),
                "timestamp_basis": "source_frame_capture", "weights": cfg["assets"]["roi_weights"],
                "effective_inference": cfg["inference"], "visual_motion": cfg.get("visual_motion", {}), "purpose": "perception_text_and_annotated_video", "videos": []}
    for index, item in enumerate(planned, 1):
        output = batch_dir / f"{index:03d}_{Path(item['video']).stem}"
        manifest["videos"].append({**item, "output": str(output), "text": str(output / "perception.txt"),
                                   "annotated_video": str(output / "annotated.mp4"),
                                   "render_report": str(output / "annotated.render.json"),
                                   "text_status": "pending", "render_status": "pending", "status": "pending"})
    manifest_path = batch_dir / "batch_manifest.json"
    write_json(manifest_path, manifest)
    errors = 0
    for index, item in enumerate(manifest["videos"], 1):
        print(f"[video {index}/{len(planned)}] {item['video']}", flush=True)
        item.update(status="running", text_status="running")
        write_json(manifest_path, manifest)
        try:
            analyzer(Path(item["video"]), Path(item["roi"]), Path(item["output"]), copy.deepcopy(cfg))
            output = Path(item["output"])
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8-sig"))
            text_path = output / "perception.txt"
            if not summary.get("finished") or summary.get("frames_decoded", 0) <= 0 or not text_path.is_file() or not text_path.stat().st_size:
                raise RuntimeError("Incomplete perception output; see per-video logs")
            item.update(text_status="completed", frames=summary["frames_decoded"], decode_warning=summary.get("decode_warning"),
                        status="rendering", render_status="running")
            write_json(manifest_path, manifest)
            print(f"[text] {text_path}", flush=True)
            report = renderer(Path(item["video"]), Path(item["roi"]), output)
            video_path = Path(item["annotated_video"])
            if not report.get("finished") or not video_path.is_file() or not video_path.stat().st_size:
                raise RuntimeError("Annotated video rendering did not complete")
            item.update(status="completed", render_status="completed", rendered_frames=report["frames"])
        except KeyboardInterrupt:
            item["status"] = "cancelled"
            item["render_status" if item["text_status"] == "completed" else "text_status"] = "cancelled"
            manifest["status"] = "cancelled"
            write_json(manifest_path, manifest)
            raise
        except Exception as exc:
            import traceback
            errors += 1
            render_failed = item["text_status"] == "completed"
            item.update(status="render_failed" if render_failed else "failed", error=f"{type(exc).__name__}: {exc}")
            item["render_status" if render_failed else "text_status"] = "failed"
            traceback.print_exc()
        write_json(manifest_path, manifest)
    manifest.update(status="completed_with_errors" if errors else "completed", finished=datetime.now().isoformat())
    write_json(manifest_path, manifest)
    print(f"[batch] {len(planned) - errors}/{len(planned)} completed: {batch_dir}", flush=True)
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, help="GUI batch request JSON")
    parser.add_argument("--video", type=Path, action="append", help="Repeat for videos sharing the same cabinet/view ROI")
    parser.add_argument("--roi", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="0")
    parser.add_argument("--motion-mode", choices=("off", "shadow", "soft"), default=None)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without loading models or writing outputs")
    args = parser.parse_args()
    if args.request:
        if args.video or args.roi or args.weights:
            parser.error("--request cannot be combined with --video/--roi/--weights")
        request = json.loads(absolute(args.request).read_text(encoding="utf-8-sig"))
        batch_dir = absolute(args.request).parent
    else:
        if not args.video or not args.roi:
            parser.error("Supply --video and --roi, or use --request")
        request = {"videos": [{"video": str(v), "roi": str(args.roi)} for v in args.video],
                   "config": str(args.config), "device": args.device, "roi_conf": args.conf}
        if args.motion_mode: request["motion_mode"] = args.motion_mode
        if args.weights:
            request["weights"] = str(args.weights)
        batch_dir = absolute(args.output_root) / stamp()
    if args.check_only:
        cfg, planned = prepare_request(request)
        print(json.dumps({"validated_videos": len(planned), "roi_weights": cfg["assets"]["roi_weights"],
                          "inference": cfg["inference"], "models_loaded": False}, ensure_ascii=False), flush=True)
        return 0
    return run_batch(request, batch_dir)


if __name__ == "__main__":
    raise SystemExit(main())
