"""Extract frames and video-level metadata for manual product-box annotation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


IMG_EXTS = {".jpg", ".jpeg", ".png"}


def write_jpeg(path: Path, frame: object, quality: int = 95) -> None:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def read_roi(root: Path) -> Path | None:
    candidates = sorted((root / "03_roi_货柜分隔").glob("*.json"))
    return candidates[0] if candidates else None


def scaled_roi_polygons(path: Path, width: int, height: int) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    shapes = [s for s in data.get("shapes", []) if s.get("label") in {"container", "exclude", "reflection"}]
    if not shapes:
        raise ValueError(f"No container/exclude polygon in {path}")
    polygons = []
    for shape in shapes:
        points = np.asarray(shape["points"], dtype=np.float32)
        points[:, 0] *= width / float(data["imageWidth"])
        points[:, 1] *= height / float(data["imageHeight"])
        polygons.append(np.rint(points).astype(np.int32))
    return polygons


def load_manifest(root: Path) -> list[dict]:
    path = root / "manifest_videos.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_custom_manifest(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest-csv", type=Path, help="Optional selected manifest CSV; paths remain relative to --dataset-root")
    parser.add_argument("--sample-fps", type=float, default=2.0)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--max-frames-per-video", type=int, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--mask-cabinet", action="store_true", help="Mask the cabinet polygon in detector training images; preserve raw frames separately")
    args = parser.parse_args()
    if args.sample_fps < 0:
        raise ValueError("--sample-fps must be >= 0; zero means every decoded frame")

    root = args.dataset_root.resolve()
    out = args.output.resolve()
    frames_dir = out / "frames"
    if frames_dir.exists() and any(frames_dir.iterdir()):
        raise FileExistsError(f"Output is not empty: {frames_dir}")
    frames_dir.mkdir(parents=True, exist_ok=True)
    roi_path = read_roi(root)
    if args.mask_cabinet and roi_path is None:
        raise FileNotFoundError("--mask-cabinet requires a container ROI JSON")
    raw_dir = out / "raw_frames"
    if args.mask_cabinet:
        raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    videos = load_custom_manifest(args.manifest_csv) if args.manifest_csv else load_manifest(root)
    if args.max_videos:
        videos = videos[: args.max_videos]

    for video in videos:
        mp4 = root / video["mp4"]
        if not mp4.exists():
            print(f"[skip] missing video: {mp4}")
            continue
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            print(f"[skip] cannot open: {mp4}")
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        polygons = None
        index = 0
        saved = 0
        next_time = 0.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                time_s = index / fps
                select = args.sample_fps == 0 or time_s + 1e-9 >= next_time
                if select:
                    name = f"{video['video_id']}__f{index:08d}.jpg"
                    if args.mask_cabinet:
                        if polygons is None:
                            polygons = scaled_roi_polygons(roi_path, frame.shape[1], frame.shape[0])
                        write_jpeg(raw_dir / name, frame, args.jpeg_quality)
                        model_frame = frame.copy()
                        cv2.fillPoly(model_frame, polygons, (114, 114, 114))
                    else:
                        model_frame = frame
                    write_jpeg(frames_dir / name, model_frame, args.jpeg_quality)
                    rows.append({
                        "image": name,
                        "video_id": video["video_id"],
                        "frame_index": index,
                        "time_ms": round(time_s * 1000, 3),
                        "fps": fps,
                        "gt_skus": video.get("gt_summary", ""),
                        "gt_qty": video.get("qty", ""),
                        "source_mp4": video["mp4"],
                        "roi_json": str(roi_path.relative_to(root)).replace("\\", "/") if roi_path else "",
                        "cabinet_masked": int(args.mask_cabinet),
                    })
                    saved += 1
                    if args.max_frames_per_video and saved >= args.max_frames_per_video:
                        break
                    if args.sample_fps > 0:
                        next_time += 1.0 / args.sample_fps
                        while next_time <= time_s + 1e-9:
                            next_time += 1.0 / args.sample_fps
                index += 1
        finally:
            cap.release()
        print(f"{video['video_id']}: saved {saved} frames")

    with (out / "frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["image", "video_id", "frame_index", "time_ms", "fps", "gt_skus", "gt_qty", "source_mp4", "roi_json", "cabinet_masked"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    if roi_path:
        (out / "roi_source.json").write_text(roi_path.read_text(encoding="utf-8"), encoding="utf-8")
    (out / "README.txt").write_text(
        "Annotate one or more product instances per image as YOLO class 0.\n"
        "Video-level gt_skus is context only; it is not a frame label.\n"
        "Use frames/ for detector labels; raw_frames/ preserves unmasked images when --mask-cabinet is set.\n",
        encoding="utf-8",
    )
    print(f"Saved {len(rows)} frames to {frames_dir}")


if __name__ == "__main__":
    main()
