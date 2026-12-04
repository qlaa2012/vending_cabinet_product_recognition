"""Save video frames as JPEG images for inspection or image-mode inference.

PowerShell examples (run from the ``hand_baseline`` directory)::

    # Save 5 frames per second (default), with a CSV frame manifest.
    & '.\\.venv-mediapipe\\Scripts\\python.exe' `
      scripts\\extract_video_frames.py `
      --video '..\\原始视频数据\\20260926130755213692058408005641_deputy.mp4' `
      --output 'data\\frames\\20260926130755213692058408005641_deputy_5fps'

    # Save every decoded frame. Use a new, empty output directory.
    & '.\\.venv-mediapipe\\Scripts\\python.exe' `
      scripts\\extract_video_frames.py `
      --video '..\\原始视频数据\\20260926130755213692058408005641_deputy.mp4' `
      --output 'data\\frames\\20260926130755213692058408005641_deputy_all' `
      --sample-fps 0

    # Save at most 300 frames for a quick preview.
    & '.\\.venv-mediapipe\\Scripts\\python.exe' `
      scripts\\extract_video_frames.py `
      --video '..\\原始视频数据\\20260926130755213692058408005641_deputy.mp4' `
      --output 'data\\frames\\20260926130755213692058408005641_deputy_preview' `
      --sample-fps 5 `
      --max-frames 300

The output directory must be empty or new. ``frames.csv`` records the source
frame index and an FPS-derived timestamp for every saved image.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def write_jpeg(path: Path, frame, quality: int) -> None:
    """Use an encoded byte buffer so Windows paths with non-ASCII text work."""
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def extract_frames(
    video_path: Path,
    output_dir: Path,
    sample_fps: float,
    jpeg_quality: int,
    max_frames: int,
) -> int:
    if sample_fps < 0:
        raise ValueError("--sample-fps must be non-negative (0 means every frame)")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("--jpeg-quality must be in [1, 100]")
    if max_frames < 0:
        raise ValueError("--max-frames must be non-negative")
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. Use a new directory."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Video has invalid FPS: {video_path}")

    manifest = []
    frame_index = 0
    saved = 0
    next_sample_time = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            time_s = frame_index / fps
            should_save = sample_fps == 0 or time_s + 1e-9 >= next_sample_time
            if should_save:
                image_name = f"{video_path.stem}_f{frame_index:08d}.jpg"
                image_path = output_dir / image_name
                write_jpeg(image_path, frame, jpeg_quality)
                manifest.append(
                    {
                        "image": image_name,
                        "frame_index": frame_index,
                        "time_ms": round(time_s * 1000, 3),
                    }
                )
                saved += 1
                if max_frames and saved >= max_frames:
                    break
                if sample_fps > 0:
                    next_sample_time += 1.0 / sample_fps
                    while next_sample_time <= time_s + 1e-9:
                        next_sample_time += 1.0 / sample_fps
            frame_index += 1
    finally:
        cap.release()

    manifest_path = output_dir / "frames.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "frame_index", "time_ms"])
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Decoded frames: {frame_index + (1 if saved and max_frames and saved >= max_frames else 0)}")
    print(f"Saved frames: {saved}")
    print(f"Manifest: {manifest_path.resolve()}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract video frames to JPEG files")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=5.0,
        help="Output sampling rate; 0 saves every decoded frame (default: 5)",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum number of saved frames; 0 means no limit",
    )
    args = parser.parse_args()
    extract_frames(
        args.video,
        args.output,
        args.sample_fps,
        args.jpeg_quality,
        args.max_frames,
    )


if __name__ == "__main__":
    main()
