"""List downloaded cabinets, draw one camera ROI, or preview alignment."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from common import DEFAULT_ROIS, DEFAULT_VIDEOS, DEFAULT_SOURCE_MANIFEST, URL_COLUMN, read_csv, registered_video_path, roi_file, roi_polygons, write_jpeg
from dataset_library import DEFAULT_LIBRARY, VIDEOS_CSV, read_optional
from video_frames import read_video_frame


def camera_of(filename: str) -> str:
    return "deputy" if filename.lower().endswith("_deputy.mp4") else "main"


def available_videos(manifest: Path, videos_root: Path, library: Path | None = None) -> dict[tuple[str, str], list[Path]]:
    groups: dict[tuple[str, str], list[Path]] = {}
    if not manifest.is_file():
        manifest = DEFAULT_SOURCE_MANIFEST
    for row in read_optional(manifest):
        cabinet = row["url_path_device_id"]
        filename = Path(urlsplit(row[URL_COLUMN]).path).name
        camera = camera_of(filename)
        video = videos_root / cabinet / filename
        group = groups.setdefault((cabinet, camera), [])
        if video.is_file() and video not in group:
            group.append(video)
    library = library or (DEFAULT_LIBRARY if videos_root.resolve() == DEFAULT_VIDEOS.resolve() else None)
    for row in read_optional(library / VIDEOS_CSV) if library else []:
        video = registered_video_path(row["video_path"], videos_root)
        if video is None:
            continue
        group = groups.setdefault((row["cabinet_id"], row["camera"]), [])
        if video.is_file() and video not in group:
            group.append(video)
    # Local videos can be indexed without the company order manifest.
    for video in videos_root.glob("*/*.mp4"):
        key = video.parent.name, camera_of(video.name)
        group = groups.setdefault(key, [])
        if video not in group:
            group.append(video)
    return groups


def preview(cabinet: str, camera: str, videos: list[Path], roi: Path, output: Path,
            time_s: float | None, enhance: bool = False, fill: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    saved = 0
    sample_count = min(5, len(videos))
    indices = sorted({round(i * (len(videos) - 1) / max(1, sample_count - 1)) for i in range(sample_count)})
    for video in [videos[i] for i in indices]:
        try:
            frame, _index, _actual, _fps, _count, _end = read_video_frame(video, seconds=time_s)
        except RuntimeError:
            continue
        polygons = roi_polygons(roi, frame.shape[1], frame.shape[0])
        preview_frame = frame.copy()
        if enhance:
            lab = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
            preview_frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        if fill:
            overlay = preview_frame.copy()
            cv2.fillPoly(overlay, polygons, (114, 114, 114))
            preview_frame = cv2.addWeighted(preview_frame, 0.65, overlay, 0.35, 0)
        cv2.polylines(preview_frame, polygons, True, (0, 0, 255), 3)
        for polygon in polygons:
            for x, y in polygon:
                cv2.circle(preview_frame, (int(x), int(y)), 4, (0, 255, 255), -1)
        write_jpeg(output / f"{cabinet}_{camera}_{saved + 1:02d}.jpg", preview_frame)
        saved += 1
    print(f"Saved {saved} ROI preview images to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--manifest", type=Path, help="Defaults to videos-root/source_manifest.csv")
    parser.add_argument("--roi-dir", type=Path, default=DEFAULT_ROIS)
    parser.add_argument("--cabinet", help="Draw or preview ROI for this cabinet; omit to list")
    parser.add_argument("--camera", choices=["main", "deputy"], default="main")
    parser.add_argument("--video", type=Path, help="Specific representative video for drawing")
    parser.add_argument("--time", type=float, default=None,
                        help="Seconds in video; default is the middle frame")
    parser.add_argument("--preview", action="store_true", help="Write alignment previews instead of opening GUI")
    parser.add_argument("--enhance", action="store_true", help="Display-only CLAHE for ROI preview")
    parser.add_argument("--fill", action="store_true", help="Show a light gray fill in ROI preview")
    args = parser.parse_args()
    videos_root = args.videos_root.resolve()
    manifest = (args.manifest or (videos_root / "source_manifest.csv"
                if (videos_root / "source_manifest.csv").is_file()
                else DEFAULT_SOURCE_MANIFEST)).resolve()
    groups = available_videos(manifest, videos_root)
    if not args.cabinet:
        for (cabinet, camera), videos in sorted(groups.items()):
            roi = roi_file(args.roi_dir, cabinet, camera)
            print(f"{cabinet}\t{camera}\tlocal_videos={len(videos)}\troi={'ready' if roi.is_file() else 'missing'}")
        return
    key = args.cabinet, args.camera
    if key not in groups:
        parser.error(f"Cabinet/camera {key} is absent from the manifest")
    roi = roi_file(args.roi_dir, *key)
    if args.preview:
        if not roi.is_file():
            raise FileNotFoundError(f"Draw ROI first: {roi}")
        preview(*key, groups[key], roi, args.roi_dir / "previews" / args.cabinet,
                args.time, args.enhance, args.fill)
        return
    video = args.video or (groups[key][0] if groups[key] else None)
    if video is None or not video.is_file():
        raise FileNotFoundError(f"No downloaded video for {key}")
    if camera_of(video.name) != args.camera:
        parser.error(f"Selected video camera does not match --camera {args.camera}")
    if roi.exists():
        raise FileExistsError(f"ROI exists: {roi}. Move or version it before redrawing.")
    draw_script = Path(__file__).resolve().parents[3] / "roi_detection/training/draw_cabinet_roi.py"
    command = [sys.executable, str(draw_script), "--video", str(video), "--output", str(roi)]
    if args.time is not None:
        command += ["--time", str(args.time)]
    subprocess.run(command, check=True)
    print(f"ROI: {roi}")


if __name__ == "__main__":
    main()
