"""Extract original-domain detector frames and preserve raw frames for ROI crops."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import cv2

from common import (
    DEFAULT_FRAMES, DEFAULT_ROIS, DEFAULT_VIDEOS, DEFAULT_SOURCE_MANIFEST, ORDER_COLUMN, URL_COLUMN,
    atomic_json, read_csv, registered_video_path, roi_file, roi_polygons, sha256_file, write_csv, write_jpeg,
)
from dataset_library import DEFAULT_LIBRARY, VIDEOS_CSV, read_optional
from external_test_policy import cabinet_dataset_role, external_test_cabinets

FIELDS = [
    "image", "video_id", "cabinet_id", "camera", "external_order_id", "source_excel_row",
    "source_mp4", "frame_index", "time_ms", "fps", "roi_json", "roi_sha256", "cabinet_masked",
    "dataset_role",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-root", type=Path, default=DEFAULT_VIDEOS)
    parser.add_argument("--cabinet", help="Only extract one selected cabinet")
    parser.add_argument("--video-path", type=Path,
                        help="Extract only this registered or manifest video (useful when a cabinet has many videos)")
    parser.add_argument("--manifest", type=Path, help="Defaults to videos-root/source_manifest.csv")
    parser.add_argument("--library", type=Path,
                        help="Additional registered videos from the multi-cabinet dataset library")
    parser.add_argument("--roi-dir", type=Path, default=DEFAULT_ROIS)
    parser.add_argument("--allow-no-roi-external", action="store_true",
                        help="For permanent external-test cabinets only, extract raw detector frames without a cabinet ROI")
    parser.add_argument("--output", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--sample-fps", type=float, default=5.0, help="0 means all decoded frames")
    parser.add_argument("--max-videos-per-cabinet", type=int, default=20, help="0 means all videos")
    parser.add_argument("--max-frames-per-video", type=int, default=0, help="0 means no limit")
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--append", action="store_true", help="Add new frames without replacing earlier frames or annotations")
    args = parser.parse_args()
    if args.sample_fps < 0 or args.max_videos_per_cabinet < 0 or args.max_frames_per_video < 0:
        parser.error("Sampling and limits must be nonnegative")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("JPEG quality must be 1-100")
    root = args.videos_root.resolve()
    selected_video_path = args.video_path.resolve() if args.video_path else None
    manifest = (args.manifest or (root / "source_manifest.csv"
                if (root / "source_manifest.csv").is_file()
                else DEFAULT_SOURCE_MANIFEST)).resolve()
    output = args.output.resolve()
    counts = Counter()
    selected = []
    seen_videos = set()
    missing_videos = 0
    for row in read_optional(manifest):
        cabinet = row["url_path_device_id"]
        if args.cabinet and cabinet != args.cabinet:
            continue
        filename = Path(urlsplit(row[URL_COLUMN]).path).name
        camera = "deputy" if filename.lower().endswith("_deputy.mp4") else "main"
        video = root / cabinet / filename
        if selected_video_path and video.resolve() != selected_video_path:
            continue
        if not video.is_file():
            missing_videos += 1
            continue
        if video in seen_videos:
            continue
        if args.max_videos_per_cabinet and counts[cabinet] >= args.max_videos_per_cabinet:
            continue
        counts[cabinet] += 1
        seen_videos.add(video)
        selected.append((row, video, cabinet, camera))
    library = args.library or (DEFAULT_LIBRARY if root == DEFAULT_VIDEOS.resolve() else None)
    for entry in read_optional(library / VIDEOS_CSV) if library else []:
        cabinet, camera = entry["cabinet_id"], entry["camera"]
        if args.cabinet and cabinet != args.cabinet:
            continue
        video = registered_video_path(entry["video_path"], root)
        if video is None:
            continue
        if selected_video_path and video.resolve() != selected_video_path:
            continue
        if not video.is_file():
            missing_videos += 1
            continue
        if video in seen_videos:
            continue
        if args.max_videos_per_cabinet and counts[cabinet] >= args.max_videos_per_cabinet:
            continue
        counts[cabinet] += 1
        seen_videos.add(video)
        selected.append(({"library_video_id": entry["video_id"],
                          "library_source_mp4": str(video), "source_excel_row": ""},
                         video, cabinet, camera))
    # Accept user-provided videos without a private order spreadsheet.
    for video in sorted(root.glob("*/*.mp4")):
        cabinet = video.parent.name
        camera = "deputy" if video.name.lower().endswith("_deputy.mp4") else "main"
        if args.cabinet and cabinet != args.cabinet:
            continue
        if selected_video_path and video.resolve() != selected_video_path:
            continue
        if video in seen_videos:
            continue
        if args.max_videos_per_cabinet and counts[cabinet] >= args.max_videos_per_cabinet:
            continue
        counts[cabinet] += 1
        seen_videos.add(video)
        selected.append(({"library_video_id": f"{cabinet}__{video.stem}__{camera}",
                          "library_source_mp4": str(video), "source_excel_row": ""},
                         video, cabinet, camera))
    if not selected:
        raise ValueError(f"No downloaded videos found under {root}")
    permanent_external = external_test_cabinets()
    roi_paths = {(cabinet, camera): roi_file(args.roi_dir.resolve(), cabinet, camera)
                 for _, _, cabinet, camera in selected}
    missing_rois = [str(path) for (cabinet, _), path in roi_paths.items()
                    if not path.is_file() and not (args.allow_no_roi_external and cabinet in permanent_external)]
    if missing_rois:
        raise FileNotFoundError("Calibrate these cabinet/camera ROIs first:\n" + "\n".join(missing_rois))
    metadata_path = output / "frames.csv"
    old_rows = read_csv(metadata_path) if metadata_path.is_file() else []
    for old_row in old_rows:
        old_row["dataset_role"] = cabinet_dataset_role(old_row["cabinet_id"], permanent_external)
    if old_rows and not args.append:
        raise FileExistsError(f"Frame set already exists: {output}. Use --append or a new output directory")
    old_names = {row["image"] for row in old_rows}
    for old in old_names:
        if not (output / "frames" / old).is_file() or not (output / "raw_frames" / old).is_file():
            raise FileNotFoundError(f"Tracked frame missing from existing dataset: {old}")
    roi_hashes = {key: sha256_file(path) for key, path in roi_paths.items() if path.is_file()}
    for row in old_rows:
        key = (row["cabinet_id"], row["camera"])
        if key in roi_hashes and row["roi_sha256"] and row["roi_sha256"] != roi_hashes[key]:
            raise ValueError(f"ROI changed for {key}; use a new frame set instead of --append")
    (output / "frames").mkdir(parents=True, exist_ok=True)
    (output / "raw_frames").mkdir(parents=True, exist_ok=True)
    new_rows = []
    skipped_existing = 0
    recovered_orphans = 0
    for row, video, cabinet, camera in selected:
        video_id = row.get("library_video_id") or f"{cabinet}__{row[ORDER_COLUMN]}__{camera}"
        order = row.get(ORDER_COLUMN) or video_id.split("__", 1)[1].rsplit("__", 1)[0]
        roi = roi_paths[(cabinet, camera)]
        has_roi = roi.is_file()
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"[skip] Cannot open video: {video}")
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        frame_index = 0
        sampled = 0
        next_time = 0.0
        polygons = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                time_s = frame_index / fps
                use = args.sample_fps == 0 or time_s + 1e-9 >= next_time
                if use:
                    sampled += 1
                    image = f"{video_id}__f{frame_index:08d}.jpg"
                    if image not in old_names:
                        if polygons is None and has_roi:
                            polygons = roi_polygons(roi, frame.shape[1], frame.shape[0])
                        raw_path = output / "raw_frames" / image
                        detector_path = output / "frames" / image
                        if raw_path.exists() or detector_path.exists():
                            stem = Path(image).stem
                            if (output / "annotations" / f"{stem}.json").exists() or (output / "drafts" / f"{stem}.json").exists():
                                raise FileExistsError(f"Untracked frame has annotation/draft: {image}")
                            recovered_orphans += 1
                        # Keep detector input in the original image domain. ROI is
                        # applied after detection when filtering boxes.
                        write_jpeg(raw_path, frame, args.jpeg_quality)
                        write_jpeg(detector_path, frame, args.jpeg_quality)
                        new_rows.append({
                            "image": image, "video_id": video_id, "cabinet_id": cabinet, "camera": camera,
                            "external_order_id": order, "source_excel_row": row["source_excel_row"],
                            "source_mp4": row.get("library_source_mp4") or str(video.relative_to(root)).replace("\\", "/"),
                            "frame_index": frame_index, "time_ms": round(time_s * 1000, 3),
                            "fps": round(fps, 6), "roi_json": str(roi) if has_roi else "",
                            "roi_sha256": roi_hashes.get((cabinet, camera), ""), "cabinet_masked": 0,
                            "dataset_role": cabinet_dataset_role(cabinet, permanent_external),
                        })
                    else:
                        skipped_existing += 1
                    if args.sample_fps:
                        next_time += 1.0 / args.sample_fps
                        while next_time <= time_s + 1e-9:
                            next_time += 1.0 / args.sample_fps
                    if args.max_frames_per_video and sampled >= args.max_frames_per_video:
                        break
                frame_index += 1
        finally:
            cap.release()
        write_csv(metadata_path, FIELDS, old_rows + new_rows)
        print(f"{cabinet}/{video.name}: sampled={sampled}")
    all_rows = old_rows + new_rows
    write_csv(metadata_path, FIELDS, all_rows)
    summary = {
        "videos_root": str(root), "manifest": str(manifest), "roi_dir": str(args.roi_dir.resolve()),
        "selected_local_videos": len(selected), "missing_videos_in_manifest": missing_videos,
        "new_frames": len(new_rows), "existing_frames_skipped": skipped_existing,
        "recovered_untracked_frames": recovered_orphans,
        "total_frames": len(all_rows), "sample_fps": args.sample_fps,
        "detector_input": "raw",
        "counts_by_cabinet": dict(counts),
    }
    atomic_json(output / "prepare_summary.json", summary)
    print(f"New frames: {len(new_rows)}; total frames: {len(all_rows)}; metadata: {metadata_path}")


if __name__ == "__main__":
    main()
