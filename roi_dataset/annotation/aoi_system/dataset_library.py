"""Index reviewed and pending detector frames across all registered cabinets.

The frame store remains the single source of images/annotations.  This catalog
records provenance and review state without copying the existing five-cab data.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from common import DEFAULT_FRAMES, DEFAULT_VIDEOS, PHASE2_CLASSES, PROJECT, URL_COLUMN, read_csv, write_csv
from external_test_policy import cabinet_dataset_role, external_test_cabinets

DEFAULT_LIBRARY = PROJECT / "resources/indexes"
PROVENANCE_CSV = "roi_library_provenance.csv"
VIDEOS_CSV = "roi_library_videos.csv"
SAMPLES_CSV = "roi_library_samples.csv"
SUMMARY_JSON = "roi_library_summary.json"
SAMPLE_FIELDS = ["image", "cabinet_id", "camera", "video_id", "external_order_id",
                 "frame_index", "time_ms", "review_state", "product_boxes", "phone_boxes",
                 "reflection_boxes", "source_batch", "source_image", "source_video",
                 "archive_split", "dataset_role", "image_path", "annotation_path"]
PROVENANCE_FIELDS = ["image", "source_batch", "source_image", "source_video", "archive_split"]
VIDEO_FIELDS = ["cabinet_id", "camera", "video_id", "video_path", "source_batch"]


def order_video_batches(videos_root: Path = DEFAULT_VIDEOS) -> dict[tuple[str, str], str]:
    """Recover the original download batch after the video roots were unified."""
    batches = {}
    for manifest in sorted((videos_root / "batches").glob("*/source_manifest.csv")):
        batch = ("order_export_20261028_top5" if manifest.parent.name == "top5" else
                 f"order_export_20261028_{manifest.parent.name}")
        for row in read_csv(manifest):
            key = row["url_path_device_id"], Path(urlsplit(row[URL_COLUMN]).path).name
            previous = batches.setdefault(key, batch)
            if previous != batch:
                raise ValueError(f"Video appears in two source batches: {key}")
    return batches


def read_optional(path: Path) -> list[dict[str, str]]:
    return read_csv(path) if path.is_file() else []


def register_videos(path: Path, additions: list[dict[str, str]]) -> None:
    """Append video references; existing registrations must agree on path."""
    existing = read_optional(path)
    by_id = {row["video_id"]: row for row in existing}
    for row in additions:
        prior = by_id.get(row["video_id"])
        if prior is not None and prior != row:
            raise ValueError(f"Conflicting video registration: {row['video_id']}")
        by_id[row["video_id"]] = row
    write_csv(path, VIDEO_FIELDS, sorted(by_id.values(), key=lambda item: item["video_id"]))


def refresh_catalog(frames_dir: Path = DEFAULT_FRAMES, library: Path = DEFAULT_LIBRARY) -> dict:
    frames_dir = frames_dir.resolve()
    library = library.resolve()
    source_index = {row["image"]: row for row in read_optional(library / PROVENANCE_CSV)}
    batch_index = order_video_batches()
    permanent_external = external_test_cabinets()
    rows = []
    counts = Counter()
    class_counts = Counter()
    for frame in read_csv(frames_dir / "frames.csv"):
        image = frame["image"]
        path = frames_dir / "frames" / image
        if not path.is_file():
            raise FileNotFoundError(f"Indexed frame missing: {path}")
        annotation = frames_dir / "annotations" / (Path(image).stem + ".json")
        draft = frames_dir / "drafts" / (Path(image).stem + ".json")
        state = "reviewed" if annotation.is_file() else "draft" if draft.is_file() else "unreviewed"
        n = Counter()
        if annotation.is_file():
            data = json.loads(annotation.read_text(encoding="utf-8-sig"))
            if data.get("reviewed") is not True:
                raise ValueError(f"Annotation in reviewed folder is not reviewed: {annotation}")
            n.update(shape.get("label") for shape in data.get("shapes", []))
            class_counts.update(n)
        source = source_index.get(image, {})
        relative_video = frame.get("source_mp4", "").replace("\\", "/")
        video_name = relative_video.rsplit("/", 1)[-1]
        source_batch = batch_index.get((frame["cabinet_id"], video_name),
                                       "order_export_20261028_top5")
        rows.append({
            "image": image, "cabinet_id": frame["cabinet_id"], "camera": frame["camera"],
            "video_id": frame["video_id"], "external_order_id": frame.get("external_order_id", ""),
            "frame_index": frame["frame_index"], "time_ms": frame["time_ms"],
            "review_state": state,
            "product_boxes": n["product"] + sum(n[name] for name in PHASE2_CLASSES if name != "Phone"),
            "phone_boxes": n["phone"] + n["Phone"],
            "reflection_boxes": n["reflection"],
            "source_batch": source.get("source_batch", source_batch),
            "source_image": source.get("source_image", ""),
            "source_video": source.get("source_video", frame.get("source_mp4", "")),
            "archive_split": source.get("archive_split", ""),
            "dataset_role": cabinet_dataset_role(frame["cabinet_id"], permanent_external),
            "image_path": str(path), "annotation_path": str(annotation) if annotation.is_file() else "",
        })
        counts[(frame["cabinet_id"], state)] += 1
    write_csv(library / SAMPLES_CSV, SAMPLE_FIELDS, rows)
    summary = {
        "frames": len(rows),
        "cabinets": {cabinet: {state: counts[(cabinet, state)] for state in
                                ("reviewed", "draft", "unreviewed")}
                     for cabinet in sorted({row["cabinet_id"] for row in rows})},
        "registered_videos": len(read_optional(library / VIDEOS_CSV)),
        "permanent_external_test_cabinets": sorted(permanent_external),
        "permanent_external_test_reviewed_frames": sum(
            counts[(cabinet, "reviewed")] for cabinet in permanent_external),
        "reviewed_class_boxes": dict(sorted(class_counts.items())),
    }
    (library / SUMMARY_JSON).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("refresh", help="Rebuild samples.csv from frames.csv and current review files")
    video = sub.add_parser("register-video", help="Make an existing source video selectable in the GUI")
    video.add_argument("--cabinet", required=True)
    video.add_argument("--camera", default="main")
    video.add_argument("--video", type=Path, required=True)
    video.add_argument("--source-batch", default="manual")
    args = parser.parse_args()
    if args.command == "register-video":
        source = args.video.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        video_id = f"{args.cabinet}__{source.stem}__{args.camera}"
        register_videos(args.library / VIDEOS_CSV, [{
            "cabinet_id": args.cabinet, "camera": args.camera, "video_id": video_id,
            "video_path": str(source), "source_batch": args.source_batch,
        }])
    print(json.dumps(refresh_catalog(args.frames_dir, args.library), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
