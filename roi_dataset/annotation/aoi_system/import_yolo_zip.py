"""Audit and import a reviewed YOLO ZIP into the multi-cabinet frame library.

The source class IDs are checked by name.  The import writes editable reviewed
JSON and frame metadata; it never edits an exported training set or a run.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PureWindowsPath

from PIL import Image

from common import DEFAULT_DEVELOPMENT, DEFAULT_FRAMES, DEFAULT_ROIS, PROJECT, read_csv, sha256_file, write_csv
from dataset_library import (DEFAULT_LIBRARY, PROVENANCE_CSV, VIDEOS_CSV, PROVENANCE_FIELDS,
                             read_optional, refresh_catalog, register_videos)
from prepare_frames import FIELDS

DEFAULT_ARCHIVE = PROJECT / "resources/source_archives/yolo_dataset_20261105_update1.zip"
DEFAULT_SOURCE_VIDEOS = DEFAULT_DEVELOPMENT / "01_videos_视频及结果"
DEFAULT_SOURCE_ROI = DEFAULT_DEVELOPMENT / "03_roi_货柜分隔/37102020.json"
FRAME_PATTERN = re.compile(r"^(?P<video_key>.+)_frame_(?P<frame>\d+)$")
SOURCE_LABELS = {0: "product", 1: "reflection", 2: "phone"}


def entries_by_suffix(zf: zipfile.ZipFile, folder: str, suffix: str) -> dict[str, zipfile.ZipInfo]:
    result = {}
    for entry in zf.infolist():
        parts = entry.filename.split("/")
        if len(parts) >= 3 and parts[1] == folder and entry.filename.endswith(suffix):
            expected_depth = 3 if folder == "annotations" else 4
            if entry.is_dir() or len(parts) != expected_depth:
                continue
            if entry.filename.startswith("/") or ".." in parts:
                raise ValueError(f"Unsafe ZIP member: {entry.filename}")
            key = parts[-1]
            if key in result:
                raise ValueError(f"Duplicate {folder} member name: {key}")
            result[key] = entry
    return result


def read_member(zf: zipfile.ZipFile, entry: zipfile.ZipInfo) -> bytes:
    return zf.read(entry)


def audit(zf: zipfile.ZipFile, cabinet: str, source_videos: Path) -> tuple[list[dict], dict]:
    roots = {entry.filename.split("/")[0] for entry in zf.infolist() if entry.filename}
    if len(roots) != 1:
        raise ValueError(f"Expected one ZIP root, got {roots}")
    root = roots.pop()
    expected_yaml = f"{root}/data.yaml"
    if expected_yaml not in zf.namelist():
        raise ValueError("Missing data.yaml")
    yaml_text = zf.read(expected_yaml).decode("utf-8-sig")
    for class_id, archive_name in ((0, "product"), (1, "reflection"), (2, "mobile_phone")):
        if not re.search(rf"^\s*{class_id}:\s*{archive_name}\s*$", yaml_text, re.MULTILINE):
            raise ValueError(f"Unexpected class {class_id}; inspect data.yaml before import")
    image_entries = entries_by_suffix(zf, "images", ".jpg")
    label_entries = entries_by_suffix(zf, "labels", ".txt")
    annotation_entries = entries_by_suffix(zf, "annotations", ".json")
    image_keys = {Path(name).stem for name in image_entries}
    label_keys = {Path(name).stem for name in label_entries}
    if image_keys != label_keys:
        raise ValueError(f"Images/labels mismatch: images_only={len(image_keys-label_keys)}, "
                         f"labels_only={len(label_keys-image_keys)}")
    source_meta = {}
    source_paths = {}
    for name, entry in annotation_entries.items():
        key = Path(name).stem
        doc = json.loads(read_member(zf, entry).decode("utf-8-sig"))
        if doc.get("classes") != ["product", "reflection", "mobile_phone"]:
            raise ValueError(f"Annotation class order differs: {name}")
        video_name = PureWindowsPath(doc["videoPath"]).name
        if video_name != doc["videoName"]:
            raise ValueError(f"Video name/path mismatch: {name}")
        parent = PureWindowsPath(doc["videoPath"]).parent.name
        if parent.startswith("视频及结果4"):
            raise ValueError(f"Unexpected video-4 source: {name}")
        local = source_videos / parent / video_name
        if not local.is_file():
            found = list(source_videos.rglob(video_name))
            if len(found) != 1:
                raise FileNotFoundError(f"Cannot map source video uniquely: {name}: {found}")
            local = found[0]
        source_paths[key] = local.resolve()
        source_meta[key] = doc
    records = []
    counts = Counter()
    by_video = Counter()
    for name, image_entry in sorted(image_entries.items()):
        match = FRAME_PATTERN.fullmatch(Path(name).stem)
        if match is None:
            raise ValueError(f"Unexpected frame filename: {name}")
        key = match["video_key"]
        frame_index = int(match["frame"])
        meta = source_meta.get(key)
        if meta is None:
            raise ValueError(f"Missing per-video annotation JSON for {name}")
        frame_meta = meta["frames"].get(str(frame_index))
        if frame_meta is None or frame_meta.get("status") not in {"labeled", "empty"}:
            raise ValueError(f"Frame not reviewed in source annotation: {name}")
        with Image.open(io.BytesIO(read_member(zf, image_entry))) as picture:
            width, height = picture.size
            picture.verify()
        label_entry = label_entries[Path(name).with_suffix(".txt").name]
        label_text = read_member(zf, label_entry).decode("utf-8-sig")
        shapes = []
        classes = Counter()
        decoded_boxes = []
        for line in label_text.splitlines():
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"Invalid YOLO line: {name}: {line}")
            class_id = int(fields[0])
            if class_id not in SOURCE_LABELS:
                raise ValueError(f"Unknown class ID {class_id}: {name}")
            cx, cy, bw, bh = map(float, fields[1:])
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
            if not (0 <= x1 < x2 <= 1.00001 and 0 <= y1 < y2 <= 1.00001):
                raise ValueError(f"Invalid YOLO box: {name}: {line}")
            decoded_boxes.append((class_id, (x1, y1, x2, y2)))
            shapes.append({"label": SOURCE_LABELS[class_id], "shape_type": "rectangle",
                           "points": [[round(x1 * width, 4), round(y1 * height, 4)],
                                      [round(min(x2, 1) * width, 4), round(min(y2, 1) * height, 4)]]})
            classes[class_id] += 1
        if classes != Counter(box["classId"] for box in frame_meta.get("boxes", [])):
            raise ValueError(f"YOLO label disagrees with source reviewed annotation: {name}")
        source_boxes = [(int(box["classId"]), tuple(map(float, box["box"])))
                        for box in frame_meta.get("boxes", [])]
        remaining = list(source_boxes)
        for class_id, coords in decoded_boxes:
            found = next((i for i, (original_class, original_coords) in enumerate(remaining)
                          if class_id == original_class
                          and max(abs(a - b) for a, b in zip(coords, original_coords)) < 0.0001), None)
            if found is None:
                raise ValueError(f"YOLO box coordinates disagree with reviewed source: {name}")
            remaining.pop(found)
        if frame_meta.get("status") == "empty" and shapes:
            raise ValueError(f"Empty-reviewed frame has boxes: {name}")
        camera = "deputy" if meta["videoName"].lower().endswith("_deputy.mp4") else "main"
        video_id = f"{cabinet}__{key}__{camera}"
        target = f"{video_id}__f{frame_index:08d}.jpg"
        source_video = source_paths[key]
        split = image_entry.filename.split("/")[2]
        if split not in {"train", "val"}:
            raise ValueError(f"Unexpected archived split: {split}")
        records.append({"image": target, "zip_image": image_entry, "source_image": name,
                        "source_video": source_video, "source_video_id": key, "video_id": video_id,
                        "cabinet_id": cabinet, "camera": camera, "frame_index": frame_index,
                        "fps": float(meta["fps"]), "width": width, "height": height,
                        "archive_split": split, "shapes": shapes})
        by_video[video_id] += 1
        counts[split] += 1
        counts["product_boxes"] += classes[0]
        counts["reflection_boxes"] += classes[1]
        counts["phone_boxes"] += classes[2]
        if not shapes:
            counts["reviewed_empty"] += 1
    if len(by_video) != len(source_meta):
        raise ValueError("Some per-video source annotations have no images")
    report = {"cabinet_id": cabinet, "images": len(records), "videos": len(by_video),
              "counts": dict(counts), "source_video_groups": sorted({p.parent.name for p in source_paths.values()}),
              "source_video_paths_verified": len(source_paths)}
    return records, report


def import_records(zf: zipfile.ZipFile, records: list[dict], report: dict,
                   archive: Path, frames_dir: Path, library: Path, roi_dir: Path,
                   source_roi: Path, batch: str) -> None:
    frames_dir, library, roi_dir = frames_dir.resolve(), library.resolve(), roi_dir.resolve()
    if not source_roi.is_file():
        raise FileNotFoundError(source_roi)
    roi_doc = json.loads(source_roi.read_text(encoding="utf-8-sig"))
    if not any(shape.get("label") == "container" for shape in roi_doc.get("shapes", [])):
        raise ValueError("Source ROI lacks a container polygon")
    roi_path = roi_dir / f"{report['cabinet_id']}_main.json"
    if roi_path.is_file() and sha256_file(roi_path) != sha256_file(source_roi):
        raise FileExistsError(f"ROI already exists with different content: {roi_path}")
    old_rows = read_csv(frames_dir / "frames.csv")
    known_images = {row["image"] for row in old_rows}
    if any(record["image"] in known_images for record in records):
        raise FileExistsError("Some imported frames already appear in frames.csv; refusing duplicate import")
    prior_sources = read_optional(library / PROVENANCE_CSV)
    if any(row["source_batch"] == batch for row in prior_sources):
        raise FileExistsError(f"Source batch already registered: {batch}")
    for record in records:
        image = record["image"]
        for path in (frames_dir / "frames" / image, frames_dir / "raw_frames" / image,
                     frames_dir / "annotations" / (Path(image).stem + ".json")):
            if path.exists():
                raise FileExistsError(f"Import target already exists: {path}")
        if abs(record["width"] / record["height"] - roi_doc["imageWidth"] / roi_doc["imageHeight"]) > 0.01:
            raise ValueError(f"Source ROI aspect ratio mismatch: {image}")
    roi_dir.mkdir(parents=True, exist_ok=True)
    if not roi_path.exists():
        shutil.copy2(source_roi, roi_path)
    roi_hash = sha256_file(roi_path)
    new_rows, provenance, videos = [], [], {}
    for record in records:
        image = record["image"]
        content = read_member(zf, record["zip_image"])
        for folder in ("frames", "raw_frames"):
            path = frames_dir / folder / image
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        annotation = {
            "imagePath": image, "imageWidth": record["width"], "imageHeight": record["height"],
            "reviewed": True, "phone_reviewed": True, "shapes": record["shapes"],
            "source": "reviewed_external_dataset", "source_batch": batch,
            "source_zip_image": record["source_image"],
        }
        path = frames_dir / "annotations" / (Path(image).stem + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(annotation, ensure_ascii=False, indent=2), encoding="utf-8")
        video = record["source_video"]
        new_rows.append({
            "image": image, "video_id": record["video_id"], "cabinet_id": record["cabinet_id"],
            "camera": record["camera"], "external_order_id": record["source_video_id"],
            "source_excel_row": "", "source_mp4": str(video),
            "frame_index": record["frame_index"],
            "time_ms": round(record["frame_index"] / record["fps"] * 1000, 3),
            "fps": round(record["fps"], 6), "roi_json": str(roi_path),
            "roi_sha256": roi_hash, "cabinet_masked": 0,
        })
        provenance.append({"image": image, "source_batch": batch,
                           "source_image": record["source_image"], "source_video": str(video),
                           "archive_split": record["archive_split"]})
        videos[record["video_id"]] = {
            "cabinet_id": record["cabinet_id"], "camera": record["camera"],
            "video_id": record["video_id"], "video_path": str(video), "source_batch": batch,
        }
    # Commit indices only after every image and reviewed JSON has been written.
    write_csv(frames_dir / "frames.csv", FIELDS, old_rows + new_rows)
    write_csv(library / PROVENANCE_CSV, PROVENANCE_FIELDS, prior_sources + provenance)
    register_videos(library / VIDEOS_CSV, list(videos.values()))
    report.update({"source_batch": batch, "source_archive": str(archive),
                   "archive_sha256": sha256_file(archive), "roi_path": str(roi_path),
                   "class_mapping": {"0": "product", "1": "reflection", "2": "phone"},
                   "original_split_retained_as_provenance_only": True})
    (library / f"{batch}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    refresh_catalog(frames_dir, library)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--cabinet", default="37102020")
    parser.add_argument("--source-videos", type=Path, default=DEFAULT_SOURCE_VIDEOS)
    parser.add_argument("--source-roi", type=Path, default=DEFAULT_SOURCE_ROI)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--roi-dir", type=Path, default=DEFAULT_ROIS)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--batch", default="yolo_dataset_20261105_update1")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    archive = args.archive.resolve()
    with zipfile.ZipFile(archive) as zf:
        records, report = audit(zf, args.cabinet, args.source_videos.resolve())
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not args.audit_only:
            import_records(zf, records, report, archive, args.frames_dir, args.library,
                           args.roi_dir, args.source_roi.resolve(), args.batch)
            print(f"Imported {len(records)} reviewed frames into {args.frames_dir}")


if __name__ == "__main__":
    main()
