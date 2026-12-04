"""Export fully reviewed product/phone frames to a two-class YOLO dataset."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from common import DEFAULT_FRAMES, read_csv, read_image, write_csv
from external_test_policy import external_test_cabinets

LEGACY_KINDS = {"product", "phone", "ignore", "multi_item_ambiguous", "reflection"}


def rectangles(annotation: dict, width: int, height: int) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
    if annotation.get("annotation_schema_version", 2) >= 3:
        raise ValueError("Seven-class reviews require export_yolo_phase2.py")
    if annotation.get("reviewed") is not True:
        raise ValueError("Annotation is not reviewed")
    if int(annotation.get("imageWidth", -1)) != width or int(annotation.get("imageHeight", -1)) != height:
        raise ValueError("Annotation and image dimensions differ")
    products, phones, uncertain, reflections = [], [], [], []
    for shape in annotation.get("shapes", []):
        label = shape.get("label")
        points = shape.get("points")
        if label not in LEGACY_KINDS or not isinstance(points, list) or len(points) != 2:
            raise ValueError(f"Invalid annotation shape: {shape}")
        (x1, y1), (x2, y2) = points
        box = [max(0.0, min(float(x1), width)), max(0.0, min(float(y1), height)),
               max(0.0, min(float(x2), width)), max(0.0, min(float(y2), height))]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid box coordinates: {shape}")
        target = {"product": products, "phone": phones, "reflection": reflections}.get(label, uncertain)
        target.append(box)
    return products, phones, uncertain, reflections


def overlaps(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def split_videos(rows: list[dict], test_cabinets: set[str], val_fraction: float, seed: int,
                 positive_videos: set[str], phone_videos: set[str], split_group: str) -> tuple[dict[str, str], dict[str, str]]:
    """Split by source video, or by transaction to keep dual-camera views together."""
    units: dict[str, list[str]] = {}
    unit_cabinets: dict[str, set[str]] = {}
    video_unit: dict[str, str] = {}
    for row in rows:
        video = row["video_id"]
        if split_group == "transaction" and row.get("external_order_id"):
            unit = f"{row['cabinet_id']}::{row['external_order_id']}"
        else:
            unit = video
        video_unit[video] = unit
        units.setdefault(unit, [])
        if video not in units[unit]:
            units[unit].append(video)
        unit_cabinets.setdefault(unit, set()).add(row["cabinet_id"])
    groups: dict[str, str] = {}
    for unit, videos in units.items():
        if len(unit_cabinets[unit]) > 1:
            raise ValueError(f"Split unit contains multiple cabinets: {unit}")
        for video in videos:
            groups[video] = "test" if unit_cabinets[unit].intersection(test_cabinets) else "train"
    train_units = sorted(unit for unit, videos in units.items()
                         if groups[videos[0]] == "train")
    if val_fraction == 0:
        if not train_units:
            raise ValueError("No training videos after holdout")
        return groups, video_unit
    if val_fraction > 0 and len(train_units) < 2:
        raise ValueError("Need at least two reviewed training videos to make a video-disjoint validation set")
    rng = random.Random(seed)
    rng.shuffle(train_units)
    n_val = min(len(train_units) - 1, max(1, round(len(train_units) * val_fraction)))
    positive = [unit for unit in train_units
                if any(video in positive_videos for video in units[unit])]
    negative = [unit for unit in train_units if unit not in positive]
    if val_fraction > 0 and len(positive) < 2:
        raise ValueError("Need positive reviewed frames in at least two training videos for train and val")
    validation = positive[:1] + negative[:max(0, n_val - 1)]
    if len(validation) < n_val:
        validation += positive[1:1 + (n_val - len(validation))]
    phone_units = {unit for unit in train_units if any(video in phone_videos for video in units[unit])}
    if phone_units and phone_units.issubset(validation):
        # A two-class run is unusable if all phone examples land in validation.
        for selected in validation:
            for replacement in train_units:
                if replacement in validation:
                    continue
                trial = set(validation) - {selected} | {replacement}
                if (any(unit in trial for unit in positive)
                        and any(unit not in trial for unit in positive)
                        and any(unit not in trial for unit in phone_units)):
                    validation = [replacement if unit == selected else unit for unit in validation]
                    break
            else:
                continue
            break
        else:
            raise ValueError("Cannot keep phone examples in train while retaining product-positive validation")
    if not any(unit not in validation for unit in positive):
        raise ValueError("Video split would leave training without positive frames")
    for unit in validation:
        for video in units[unit]:
            groups[video] = "val"
    if not any(value == "train" for value in groups.values()):
        raise ValueError("No training videos after holdout")
    return groups, video_unit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-cabinet", action="append", default=[], help="Whole cabinet held out as test")
    parser.add_argument("--include-cabinet", action="append", default=[],
                        help="Only include reviewed frames from this cabinet; repeatable")
    parser.add_argument("--include-video", action="append", default=[],
                        help="Only include reviewed frames from this video_id; repeatable")
    parser.add_argument("--exclude-cabinet", action="append", default=[],
                        help="Exclude this cabinet from the exported dataset; repeatable")
    parser.add_argument("--include-image-list", type=Path,
                        help="UTF-8 file of approved reviewed image names, one per line")
    parser.add_argument("--exclude-image-list", type=Path,
                        help="UTF-8 file of image names to exclude, for source isolation")
    parser.add_argument("--val-fraction", type=float, default=0.2,
                        help="Fraction of training videos; 0 exports all eligible images as train")
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--split-group", choices=["transaction", "video"], default="transaction",
                        help="Keep a transaction's main/deputy videos together; video is less strict")
    args = parser.parse_args()
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be in [0, 1)")
    frames_dir = args.frames_dir.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    rows = read_csv(frames_dir / "frames.csv")
    include_cabinets = set(args.include_cabinet)
    include_videos = set(args.include_video)
    exclude_cabinets = set(args.exclude_cabinet)
    permanent_external = external_test_cabinets()
    forbidden = (include_cabinets | set(args.test_cabinet)) & permanent_external
    if forbidden:
        raise ValueError(f"Permanent external-test cabinets require a separate evaluation export: {sorted(forbidden)}")
    exclude_cabinets |= permanent_external
    approved_images = None
    if args.include_image_list:
        approved_images = {line.strip() for line in args.include_image_list.read_text(
            encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")}
        if not approved_images:
            raise ValueError(f"Approved image list is empty: {args.include_image_list}")
    excluded_images = set()
    if args.exclude_image_list:
        excluded_images = {line.strip() for line in args.exclude_image_list.read_text(
            encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")}
        if not excluded_images:
            raise ValueError(f"Excluded image list is empty: {args.exclude_image_list}")
    reviewed = []
    for row in rows:
        if row["image"] in excluded_images:
            continue
        if approved_images is not None and row["image"] not in approved_images:
            continue
        if include_cabinets and row["cabinet_id"] not in include_cabinets:
            continue
        if include_videos and row["video_id"] not in include_videos:
            continue
        if row["cabinet_id"] in exclude_cabinets:
            continue
        annotation_path = frames_dir / "annotations" / (Path(row["image"]).stem + ".json")
        if annotation_path.is_file():
            reviewed.append((row, annotation_path))
    if not reviewed:
        raise ValueError("No human-reviewed annotations. Drafts and missing annotations are excluded.")
    reviewed_cabinets = {row["cabinet_id"] for row, _ in reviewed}
    missing_test = set(args.test_cabinet) - reviewed_cabinets
    if missing_test:
        raise ValueError(f"Test cabinets have no reviewed frames: {sorted(missing_test)}")
    positive_videos, phone_videos = set(), set()
    for row, annotation_path in reviewed:
        data = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        if data.get("reviewed") is True:
            products, phones, uncertain, reflections = rectangles(data, int(data["imageWidth"]), int(data["imageHeight"]))
            usable = (data.get("phone_reviewed") is True and not uncertain
                      and not any(overlaps(box, area) for box in products + phones for area in reflections))
            if usable and products:
                positive_videos.add(row["video_id"])
            if usable and phones:
                phone_videos.add(row["video_id"])
    splits, split_units = split_videos([row for row, _ in reviewed], set(args.test_cabinet),
                                       args.val_fraction, args.seed, positive_videos, phone_videos, args.split_group)
    if not any(splits.get(video) == "train" for video in phone_videos):
        raise ValueError("Two-class dataset needs reviewed phone boxes in at least one training video")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    counters = Counter()
    for row, annotation_path in reviewed:
        image = frames_dir / "frames" / row["image"]
        frame = read_image(image)
        h, w = frame.shape[:2]
        annotation = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
        if annotation.get("imagePath") != row["image"]:
            raise ValueError(f"Annotation imagePath mismatch: {annotation_path}")
        if annotation.get("phone_reviewed") is not True:
            counters["skipped_phone_unreviewed"] += 1
            continue
        try:
            products, phones, uncertain, reflections = rectangles(annotation, w, h)
        except ValueError as exc:
            raise ValueError(f"{annotation_path}: {exc}") from exc
        # YOLO has no native ignore-region loss in this export. Keeping these frames
        # would teach the model that unboxed ambiguous goods are background.
        if uncertain:
            counters["skipped_uncertain_frame"] += 1
            continue
        if any(overlaps(box, area) for box in products + phones for area in reflections):
            counters["skipped_conflicting_reflection"] += 1
            continue
        split = splits[row["video_id"]]
        image_out = output / "images" / split / row["image"]
        label_out = output / "labels" / split / (Path(row["image"]).stem + ".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        # Preserve raw pixels. Uncertain regions are represented by missing
        # labels; ROI filtering happens after detection.
        shutil.copy2(image, image_out)
        lines = []
        for x1, y1, x2, y2 in products:
            cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"0 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
        for x1, y1, x2, y2 in phones:
            cx, cy = (x1 + x2) / (2 * w), (y1 + y2) / (2 * h)
            bw, bh = (x2 - x1) / w, (y2 - y1) / h
            lines.append(f"1 {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
        manifest.append({
            "image": row["image"], "video_id": row["video_id"], "cabinet_id": row["cabinet_id"],
            "split": split, "split_group": split_units[row["video_id"]],
            "product_count": len(products), "phone_count": len(phones), "uncertain_count": len(uncertain),
            "reflection_count": len(reflections),
            "source_frame": str(image), "source_annotation": str(annotation_path),
        })
        counters[split] += 1
        counters[f"{split}_products"] += len(products)
        counters[f"{split}_phones"] += len(phones)
        counters[f"{split}_reflections"] += len(reflections)
        if not products and not phones:
            counters[f"{split}_reviewed_empty"] += 1
            if reflections:
                counters[f"{split}_reflection_only"] += 1
    if not counters["train"] or (args.val_fraction and not counters["val"]):
        raise ValueError("No exported train or validation frames; review more videos or change split")
    write_csv(output / "export_manifest.csv",
              ["image", "video_id", "cabinet_id", "split", "split_group", "product_count", "phone_count", "uncertain_count", "reflection_count",
               "source_frame", "source_annotation"], manifest)
    # Ultralytics requires a val key even with val=False. For a train-only
    # export the key points to train, but the trainer disables validation.
    val_path = "images/val" if args.val_fraction else "images/train"
    # Leave path unset: Ultralytics resolves relative image paths against the
    # YAML directory on both Windows and WSL. An absolute Windows path breaks WSL.
    yaml_text = f'train: images/train\nval: {val_path}\n'
    if counters["test"]:
        yaml_text += "test: images/test\n"
    yaml_text += "names:\n  0: product\n  1: phone\n"
    (output / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (output / "export_summary.json").write_text(
        json.dumps({"counts": dict(counters), "reviewed_input_frames": len(reviewed),
                    "unreviewed_frames": len(rows) - len(reviewed),
                    "test_cabinets": args.test_cabinet, "include_cabinets": args.include_cabinet,
                    "include_videos": args.include_video, "exclude_cabinets": args.exclude_cabinet,
                    "seed": args.seed, "val_fraction": args.val_fraction,
                    "approved_image_list": str(args.include_image_list) if args.include_image_list else None,
                    "excluded_image_list": str(args.exclude_image_list) if args.exclude_image_list else None,
                    "excluded_image_count": len(excluded_images),
                    "split_group": args.split_group}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(dict(counters), ensure_ascii=False, indent=2))
    print(f"Dataset: {output / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
