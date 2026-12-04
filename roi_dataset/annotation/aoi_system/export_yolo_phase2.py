"""Export only human-reviewed phase-2 annotations as a seven-class YOLO dataset."""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from common import DEFAULT_FRAMES, KINDS, PHASE2_CLASSES, read_csv, read_image, write_csv
from external_test_policy import external_test_cabinets
from export_yolo import overlaps
from split_phase2 import split_rows


def boxes(data: dict, width: int, height: int) -> tuple[dict[str, list[list[float]]], bool]:
    if (data.get("reviewed") is not True or data.get("phase2_reviewed") is not True
            or data.get("phase2_review_required") or data.get("annotation_schema_version") != 3):
        raise ValueError("Frame has not completed phase-2 human review")
    if (int(data.get("imageWidth", -1)), int(data.get("imageHeight", -1))) != (width, height):
        raise ValueError("Annotation dimensions do not match image")
    result: dict[str, list[list[float]]] = {name: [] for name in KINDS}
    for shape in data.get("shapes", []):
        label, points = shape.get("label"), shape.get("points")
        if label not in KINDS or not isinstance(points, list) or len(points) != 2:
            raise ValueError(f"Invalid phase-2 shape: {shape}")
        (x1, y1), (x2, y2) = points
        box = [max(0.0, min(float(x1), width)), max(0.0, min(float(y1), height)),
               max(0.0, min(float(x2), width)), max(0.0, min(float(y2), height))]
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid box coordinates: {shape}")
        result[label].append(box)
    uncertain = bool(result["ignore"] or result["multi_item_ambiguous"])
    return result, uncertain


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-cabinet", action="append", default=[])
    parser.add_argument("--exclude-cabinet", action="append", default=[])
    parser.add_argument("--train-only-cabinet", action="append", default=[],
                        help="Keep every eligible frame from these cabinets in train, even with validation")
    parser.add_argument("--include-image-list", type=Path)
    parser.add_argument("--exclude-image-list", type=Path,
                        help="Image names to exclude, for example a same-source diagnostic batch")
    parser.add_argument("--omit-other-products", action="store_true",
                        help="Export six classes through Phone; keep frames but omit other_products labels")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0,
                        help="Share of reviewed frames reserved as a source-video-disjoint test set")
    parser.add_argument("--reuse-test-summary", type=Path,
                        help="Reuse test_video_ids from an earlier export_summary.json")
    parser.add_argument("--fixed-test-csv", type=Path,
                        help="Export only the frozen test images; exclude later frames from those test groups")
    parser.add_argument("--split-group", choices=["video", "transaction"], default="transaction")
    parser.add_argument("--seed", type=int, default=20261102)
    args = parser.parse_args()
    if not 0 <= args.val_fraction < 1 or not 0 <= args.test_fraction < 1 \
            or args.val_fraction + args.test_fraction >= 1:
        parser.error("test and validation fractions must be nonnegative and sum to less than 1")
    if args.reuse_test_summary and args.test_fraction:
        parser.error("Use --reuse-test-summary with --test-fraction 0")
    if args.fixed_test_csv and not args.reuse_test_summary:
        parser.error("--fixed-test-csv requires --reuse-test-summary")
    frames_dir, output = args.frames_dir.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    approved = None
    if args.include_image_list:
        approved = {line.strip() for line in args.include_image_list.read_text(encoding="utf-8-sig").splitlines()
                    if line.strip() and not line.startswith("#")}
    excluded_images = set()
    if args.exclude_image_list:
        excluded_images = {line.strip() for line in args.exclude_image_list.read_text(encoding="utf-8-sig").splitlines()
                           if line.strip() and not line.startswith("#")}
    included, excluded = set(args.include_cabinet), set(args.exclude_cabinet)
    permanent_external = external_test_cabinets()
    forbidden = (included | set(args.train_only_cabinet)) & permanent_external
    if forbidden:
        raise ValueError(f"Permanent external-test cabinets cannot enter a training export: {sorted(forbidden)}")
    excluded |= permanent_external
    selected = []
    for row in read_csv(frames_dir / "frames.csv"):
        if included and row["cabinet_id"] not in included:
            continue
        if (row["cabinet_id"] in excluded or row["image"] in excluded_images
                or (approved is not None and row["image"] not in approved)):
            continue
        annotation = frames_dir / "annotations" / (Path(row["image"]).stem + ".json")
        if annotation.is_file():
            selected.append((row, annotation))
    if not selected:
        raise ValueError("No phase-2 reviewed frames; drafts are never exported")
    prepared = []
    skipped = Counter()
    classes = PHASE2_CLASSES[:-1] if args.omit_other_products else PHASE2_CLASSES
    for row, annotation in selected:
        image = frames_dir / "frames" / row["image"]
        frame = read_image(image)
        height, width = frame.shape[:2]
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        if data.get("imagePath") != row["image"]:
            raise ValueError(f"Annotation imagePath mismatch: {annotation}")
        try:
            grouped, uncertain = boxes(data, width, height)
        except ValueError as exc:
            raise ValueError(f"{annotation}: {exc}") from exc
        if uncertain:
            skipped["uncertain_frames"] += 1
            continue
        foreground = [box for name in classes for box in grouped[name]]
        if any(overlaps(box, area) for box in foreground for area in grouped["reflection"]):
            skipped["reflection_conflicts"] += 1
            continue
        prepared.append((row, annotation, image, width, height, grouped))
    if not prepared:
        raise ValueError("No eligible phase-2 reviewed frames after uncertainty filtering")
    fixed_test_videos = None
    if args.reuse_test_summary:
        previous = json.loads(args.reuse_test_summary.read_text(encoding="utf-8-sig"))
        if previous.get("split_group") != args.split_group or not previous.get("test_video_ids"):
            raise ValueError("Previous summary has no compatible test_video_ids")
        fixed_test_videos = set(previous["test_video_ids"])
    fixed_test_images = None
    if args.fixed_test_csv:
        fixed_test_images = {row["image"] for row in read_csv(args.fixed_test_csv)
                             if row["split"] == "test"}
        if not fixed_test_images:
            raise ValueError(f"No frozen test images in {args.fixed_test_csv}")
    splits, units = split_rows([item[0] for item in prepared], args.test_fraction,
                               args.val_fraction, args.seed, args.split_group, fixed_test_videos)
    for row, *_ in prepared:
        if row["cabinet_id"] in args.train_only_cabinet:
            if splits[row["video_id"]] == "test":
                raise ValueError(f"Train-only cabinet overlaps frozen test: {row['cabinet_id']}")
            splits[row["video_id"]] = "train"
    if args.val_fraction and not any(split == "val" for split in splits.values()):
        raise ValueError("No validation frames outside train-only cabinets")
    if fixed_test_images is not None:
        exported_test_images = {row["image"] for row, *_ in prepared
                                if splits[row["video_id"]] == "test"
                                and row["image"] in fixed_test_images}
        if exported_test_images != fixed_test_images:
            raise ValueError(f"Frozen test images missing from reviewed export: "
                             f"{sorted(fixed_test_images - exported_test_images)[:5]}")
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    manifest = []
    for row, annotation, image, width, height, grouped in prepared:
        split = splits[row["video_id"]]
        if split == "test" and fixed_test_images is not None and row["image"] not in fixed_test_images:
            counts["excluded_new_test_group_frames"] += 1
            continue
        image_out = output / "images" / split / row["image"]
        label_out = output / "labels" / split / (Path(row["image"]).stem + ".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_out)
        lines = []
        for class_id, name in enumerate(classes):
            for x1, y1, x2, y2 in grouped[name]:
                lines.append(f"{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                             f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
            counts[f"{split}_{name}"] += len(grouped[name])
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
        counts[split] += 1
        manifest.append({"image": row["image"], "video_id": row["video_id"],
                         "cabinet_id": row["cabinet_id"], "split": split,
                         "split_group": units[row["video_id"]],
                         "external_order_id": row.get("external_order_id", ""),
                         "source_mp4": row.get("source_mp4", ""),
                         "source_annotation": str(annotation)})
    if not counts["train"] or (args.val_fraction and not counts["val"]):
        raise ValueError("No exported training or validation frames")
    write_csv(output / "export_manifest.csv",
              ["image", "video_id", "cabinet_id", "split", "split_group",
               "external_order_id", "source_mp4", "source_annotation"], manifest)
    val_path = "images/val" if args.val_fraction else "images/train"
    yaml_text = f"train: images/train\nval: {val_path}\n"
    if counts["test"]:
        yaml_text += "test: images/test\n"
    yaml_text += "names:\n" + "".join(f"  {i}: {name}\n" for i, name in enumerate(classes))
    (output / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (output / "export_summary.json").write_text(json.dumps({
        "schema": "phase2_six_class" if args.omit_other_products else "phase2_seven_class",
        "other_products_policy": "omit_labels_keep_frames" if args.omit_other_products else "include_class",
        "classes": list(classes), "counts": dict(counts), "skipped": dict(skipped),
        "excluded_cabinets": sorted(excluded), "split_group": args.split_group,
        "excluded_image_list": str(args.exclude_image_list) if args.exclude_image_list else None,
        "test_fraction": args.test_fraction, "val_fraction": args.val_fraction,
        "test_video_ids": sorted(video for video, split in splits.items() if split == "test"),
        "reused_test_summary": str(args.reuse_test_summary) if args.reuse_test_summary else None,
        "fixed_test_csv": str(args.fixed_test_csv) if args.fixed_test_csv else None,
        "train_only_cabinets": sorted(set(args.train_only_cabinet)),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"counts": dict(counts), "skipped": dict(skipped),
                      "dataset": str(output / "dataset.yaml")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
