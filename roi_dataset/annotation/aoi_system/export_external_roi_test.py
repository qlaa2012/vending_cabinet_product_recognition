"""Export reviewed permanent unseen-cabinet frames for evaluation only.

The output has a YOLO test split. Project training entry points reject its
cabinet IDs even if this dataset.yaml is supplied through --data.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from common import DEFAULT_FRAMES, PHASE2_CLASSES, read_csv, read_image, write_csv
from export_yolo import overlaps
from export_yolo_phase2 import boxes
from external_test_policy import REGISTRY, external_test_cabinets


CLASSES = PHASE2_CLASSES[:-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-image-list", type=Path,
                        help="Optional UTF-8 image-name list to freeze the chosen ~200 reviewed frames")
    args = parser.parse_args()
    frames_dir, output = args.frames_dir.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be empty: {output}")
    registered = external_test_cabinets()
    wanted = None
    if args.include_image_list:
        wanted = {line.strip() for line in args.include_image_list.read_text(
            encoding="utf-8-sig").splitlines() if line.strip() and not line.startswith("#")}
        if not wanted:
            raise ValueError("External test image list is empty")
    rows = [row for row in read_csv(frames_dir / "frames.csv")
            if row["cabinet_id"] in registered and (wanted is None or row["image"] in wanted)]
    if wanted is not None and wanted != {row["image"] for row in rows}:
        raise ValueError(f"Unknown or non-external images in list: {sorted(wanted - {row['image'] for row in rows})[:5]}")
    if not rows:
        raise ValueError("No frames from permanent external-test cabinets are indexed yet")
    prepared = []
    skipped = Counter()
    for row in rows:
        annotation = frames_dir / "annotations" / (Path(row["image"]).stem + ".json")
        if not annotation.is_file():
            if wanted is not None:
                raise ValueError(f"Selected external-test frame has no reviewed annotation: {row['image']}")
            continue
        image = frames_dir / "frames" / row["image"]
        frame = read_image(image)
        height, width = frame.shape[:2]
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        if data.get("imagePath") != row["image"]:
            raise ValueError(f"Annotation imagePath mismatch: {annotation}")
        grouped, uncertain = boxes(data, width, height)
        if uncertain or any(overlaps(box, area) for name in CLASSES
                            for box in grouped[name] for area in grouped["reflection"]):
            if wanted is not None:
                raise ValueError(f"Selected external-test frame is uncertain or has conflicting reflection: {row['image']}")
            skipped["uncertain_or_reflection_conflict"] += 1
            continue
        prepared.append((row, image, width, height, grouped))
    if not prepared:
        raise ValueError("No eligible reviewed external-test frames")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    counts = Counter()
    for row, image, width, height, grouped in prepared:
        image_out = output / "images/test" / row["image"]
        label_out = output / "labels/test" / (Path(row["image"]).stem + ".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_out)
        lines = []
        for class_id, name in enumerate(CLASSES):
            for x1, y1, x2, y2 in grouped[name]:
                lines.append(f"{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                             f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
            counts[name] += len(grouped[name])
        label_out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
        manifest.append({"image": row["image"], "cabinet_id": row["cabinet_id"],
                         "video_id": row["video_id"], "external_order_id": row.get("external_order_id", ""),
                         "source_mp4": row.get("source_mp4", ""), "split": "test"})
        counts["images"] += 1
        counts[f"cabinet:{row['cabinet_id']}"] += 1
    write_csv(output / "export_manifest.csv",
              ["image", "cabinet_id", "video_id", "external_order_id", "source_mp4", "split"], manifest)
    # Ultralytics val split=test needs a syntactically complete dataset YAML.
    # The project training entry points reject this manifest before model load.
    (output / "dataset.yaml").write_text(
        "train: images/test\nval: images/test\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)), encoding="utf-8")
    (output / "export_summary.json").write_text(json.dumps({
        "purpose": "permanent_external_test_only", "registry": str(REGISTRY),
        "classes": list(CLASSES), "counts": dict(counts), "skipped": dict(skipped),
        "include_image_list": str(args.include_image_list) if args.include_image_list else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"images": counts["images"], "cabinets": sum(
        key.startswith("cabinet:") for key in counts), "skipped": dict(skipped),
        "dataset": str(output / "dataset.yaml")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
