"""Package one reviewed cabinet with editable annotations and six-class labels."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = ROOT / "product_capture/aoi_system"
sys.path.insert(0, str(SYSTEM))

from common import PHASE2_CLASSES, read_csv  # noqa: E402
from export_yolo_phase2 import boxes  # noqa: E402

FRAMES = ROOT / "product_capture/datasets/aoi_top5_frames"
PROVENANCE = ROOT / "product_capture/datasets/roi_library/isolated_colleague_20261105/provenance.csv"
CLASSES = PHASE2_CLASSES[:-1]


def csv_bytes(rows: list[dict[str, str]], fields: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def yolo_label(grouped: dict, width: int, height: int) -> str:
    lines = []
    for class_id, name in enumerate(CLASSES):
        for x1, y1, x2, y2 in grouped[name]:
            lines.append(f"{class_id} {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                         f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
    return "\n".join(lines) + ("\n" if lines else "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cabinet", default="37102020")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Archive already exists: {output}")

    all_frames = read_csv(FRAMES / "frames.csv")
    rows = [row for row in all_frames if row["cabinet_id"] == args.cabinet]
    if not rows:
        parser.error(f"No indexed frames for {args.cabinet}")
    provenance = read_csv(PROVENANCE)
    source_by_image = {row["image"]: row for row in provenance}
    selected_provenance = [source_by_image[row["image"]] for row in rows
                           if row["image"] in source_by_image]
    prepared = []
    counts = Counter()
    for row in rows:
        image_name = row["image"]
        image = FRAMES / "frames" / image_name
        annotation = FRAMES / "annotations" / f"{Path(image_name).stem}.json"
        if not image.is_file() or not annotation.is_file():
            raise FileNotFoundError(f"Missing image or human review: {image_name}")
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        if data.get("imagePath") != image_name:
            raise ValueError(f"Annotation imagePath mismatch: {annotation}")
        width, height = int(data["imageWidth"]), int(data["imageHeight"])
        grouped, uncertain = boxes(data, width, height)
        if uncertain:
            raise ValueError(f"Uncertain frame cannot join this six-class package: {image_name}")
        label = yolo_label(grouped, width, height)
        counts.update({name: len(grouped[name]) for name in CLASSES})
        counts["other_products_omitted"] += len(grouped["other_products"])
        prepared.append((row, image, annotation, label))

    readme = (
        f"Cabinet: {args.cabinet}\nReviewed images: {len(prepared)}\n"
        "images/train/: original reviewed JPG frames\n"
        "annotations/: editable phase-2 human review JSON, including all labels\n"
        "labels/train/: six-class YOLO labels regenerated from those JSON files\n"
        "frames.csv: frame and video index for this cabinet\n"
        "provenance.csv: source ZIP/video metadata where available; source_video paths refer to the sender's computer\n"
        "dataset.yaml: train and val both point to images/train; val is not independent\n"
        "Classes: 0 Cylinder, 1 Cuboid, 2 Pouch, 3 Flat_Pack, 4 Irregular, 5 Phone\n"
        "other_products, reflection and other auxiliary annotations remain in JSON but are not YOLO targets.\n"
        "This cabinet is included in training and has no separate test split in this archive.\n"
        "These images originate from development videos; do not evaluate independent performance on those videos.\n"
    )
    yaml = "train: images/train\nval: images/train\nnames:\n" + "".join(
        f"  {index}: {name}\n" for index, name in enumerate(CLASSES))
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        archive.writestr("README.txt", readme)
        archive.writestr("dataset.yaml", yaml)
        archive.writestr("frames.csv", csv_bytes(rows, list(all_frames[0])))
        archive.writestr("provenance.csv", csv_bytes(selected_provenance, list(provenance[0])))
        for row, image, annotation, label in prepared:
            name = row["image"]
            archive.write(image, f"images/train/{name}")
            archive.write(annotation, f"annotations/{annotation.name}")
            archive.writestr(f"labels/train/{Path(name).stem}.txt", label)
    print(json.dumps({"archive": str(output), "images": len(prepared),
                      "annotations": len(prepared), "yolo_labels": len(prepared),
                      "provenance_rows": len(selected_provenance), "instances": dict(counts),
                      "bytes": output.stat().st_size}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
