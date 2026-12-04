"""Evaluate a six-class ROI detector on the portable unseen-cabinet test set.

The five-class headline excludes whole frames containing Irregular ground truth.
All original images and six-class labels remain untouched in the package.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path


CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")
HEADLINE_IDS = (0, 1, 2, 3, 5)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def put_link(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parent / "dataset.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    model_path, data_path, output = args.model.resolve(), args.data.resolve(), args.output.resolve()
    if not model_path.is_file() or not data_path.is_file():
        parser.error("Model or dataset.yaml is missing")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output must be empty: {output}")
    dataset = data_path.parent
    with (dataset / "export_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len(rows) != len({row["image"] for row in rows}):
        raise ValueError("Empty or duplicate image entries in export_manifest.csv")
    summary = json.loads((dataset / "export_summary.json").read_text(encoding="utf-8-sig"))
    if summary.get("purpose") != "permanent_external_test_only" or summary.get("classes") != list(CLASSES):
        raise ValueError("This is not a six-class permanent external-test export")
    if summary["counts"]["images"] != len(rows):
        raise ValueError("Export summary and manifest image counts differ")

    keep, excluded = [], []
    gt = Counter()
    for row in rows:
        image = dataset / "images/test" / row["image"]
        label = dataset / "labels/test" / f"{Path(row['image']).stem}.txt"
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing exported image or label: {row['image']}")
        ids = [int(line.split()[0]) for line in label.read_text(encoding="ascii").splitlines() if line.strip()]
        if any(cls < 0 or cls >= len(CLASSES) for cls in ids):
            raise ValueError(f"Invalid class ID in {label}")
        if 4 in ids:
            excluded.append(row["image"])
        else:
            keep.append((image, label))
            gt.update(ids)
    if not keep or any(gt[cls] == 0 for cls in HEADLINE_IDS):
        raise ValueError("The five headline classes need ground-truth examples")

    from ultralytics import YOLO

    model = YOLO(str(model_path))
    names = {int(key): str(value) for key, value in model.names.items()}
    if names != dict(enumerate(CLASSES)):
        raise ValueError(f"Expected six-class weights, found {names}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="roi_external_eval_", dir=output.parent) as temp:
        temp_dir = Path(temp)
        images_dir, labels_dir = temp_dir / "images/test", temp_dir / "labels/test"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        for image, label in keep:
            put_link(image, images_dir / image.name)
            put_link(label, labels_dir / label.name)
        yaml = temp_dir / "dataset.yaml"
        yaml.write_text("train: images/test\nval: images/test\ntest: images/test\nnames:\n"
                        + "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES)),
                        encoding="utf-8")
        metrics = model.val(data=str(yaml), split="test", imgsz=args.imgsz,
                            batch=args.batch, workers=0, device=args.device,
                            project=str(output.parent), name=output.name,
                            exist_ok=True, plots=False, verbose=False)
    if Path(metrics.save_dir).resolve() != output:
        raise RuntimeError(f"Unexpected evaluation output: {metrics.save_dir}")
    ids = [int(cls) for cls in metrics.box.ap_class_index]
    by_class = {}
    for pos, cls in enumerate(ids):
        by_class[cls] = {
            "class_id": cls, "class_name": CLASSES[cls], "ground_truth": gt[cls],
            "precision": float(metrics.box.p[pos]), "recall": float(metrics.box.r[pos]),
            "map50": float(metrics.box.ap50[pos]), "map50_95": float(metrics.box.ap[pos]),
        }
    if set(by_class) != set(HEADLINE_IDS):
        raise RuntimeError(f"Expected five scored classes, got {sorted(by_class)}")
    class_rows = [by_class[cls] for cls in HEADLINE_IDS]
    with (output / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(class_rows[0]))
        writer.writeheader()
        writer.writerows(class_rows)
    report = {
        "model": str(model_path), "model_sha256": sha256(model_path),
        "dataset": str(data_path), "dataset_images": len(rows),
        "scored_images": len(keep), "excluded_irregular_images": excluded,
        "headline_classes": [CLASSES[cls] for cls in HEADLINE_IDS],
        "map50": sum(row["map50"] for row in class_rows) / len(class_rows),
        "map50_95": sum(row["map50_95"] for row in class_rows) / len(class_rows),
        "per_class": class_rows,
        "note": "The five-class mean excludes entire images containing Irregular GT; the detector and exported labels remain six-class.",
    }
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
