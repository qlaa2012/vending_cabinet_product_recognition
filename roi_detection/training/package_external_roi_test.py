"""Package one frozen external-cabinet YOLO test export for the compute machine."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "product_capture/aoi_system/permanent_external_test_cabinets.json"
EVALUATOR = Path(__file__).with_name("evaluate_external_roi.py")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination .zip, must not exist")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if not (dataset / "dataset.yaml").is_file():
        parser.error(f"Missing exported dataset: {dataset}")
    if output.exists():
        parser.error(f"Archive already exists: {output}")
    summary = json.loads((dataset / "export_summary.json").read_text(encoding="utf-8-sig"))
    if summary.get("purpose") != "permanent_external_test_only":
        raise ValueError("Only permanent external-test exports can be packaged here")
    with (dataset / "export_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != summary["counts"]["images"] or len(rows) != len({r["image"] for r in rows}):
        raise ValueError("Manifest, summary, and unique image counts differ")
    external = set(json.loads(REGISTRY.read_text(encoding="utf-8-sig"))["cabinets"])
    if any(row["cabinet_id"] not in external or row["split"] != "test" for row in rows):
        raise ValueError("A non-external or non-test row was found")
    files = [dataset / name for name in ("dataset.yaml", "export_manifest.csv", "export_summary.json")]
    irregular_images = []
    counts = Counter()
    for row in rows:
        image_name = row["image"]
        image = dataset / "images/test" / image_name
        label = dataset / "labels/test" / f"{Path(image_name).stem}.txt"
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f"Missing image or YOLO label: {image_name}")
        ids = [int(line.split()[0]) for line in label.read_text(encoding="ascii").splitlines() if line.strip()]
        counts.update(ids)
        if 4 in ids:
            irregular_images.append(image_name)
        files.extend((image, label))
    if len(list((dataset / "images/test").glob("*.jpg"))) != len(rows):
        raise ValueError("Export contains images not listed in manifest")
    readme = (
        "# Permanent unseen-cabinet ROI detector test set\n\n"
        f"Frozen reviewed images: {len(rows)} from {len({r['cabinet_id'] for r in rows})} cabinets.\n"
        "images/test and labels/test are six-class YOLO test data.\n"
        "Class IDs: 0 Cylinder, 1 Cuboid, 2 Pouch, 3 Flat_Pack, 4 Irregular, 5 Phone.\n"
        f"Irregular appears in {len(irregular_images)} images; the headline evaluator excludes those whole images.\n"
        "The archive keeps every original image and its six-class label for traceability.\n"
        "Cabinet IDs come from video URLs, not the misaligned source Excel device column.\n"
        "These cabinets must never join training or validation. Evaluate fixed weights only.\n\n"
        "On the compute machine, extract this ZIP and run in the Ultralytics environment:\n"
        "python evaluate_external_roi.py --model /path/to/weight.pt --output results/weight_name\n"
        "Optional: --device 0 --imgsz 640 --batch 16. The script writes summary.json and per_class_metrics.csv.\n"
        "Use a distinct output directory for each weight. The script checks the weight SHA-256.\n"
    )
    contents = {
        "purpose": "permanent_external_test_only", "images": len(rows),
        "cabinets": len({row["cabinet_id"] for row in rows}),
        "videos": len({row["video_id"] for row in rows}),
        "class_instances": {summary["classes"][cls]: counts[cls] for cls in range(len(summary["classes"]))},
        "irregular_images_excluded_from_headline": irregular_images,
        "source_export": str(dataset),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = output.stem
    with zipfile.ZipFile(output, "x", allowZip64=True) as archive:
        archive.writestr(f"{prefix}/README.md", readme)
        archive.writestr(f"{prefix}/CONTENTS.json", json.dumps(contents, ensure_ascii=False, indent=2))
        archive.write(REGISTRY, f"{prefix}/permanent_external_test_cabinets.json")
        archive.write(EVALUATOR, f"{prefix}/evaluate_external_roi.py")
        for file in files:
            compression = zipfile.ZIP_STORED if file.suffix.lower() == ".jpg" else zipfile.ZIP_DEFLATED
            archive.write(file, f"{prefix}/{file.relative_to(dataset).as_posix()}",
                          compress_type=compression)
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP integrity check failed: {bad}")
        expected_members = len(files) + 4
        if len(archive.namelist()) != expected_members:
            raise ValueError("ZIP member count differs from the frozen file list")
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size,
                      "sha256": sha256(output), **contents}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
