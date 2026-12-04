"""Evaluate a frozen six-class detector on a test split.

Run from the project root in the YOLO environment. This does not train or edit
the dataset. It reports six-class AP and the downstream product/phone ROI gate
at the perception demo's operating confidence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = "roi_6class_20261117_121641"
CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_ground_truth(image: Path) -> list[tuple[int, np.ndarray]]:
    label = image.parents[2] / "labels" / "test" / (image.stem + ".txt")
    width, height = cv2.imread(str(image)).shape[1::-1]
    targets = []
    for line in label.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        cls = int(fields[0])
        x, y, w, h = map(float, fields[1:5])
        targets.append((cls, np.array([(x-w/2)*width, (y-h/2)*height,
                                       (x+w/2)*width, (y+h/2)*height], dtype=float)))
    return targets


def iou(a: np.ndarray, b: np.ndarray) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    intersection = max(0, right-left)*max(0, bottom-top)
    area_a = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0])*max(0, b[3]-b[1])
    return intersection/(area_a+area_b-intersection) if area_a+area_b > intersection else 0.0


def group(cls: int) -> str:
    return "Phone" if cls == 5 else "Product"


def coarse_counts(targets, predictions, threshold: float = .5) -> dict[str, Counter]:
    """Class-insensitive within Product; greedy one-to-one matching by IoU."""
    counts = {"Product": Counter(), "Phone": Counter()}
    for kind in counts:
        truth = [(cls, box) for cls, box in targets if group(cls) == kind]
        predicted = [(cls, box) for cls, box in predictions if group(cls) == kind]
        edges = sorted(((iou(pbox, tbox), pi, ti) for pi, (_, pbox) in enumerate(predicted)
                        for ti, (_, tbox) in enumerate(truth)), reverse=True)
        used_pred, used_truth = set(), set()
        for overlap, pi, ti in edges:
            if overlap < threshold:
                break
            if pi in used_pred or ti in used_truth:
                continue
            used_pred.add(pi)
            used_truth.add(ti)
            counts[kind]["tp"] += 1
            if predicted[pi][0] == truth[ti][0]:
                counts[kind]["same_shape_tp"] += 1
            if kind == "Product":
                counts[kind][f"shape_{truth[ti][0]}_{predicted[pi][0]}"] += 1
        counts[kind]["fp"] += len(predicted)-len(used_pred)
        counts[kind]["fn"] += len(truth)-len(used_truth)
        counts[kind]["gt"] += len(truth)
        counts[kind]["pred"] += len(predicted)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=.15,
                        help="Operating point for merged Product/Phone ROI precision and recall")
    parser.add_argument("--coarse-only", action="store_true",
                        help="Second process: reuse saved six-class AP, compute operating-point ROI metrics")
    args = parser.parse_args()
    model_path, data_path, output = args.model.resolve(), args.data.resolve(), args.output.resolve()
    if not model_path.is_file() or not data_path.is_file():
        parser.error("Model or dataset YAML is missing")
    if not args.coarse_only and output.exists() and any(output.iterdir()):
        parser.error(f"Output must be empty: {output}")
    images = sorted((data_path.parent / "images/test").glob("*.jpg"))
    if not images:
        parser.error(f"No test images found beside {data_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    if {int(k): v for k, v in model.names.items()} != dict(enumerate(CLASSES)):
        raise ValueError(f"Expected six-class detector, got {model.names}")
    print(f"[test] model={model_path} images={len(images)} output={output}", flush=True)
    if args.coarse_only:
        class_file = output / "per_class_metrics.csv"
        if not class_file.is_file():
            parser.error(f"Missing first-stage AP metrics: {class_file}")
        with class_file.open(encoding="utf-8-sig", newline="") as stream:
            class_rows = [{key: (float(value) if key in
                           ("precision", "recall", "map50", "map50_95") else
                           int(value) if key == "class_id" else value)
                           for key, value in row.items()} for row in csv.DictReader(stream)]
    else:
        metrics = model.val(data=str(data_path), split="test", imgsz=args.imgsz,
                            batch=args.batch, workers=0, device=args.device,
                            project=str(output.parent), name=output.name,
                            exist_ok=False, plots=True, verbose=False)
        if Path(metrics.save_dir).resolve() != output:
            raise RuntimeError(f"Ultralytics changed evaluation output: {metrics.save_dir}")
        class_ids = [int(value) for value in metrics.box.ap_class_index]
        class_rows = []
        for pos, cls in enumerate(class_ids):
            class_rows.append({"class_id": cls, "class_name": CLASSES[cls],
                               "precision": float(metrics.box.p[pos]),
                               "recall": float(metrics.box.r[pos]),
                               "map50": float(metrics.box.ap50[pos]),
                               "map50_95": float(metrics.box.ap[pos])})
        with (output / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(class_rows[0]))
            writer.writeheader()
            writer.writerows(class_rows)
        print("Six-class AP saved. Re-run with --coarse-only for operating-point ROI metrics.",
              flush=True)
        return
    totals = {"Product": Counter(), "Phone": Counter()}
    # A list of 300 paths is treated as one 300-image batch by some Ultralytics
    # versions; pass the directory so batch=1 really bounds GPU memory.
    for result in model.predict(source=str(data_path.parent / "images/test"), stream=True,
                                imgsz=args.imgsz, conf=args.conf, iou=.7,
                                batch=1, device=args.device, verbose=False):
        image = Path(result.path)
        targets = load_ground_truth(image)
        predicted = [(int(cls), np.asarray(box, dtype=float)) for cls, box in
                     zip(result.boxes.cls.cpu().numpy(), result.boxes.xyxy.cpu().numpy())]
        for kind, count in coarse_counts(targets, predicted).items():
            totals[kind].update(count)
    coarse = {}
    for kind, count in totals.items():
        tp, fp, fn = count["tp"], count["fp"], count["fn"]
        coarse[kind] = {**{key: count[key] for key in
                           ("tp", "fp", "fn", "gt", "pred", "same_shape_tp")},
                        "precision": tp/(tp+fp) if tp+fp else None,
                        "recall": tp/(tp+fn) if tp+fn else None,
                        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                        "shape_accuracy_among_matched": count["same_shape_tp"]/tp if tp else None}
    with (output / "shape_confusion_matched.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("true_shape", *CLASSES[:5]))
        for true_id, true_name in enumerate(CLASSES[:5]):
            writer.writerow((true_name, *(totals["Product"][f"shape_{true_id}_{pred_id}"]
                                         for pred_id in range(5))))
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
               "model": str(model_path), "model_sha256": digest(model_path),
               "dataset": str(data_path), "test_images": len(images),
               "imgsz": args.imgsz, "device": args.device,
               "map50": float(np.mean([row["map50"] for row in class_rows])),
               "map50_95": float(np.mean([row["map50_95"] for row in class_rows])),
               "mean_precision": float(np.mean([row["precision"] for row in class_rows])),
               "mean_recall": float(np.mean([row["recall"] for row in class_rows])),
               "class_metrics": class_rows, "operating_conf": args.conf,
               "coarse_iou_threshold": .5, "coarse_metrics": coarse,
               "note": "Six-class AP uses Ultralytics test validation. Coarse Product/Phone metrics use predict at the operating confidence, greedy one-to-one IoU>=0.5 matching; five product shapes are merged."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    print(json.dumps({"map50": summary["map50"], "map50_95": summary["map50_95"],
                      "coarse_metrics": coarse}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
