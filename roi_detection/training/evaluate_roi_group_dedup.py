"""Evaluate post-YOLO product-group deduplication on fixed internal/external tests.

Run with the WSL wsl_imgseg environment. Predictions are generated once per
split and reused unchanged for the raw and deduplicated comparisons.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")


def read_boxes(path: Path, prediction: bool = False):
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        score = float(parts[5]) if prediction else 1.0
        boxes.append((cls, (cx-w/2, cy-h/2, cx+w/2, cy+h/2), score))
    return boxes


def iou(a, b):
    area = lambda z: max(0, z[2]-z[0]) * max(0, z[3]-z[1])
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = area(a) + area(b) - inter
    return inter / union if union else 0.0


def dedup(boxes, threshold=0.6):
    kept, removed = [], []
    for box in sorted(boxes, key=lambda item: -item[2]):
        if any((box[0] == 5) == (prior[0] == 5) and iou(box[1], prior[1]) >= threshold
               for prior in kept):
            removed.append(box)
        else:
            kept.append(box)
    return kept, removed


def measures(pred, gt, category, conf=0.25):
    select = (lambda cls: cls != 5) if category == "product" else (lambda cls: cls == 5)
    truth = {stem: [box for cls, box, _ in boxes if select(cls)] for stem, boxes in gt.items()}
    candidates = sorted(((score, stem, box) for stem, boxes in pred.items()
                         for cls, box, score in boxes if select(cls)), reverse=True)
    total = sum(map(len, truth.values()))
    used = {stem: set() for stem in truth}
    tp = fp = 0
    curve = []
    fixed = Counter()
    for score, stem, box in candidates:
        options = [(iou(box, target), j) for j, target in enumerate(truth[stem]) if j not in used[stem]]
        best_iou, j = max(options, default=(0.0, -1))
        if best_iou >= 0.5:
            used[stem].add(j)
            tp += 1
            if score >= conf:
                fixed["tp"] += 1
        else:
            fp += 1
            if score >= conf:
                fixed["fp"] += 1
        curve.append((tp/total if total else 0.0, tp/(tp+fp), fp, score))
    fixed["fn"] = total - fixed["tp"]
    ap = sum(max((precision for recall, precision, _, _ in curve if recall >= t/100), default=0.0)
             for t in range(101)) / 101 if total else None
    at60 = next(((fp_count, score) for recall, _, fp_count, score in curve if recall >= 0.6), None)
    return {"gt": total, "predictions": len(candidates), "ap50": round(ap, 5) if ap is not None else None,
            "at_recall_0.60": {"fp": at60[0], "confidence": round(at60[1], 5)} if at60 else None,
            "at_conf_0.25": dict(fixed) | {"precision": round(fixed["tp"]/(fixed["tp"]+fixed["fp"]), 5)
                                             if fixed["tp"]+fixed["fp"] else 0.0,
                                             "recall": round(fixed["tp"]/total, 5) if total else None}}


def run_split(model, data: Path, split_name: str, output: Path, device: str):
    run_name = f"predictions_{split_name}"
    metrics = model.val(data=str(data / "dataset.yaml"), split="test", imgsz=640,
                        batch=4, workers=0, device=device, conf=0.001, iou=0.7,
                        plots=False, save_txt=True, save_conf=True,
                        project=str(output), name=run_name, exist_ok=False)
    labels = data / "labels/test"
    gt = {f.stem: read_boxes(f) for f in sorted(labels.glob("*.txt"))}
    image_stems = {f.stem for f in (data / "images/test").iterdir() if f.is_file()}
    if set(gt) != image_stems:
        raise ValueError(f"{split_name}: images/labels mismatch: {len(image_stems)} vs {len(gt)}")
    predictions = {stem: read_boxes(Path(metrics.save_dir) / "labels" / f"{stem}.txt", True) for stem in gt}
    kept, removed = {}, {}
    for stem, boxes in predictions.items():
        kept[stem], removed[stem] = dedup(boxes)
    harmful = []
    for stem, boxes in removed.items():
        truths = [b for cls, b, _ in gt[stem] if cls != 5]
        retained = [b for cls, b, _ in kept[stem] if cls != 5]
        for cls, box, score in boxes:
            if cls == 5:
                continue
            if any(iou(box, target) >= 0.5 and not any(iou(k, target) >= 0.5 for k in retained)
                   for target in truths):
                harmful.append({"image": stem, "class": CLASSES[cls], "score": round(score, 4)})
    return {"images": len(gt), "multi_product_images": sum(sum(cls != 5 for cls, _, _ in boxes) >= 2 for boxes in gt.values()),
            "raw_yolo_map50_sixclass": round(float(metrics.box.map50), 5),
            "raw": {category: measures(predictions, gt, category) for category in ("product", "phone")},
            "deduplicated": {category: measures(kept, gt, category) for category in ("product", "phone")},
            "removed_boxes": {"product": sum(sum(cls != 5 for cls, _, _ in boxes) for boxes in removed.values()),
                              "phone": sum(sum(cls == 5 for cls, _, _ in boxes) for boxes in removed.values())},
            "removed_potential_true_product_boxes": harmful,
            "prediction_dir": str(Path(metrics.save_dir) / "labels")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--internal", type=Path, required=True)
    p.add_argument("--external", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    model = YOLO(str(args.model.resolve()))
    if {int(k): v for k, v in model.names.items()} != dict(enumerate(CLASSES)):
        raise ValueError(f"Expected six-class model, got {model.names}")
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"model": str(args.model.resolve()), "imgsz": 640, "conf": 0.001,
              "yolo_nms_iou": 0.7, "group_nms_iou": 0.6,
              "splits": {}}
    for name, data in (("internal", args.internal), ("external", args.external)):
        result["splits"][name] = run_split(model, data.resolve(), name, args.output.resolve(), args.device)
        (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{name}] {json.dumps(result['splits'][name], ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
