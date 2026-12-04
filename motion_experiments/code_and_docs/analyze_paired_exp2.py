"""Summarize fixed-threshold detections saved by evaluate_paired_exp2.py."""
from __future__ import annotations

import json
import argparse
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent / "paired_exp2_20261130"
CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")
CONF = 0.25
IOU = 0.5


def read_boxes(path: Path, prediction: bool = False, threshold=None):
    if not path.is_file():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        v = [float(x) for x in line.split()]
        if len(v) < 5 or (prediction and (len(v) < 6 or v[5] < (CONF if threshold is None else threshold))):
            continue
        cls = int(v[0])
        x, y, w, h = v[1:5]
        result.append((cls, (x-w/2, y-h/2, x+w/2, y+h/2), v[5] if prediction else 1.0))
    return result


def overlap(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2-x1) * max(0.0, y2-y1)
    aa = max(0.0, a[2]-a[0]) * max(0.0, a[3]-a[1])
    bb = max(0.0, b[2]-b[0]) * max(0.0, b[3]-b[1])
    return inter / (aa + bb - inter) if aa + bb > inter else 0.0


def match(gts, preds, compatible):
    used = set()
    counts = Counter()
    for pred in sorted(preds, key=lambda x: -x[2]):
        options = [(overlap(pred[1], gt[1]), index) for index, gt in enumerate(gts)
                   if index not in used and compatible(pred[0], gt[0])]
        best = max(options, default=(0.0, -1))
        if best[0] >= IOU:
            used.add(best[1])
            counts["tp"] += 1
        else:
            counts["fp"] += 1
    counts["fn"] = len(gts) - len(used)
    return counts


def evaluate(kind, split, prediction_suffix="", prediction_prefix=None, weight="best"):
    data_kind = "rgba" if kind == "fusion" else kind
    labels = BASE / data_kind / "labels" / split
    predictions = BASE / "evaluation" / f"{prediction_prefix or kind}_{weight}_{split}{prediction_suffix}" / "labels"
    if not predictions.is_dir():
        raise FileNotFoundError(predictions)
    totals = {name: Counter() for name in (*CLASSES, "Products_merged", "Phone_only")}
    empty_frames = []
    empty_fp = Counter()
    frames_with_empty_fp = 0
    for gt_file in sorted(labels.glob("*.txt")):
        gt = read_boxes(gt_file)
        pred = read_boxes(predictions / gt_file.name, prediction=True)
        for class_id, name in enumerate(CLASSES):
            totals[name].update(match([x for x in gt if x[0] == class_id],
                                      [x for x in pred if x[0] == class_id], lambda a, b: True))
        totals["Products_merged"].update(match([x for x in gt if x[0] != 5],
                                                [x for x in pred if x[0] != 5], lambda a, b: True))
        totals["Phone_only"].update(match([x for x in gt if x[0] == 5],
                                            [x for x in pred if x[0] == 5], lambda a, b: True))
        if not gt:
            empty_frames.append(gt_file.stem)
            if pred:
                frames_with_empty_fp += 1
                empty_fp.update(CLASSES[x[0]] for x in pred)
    def numbers(c):
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        return {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
                "precision": round(p, 4), "recall": round(r, 4)}
    return {"kind": kind, "split": split, "prediction_suffix": prediction_suffix,
            "prediction_prefix": prediction_prefix or kind, "weight": weight,
            "confidence": CONF, "iou": IOU,
            "frames": len(list(labels.glob("*.txt"))), "empty_frames": len(empty_frames),
            "empty_frames_with_fp": frames_with_empty_fp,
            "empty_frame_fp_boxes": sum(empty_fp.values()),
            "empty_frame_fp_classes": dict(empty_fp),
            "counts": {k: numbers(v) for k, v in totals.items()}}


def merged_ap50(kind, split, prediction_suffix="", prediction_prefix=None, weight="best"):
    data_kind = "rgba" if kind == "fusion" else kind
    labels = BASE / data_kind / "labels" / split
    predictions = BASE / "evaluation" / f"{prediction_prefix or kind}_{weight}_{split}{prediction_suffix}" / "labels"
    gt_by_frame = {}
    candidates = []
    for gt_file in labels.glob("*.txt"):
        stem = gt_file.stem
        gt_by_frame[stem] = [x[1] for x in read_boxes(gt_file) if x[0] != 5]
        for cls, box, score in read_boxes(predictions / gt_file.name, prediction=True, threshold=0.001):
            if cls != 5:
                candidates.append((score, stem, box))
    n_gt = sum(map(len, gt_by_frame.values()))
    used = {stem: set() for stem in gt_by_frame}
    tp = fp = 0
    points = []
    for score, stem, box in sorted(candidates, reverse=True):
        choices = [(overlap(box, gt), i) for i, gt in enumerate(gt_by_frame[stem])
                   if i not in used[stem]]
        best = max(choices, default=(0.0, -1))
        if best[0] >= IOU:
            used[stem].add(best[1])
            tp += 1
        else:
            fp += 1
        points.append((tp / n_gt, tp / (tp + fp), fp, score))
    ap = sum(max((p for r, p, _, _ in points if r >= t/100), default=0.0)
             for t in range(101)) / 101
    operating = {}
    for target in (0.5, 0.6, 0.7):
        pt = next((v for v in points if v[0] >= target), None)
        operating[str(target)] = ({"precision": round(pt[1], 4), "fp": pt[2],
                                   "confidence": round(pt[3], 4)} if pt else None)
    return {"product_gt": n_gt, "product_predictions": len(candidates),
            "merged_ap50": round(ap, 4), "at_recall": operating}


def main():
    global CONF
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conf", type=float, default=CONF)
    parser.add_argument("--include-fusion", action="store_true")
    parser.add_argument("--ablation-val", action="store_true",
                        help="Compare RGB, direct four-channel and fusion motion ablations on validation")
    parser.add_argument("--val-only", action="store_true",
                        help="Compare models on validation without motion-input ablations")
    parser.add_argument("--weight", choices=("best", "last"), default="best")
    parser.add_argument("--extra-fusion-run", action="append", default=[],
                        help="Include a named fusion training run in --ablation-val")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    CONF = args.conf
    if args.ablation_val and args.val_only:
        parser.error("Choose only one of --ablation-val and --val-only")
    if args.ablation_val:
        comparisons = [("rgb", "val", "", None), ("rgba", "val", "", None),
                       ("fusion", "val", "", None), ("fusion", "val", "_zero", None),
                       ("fusion", "val", "_shifted", None)]
        comparisons.extend(("fusion", "val", "", run) for run in args.extra_fusion_run)
    elif args.val_only:
        comparisons = [(kind, "val", "", None) for kind in ("rgb", "rgba", "fusion")]
        comparisons.extend(("fusion", "val", "", run) for run in args.extra_fusion_run)
    else:
        kinds = ("rgb", "rgba", "fusion") if args.include_fusion else ("rgb", "rgba")
        comparisons = tuple((kind, split, "", None) for split in ("test", "test_external") for kind in kinds)
    result = [evaluate(kind, split, suffix, prefix, args.weight)
              for kind, split, suffix, prefix in comparisons]
    for row in result:
        row["threshold_free_products"] = merged_ap50(row["kind"], row["split"],
                                                       row["prediction_suffix"], row["prediction_prefix"],
                                                       row["weight"])
    suffix = "_with_fusion" if args.include_fusion else ""
    if args.ablation_val:
        out = BASE / "evaluation" / f"validation_ablation_summary_{args.weight}_{CONF:g}.json"
    elif args.val_only:
        out = BASE / "evaluation" / f"validation_model_comparison_{args.weight}_{CONF:g}.json"
    else:
        out = BASE / "evaluation" / f"fixed_threshold_summary_{args.weight}_{CONF:g}{suffix}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
