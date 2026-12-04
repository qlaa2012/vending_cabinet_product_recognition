"""Validation-only pilot: merge RGB and joint-motion predictions at ROI level.

This uses the existing, separately trained detectors. It does not retrain YOLO.
Fusion-only boxes are down-weighted; the RGB detector always remains available.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from analyze_paired_exp2 import BASE, match, overlap, read_boxes


def merge(rgb, motion, alpha):
    pairs = sorted(((overlap(a[1], b[1]), i, j)
                    for i, a in enumerate(rgb) for j, b in enumerate(motion)
                    if (a[0] == 5) == (b[0] == 5)), reverse=True)
    used_a, used_b, merged = set(), set(), []
    for iou, i, j in pairs:
        if iou < 0.5:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        a, b = rgb[i], motion[j]
        wa, wb = a[2], b[2]
        box = tuple((wa*x + wb*y) / (wa+wb) for x, y in zip(a[1], b[1]))
        merged.append((a[0] if wa >= wb else b[0], box, max(wa, wb)))
    merged.extend(a for i, a in enumerate(rgb) if i not in used_a)
    merged.extend((b[0], b[1], b[2]*alpha) for j, b in enumerate(motion) if j not in used_b)
    # Suppress product duplicates across shape classes as the downstream SKU
    # pipeline sees them as one product ROI category.
    kept = []
    for item in sorted(merged, key=lambda x: -x[2]):
        if not any((item[0] == 5) == (prior[0] == 5) and overlap(item[1], prior[1]) >= 0.6
                   for prior in kept):
            kept.append(item)
    return kept


def score(predictions, ground_truth, conf=0.25):
    used = defaultdict(set)
    tp = fp = fixed_tp = fixed_fp = 0
    points = []
    total_gt = sum(len(v) for v in ground_truth.values())
    all_preds = sorted(((p[2], stem, p[1]) for stem, ps in predictions.items()
                        for p in ps if p[0] != 5), reverse=True)
    for confidence, stem, box in all_preds:
        choices = [(overlap(box, gt), i) for i, gt in enumerate(ground_truth[stem])
                   if i not in used[stem]]
        iou, index = max(choices, default=(0.0, -1))
        if iou >= 0.5:
            used[stem].add(index)
            tp += 1
            if confidence >= conf:
                fixed_tp += 1
        else:
            fp += 1
            if confidence >= conf:
                fixed_fp += 1
        points.append((tp / total_gt, tp / (tp+fp), fp, confidence))
    ap = sum(max((p for r, p, _, _ in points if r >= t/100), default=0.0)
             for t in range(101)) / 101
    at60 = next(((fp_count, threshold) for r, p, fp_count, threshold in points if r >= 0.6), None)
    # The fixed-threshold counts above use the global-ranked match, unlike
    # per-frame greedy matching in analyze_paired_exp2; compare only within this script.
    return round(ap, 4), at60, fixed_tp, fixed_fp


def case_metrics(predictions, ground_truth, empty_frames, conf=0.25):
    multi = Counter()
    empty_fp_frames = 0
    for stem, gt in ground_truth.items():
        preds = [p for p in predictions[stem] if p[0] != 5 and p[2] >= conf]
        if stem in empty_frames and preds:
            empty_fp_frames += 1
        if len(gt) >= 2:
            multi.update(match([(0, box, 1.0) for box in gt], preds, lambda a, b: True))
    return {"multi_tp": multi["tp"], "multi_fn": multi["fn"],
            "multi_fp": multi["fp"], "empty_frame_product_fp": empty_fp_frames}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test", "test_external"), default="val")
    parser.add_argument("--alpha", type=float, nargs="+", default=[0.0, 0.35, 0.65, 1.0])
    args = parser.parse_args()
    if any(not 0 <= x <= 1 for x in args.alpha):
        parser.error("alpha must be in [0, 1]")

    label_dir = BASE / "rgba/labels" / args.split
    ground_truth, rgb, motion, empty_frames = {}, {}, {}, set()
    for gt_file in label_dir.glob("*.txt"):
        stem = gt_file.stem
        all_gt = read_boxes(gt_file)
        ground_truth[stem] = [p[1] for p in all_gt if p[0] != 5]
        if not all_gt:
            empty_frames.add(stem)
        rgb[stem] = read_boxes(BASE / "evaluation" / f"rgb_best_{args.split}/labels" / gt_file.name,
                               prediction=True, threshold=0.001)
        motion[stem] = read_boxes(BASE / "evaluation" / f"fusion_best_{args.split}/labels" / gt_file.name,
                                  prediction=True, threshold=0.001)
    print("split", args.split, "frames", len(ground_truth), "product_gt", sum(map(len, ground_truth.values())))
    for name, rows in (("rgb", rgb), ("joint_motion", motion)):
        ap, at60, tp, fp = score(rows, ground_truth)
        print(name, "AP50", ap, "FP@R0.60", at60, "TP/FP@0.25", tp, fp,
              "cases", case_metrics(rows, ground_truth, empty_frames))
    for alpha in args.alpha:
        combined = {stem: merge(rgb[stem], motion[stem], alpha) for stem in ground_truth}
        ap, at60, tp, fp = score(combined, ground_truth)
        print("merge_alpha", alpha, "AP50", ap, "FP@R0.60", at60, "TP/FP@0.25", tp, fp,
              "cases", case_metrics(combined, ground_truth, empty_frames))


if __name__ == "__main__":
    main()
