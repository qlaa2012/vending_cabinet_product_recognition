"""Relate RGB/RGBM product ROI errors to adjacent-frame motion strength.

Uses the paired held-out images and saved predictions at confidence 0.25.
Scores are computed inside the original-image bbox, before model resizing.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from analyze_paired_exp2 import BASE, CLASSES, overlap, read_boxes

OUTPUT = BASE / "motion_failure_analysis"
CONFIDENCE = 0.25
MATCH_IOU = 0.5
NOISE_FLOOR = 12
ACTIVE_THRESHOLD = 20


def match_product_boxes(gt, preds):
    """Greedy score-ordered class-agnostic matching, returning GT hits and FPs."""
    used_gt = set()
    hits = set()
    false_positives = []
    for pred_index, pred in sorted(enumerate(preds), key=lambda p: -p[1][2]):
        options = [(overlap(pred[1], box[1]), gt_index)
                   for gt_index, box in enumerate(gt) if gt_index not in used_gt]
        best_iou, best_index = max(options, default=(0.0, -1))
        if best_iou >= MATCH_IOU:
            used_gt.add(best_index)
            hits.add(best_index)
        else:
            false_positives.append(pred_index)
    return hits, false_positives


def motion_stats(motion, box):
    height, width = motion.shape
    x1, y1, x2, y2 = box
    left = max(0, min(width - 1, int(np.floor(x1 * width))))
    right = max(left + 1, min(width, int(np.ceil(x2 * width))))
    top = max(0, min(height - 1, int(np.floor(y1 * height))))
    bottom = max(top + 1, min(height, int(np.ceil(y2 * height))))
    crop = motion[top:bottom, left:right]
    # The floor removes minor camera/compression flicker. Keeping the spatial
    # mean reflects both motion intensity and the fraction of the box moving.
    energy = float(np.maximum(crop.astype(np.int16) - NOISE_FLOOR, 0).mean() / 243.0)
    return energy, float(np.mean(crop >= ACTIVE_THRESHOLD)), float(np.percentile(crop, 90))


def percentile_summary(rows, field):
    values = np.asarray([r[field] for r in rows], dtype=np.float64)
    if not len(values):
        return {"n": 0}
    return {"n": int(len(values)), "median": round(float(np.median(values)), 5),
            "q25": round(float(np.percentile(values, 25)), 5),
            "q75": round(float(np.percentile(values, 75)), 5),
            "mean": round(float(np.mean(values)), 5)}


def main():
    if not 0 < CONFIDENCE < 1:
        raise ValueError(CONFIDENCE)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gt_rows, fp_rows, frame_rows = [], [], []
    for split in ("test", "test_external"):
        gt_dir = BASE / "rgba" / "labels" / split
        for gt_file in sorted(gt_dir.glob("*.txt")):
            stem = gt_file.stem
            img = cv2.imread(str(BASE / "rgba" / "images" / split / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            if img is None or img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f"Invalid four-channel image: {split}/{stem}")
            motion = img[:, :, 3]
            global_energy, global_active, _ = motion_stats(motion, (0, 0, 1, 1))
            gt_all = read_boxes(gt_file)
            gt = [b for b in gt_all if b[0] != 5]
            phone = [b for b in gt_all if b[0] == 5]
            predictions = {}
            hits = {}
            false_positives = {}
            for kind in ("rgb", "rgba"):
                path = BASE / "evaluation" / f"{kind}_best_{split}" / "labels" / f"{stem}.txt"
                predictions[kind] = [b for b in read_boxes(path, prediction=True) if b[0] != 5]
                hits[kind], false_positives[kind] = match_product_boxes(gt, predictions[kind])
            frame_rows.append({"split": split, "stem": stem, "cabinet": stem.split("__", 1)[0],
                               "gt_products": len(gt), "gt_phones": len(phone),
                               "global_energy": global_energy, "global_active_fraction": global_active,
                               "rgb_product_fp": len(false_positives["rgb"]),
                               "rgba_product_fp": len(false_positives["rgba"])})
            for i, (cls, box, _) in enumerate(gt):
                energy, active, p90 = motion_stats(motion, box)
                rgb_hit, rgba_hit = i in hits["rgb"], i in hits["rgba"]
                group = ("both_hit" if rgb_hit and rgba_hit else
                         "rgb_only_hit" if rgb_hit else
                         "rgba_only_hit" if rgba_hit else "both_miss")
                gt_rows.append({"split": split, "stem": stem, "cabinet": stem.split("__", 1)[0],
                                "class": CLASSES[cls], "gt_index": i, "group": group,
                                "rgb_hit": int(rgb_hit), "rgba_hit": int(rgba_hit),
                                "motion_energy": energy, "active_fraction": active, "p90": p90,
                                "global_energy": global_energy, "global_active_fraction": global_active})
            for kind in ("rgb", "rgba"):
                for i in false_positives[kind]:
                    cls, box, score = predictions[kind][i]
                    energy, active, p90 = motion_stats(motion, box)
                    phone_overlap = max((overlap(box, b[1]) for b in phone), default=0.0)
                    fp_rows.append({"split": split, "stem": stem, "cabinet": stem.split("__", 1)[0],
                                    "kind": kind, "class": CLASSES[cls], "confidence": score,
                                    "on_phone": int(phone_overlap >= 0.3),
                                    "frame_has_product": int(bool(gt)),
                                    "motion_energy": energy, "active_fraction": active, "p90": p90,
                                    "global_energy": global_energy, "global_active_fraction": global_active})
    for name, rows in (("gt_cases", gt_rows), ("false_positive_cases", fp_rows), ("frame_motion", frame_rows)):
        with (OUTPUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    summary = {"metric": "mean(max(motion_pixel-12, 0))/243 inside original bbox",
               "active_fraction": "fraction of bbox pixels with motion_pixel >= 20",
               "confidence": CONFIDENCE, "matching_iou": MATCH_IOU, "splits": {}}
    for split in ("test", "test_external"):
        gt_s = [r for r in gt_rows if r["split"] == split]
        fp_s = [r for r in fp_rows if r["split"] == split]
        fr_s = [r for r in frame_rows if r["split"] == split]
        quantiles = np.quantile([r["motion_energy"] for r in gt_s], [0.25, 0.5, 0.75])
        bins = []
        for index in range(4):
            subset = [r for r in gt_s if int(np.searchsorted(quantiles, r["motion_energy"], side="right")) == index]
            bins.append({"bin": index + 1, "n": len(subset),
                         "energy_min": round(min((r["motion_energy"] for r in subset), default=0.0), 5),
                         "energy_max": round(max((r["motion_energy"] for r in subset), default=0.0), 5),
                         "rgb_recall": round(sum(r["rgb_hit"] for r in subset) / len(subset), 4) if subset else None,
                         "rgba_recall": round(sum(r["rgba_hit"] for r in subset) / len(subset), 4) if subset else None})
        summary["splits"][split] = {
            "frames": len(fr_s), "gt_products": len(gt_s),
            "global_motion": percentile_summary(fr_s, "global_energy"),
            "gt_groups": {group: {"energy": percentile_summary([r for r in gt_s if r["group"] == group], "motion_energy"),
                                  "active_fraction": percentile_summary([r for r in gt_s if r["group"] == group], "active_fraction")}
                          for group in ("both_hit", "rgb_only_hit", "rgba_only_hit", "both_miss")},
            "gt_motion_quartiles": bins,
            "false_positives": {kind: {"energy": percentile_summary([r for r in fp_s if r["kind"] == kind], "motion_energy"),
                                      "active_fraction": percentile_summary([r for r in fp_s if r["kind"] == kind], "active_fraction"),
                                      "on_phone": sum(r["on_phone"] for r in fp_s if r["kind"] == kind),
                                      "on_no_product_frame": sum(not r["frame_has_product"] for r in fp_s if r["kind"] == kind)}
                                for kind in ("rgb", "rgba")},
            "high_global_motion_frames": sum(r["global_active_fraction"] >= 0.3 for r in fr_s),
        }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
