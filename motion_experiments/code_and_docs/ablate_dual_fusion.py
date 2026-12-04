"""Compare one RGB detector, a second RGB detector, and the motion detector.

All arms use the same saved per-frame predictions and the same ROI merge rule.
The self-pair arm measures postprocessing alone; an independently trained RGB
arm is required to measure model diversity without a motion input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from try_late_fusion import BASE, case_metrics, merge, read_boxes, score


def predictions(split: str, prefix: str, stems: list[str]):
    directory = BASE / "evaluation" / f"{prefix}_{split}" / "labels"
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return {stem: read_boxes(directory / f"{stem}.txt", prediction=True, threshold=0.001)
            for stem in stems}


def measure(rows, ground_truth, empty_frames):
    ap, at60, tp, fp = score(rows, ground_truth)
    return {
        "product_ap50": ap,
        "fp_at_product_recall_0_60": at60[0] if at60 else None,
        "score_at_product_recall_0_60": at60[1] if at60 else None,
        "product_tp_at_conf_0_25": tp,
        "product_fp_at_conf_0_25": fp,
        **case_metrics(rows, ground_truth, empty_frames),
    }


def run_split(split: str, rgb_prefix: str, rgb2_prefix: str,
              motion_prefix: str, alpha: float):
    labels = BASE / "rgba" / "labels" / split
    files = sorted(labels.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No labels in {labels}")
    ground_truth = {f.stem: [box[1] for box in read_boxes(f) if box[0] != 5]
                    for f in files}
    empty_frames = {f.stem for f in files if not read_boxes(f)}
    stems = list(ground_truth)
    rgb = predictions(split, rgb_prefix, stems)
    rgb2 = predictions(split, rgb2_prefix, stems)
    motion = predictions(split, motion_prefix, stems)

    def merged(second, weight: float, paired_only: bool = False):
        rows = {stem: merge(rgb[stem], second[stem], weight) for stem in stems}
        # merge(alpha=0) keeps unmatched boxes at score zero. Remove them so
        # paired_only is a genuine ablation even for threshold-free AP.
        if paired_only:
            rows = {stem: [box for box in boxes if box[2] > 0]
                    for stem, boxes in rows.items()}
        return rows

    arms = {
        "rgb_raw": rgb,
        "rgb_group_nms": {stem: merge(rgb[stem], [], 0) for stem in stems},
        "rgb_self_merge": merged(rgb, alpha),
        "rgb2_raw": rgb2,
        "rgb2_group_nms": {stem: merge(rgb2[stem], [], 0) for stem in stems},
        "rgb_plus_rgb2_pairs": merged(rgb2, 0, paired_only=True),
        "rgb_plus_rgb2_full": merged(rgb2, alpha),
        "motion_raw": motion,
        "motion_group_nms": {stem: merge(motion[stem], [], 0) for stem in stems},
        "rgb_plus_motion_pairs": merged(motion, 0, paired_only=True),
        "rgb_plus_motion_full": merged(motion, alpha),
    }
    return {
        "frames": len(stems),
        "product_instances": sum(map(len, ground_truth.values())),
        "empty_frames": len(empty_frames),
        "arms": {name: measure(rows, ground_truth, empty_frames)
                 for name, rows in arms.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-prefix", default="rgb_best")
    parser.add_argument("--rgb2-prefix", default="exp2_rgb_12e_seed20261201_last")
    parser.add_argument("--motion-prefix", default="fusion_best")
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--output", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be in [0, 1]")
    result = {
        "rgb_prefix": args.rgb_prefix,
        "rgb2_prefix": args.rgb2_prefix,
        "motion_prefix": args.motion_prefix,
        "alpha": args.alpha,
        "splits": {split: run_split(split, args.rgb_prefix, args.rgb2_prefix,
                                    args.motion_prefix, args.alpha)
                   for split in ("val", "test", "test_external")},
    }
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
