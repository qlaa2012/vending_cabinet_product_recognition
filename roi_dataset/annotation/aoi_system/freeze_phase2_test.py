"""Freeze an approximately sized, five-cabinet phase-2 test split.

The resulting JSON is accepted by export_yolo_phase2.py --reuse-test-summary.
No training is started and no existing export is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from common import DEFAULT_FRAMES, PHASE2_CLASSES, read_csv, write_csv
from export_yolo import overlaps
from export_yolo_phase2 import boxes
from split_phase2 import split_rows


def eligible_rows(frames_dir: Path, cabinets: set[str],
                  omit_other_products: bool = False) -> tuple[list[dict], dict[str, Counter], Counter]:
    rows, labels, skipped = [], {}, Counter()
    for row in read_csv(frames_dir / "frames.csv"):
        if row["cabinet_id"] not in cabinets:
            continue
        image = frames_dir / "frames" / row["image"]
        annotation = frames_dir / "annotations" / (Path(row["image"]).stem + ".json")
        if not annotation.is_file():
            continue
        data = json.loads(annotation.read_text(encoding="utf-8-sig"))
        if data.get("reviewed") is not True or data.get("phase2_reviewed") is not True:
            continue
        if data.get("imagePath") != row["image"] or not image.is_file():
            raise ValueError(f"Missing image or mismatched annotation: {row['image']}")
        width, height = int(data["imageWidth"]), int(data["imageHeight"])
        grouped, uncertain = boxes(data, width, height)
        if uncertain:
            skipped["uncertain_frames"] += 1
            continue
        classes = PHASE2_CLASSES[:-1] if omit_other_products else PHASE2_CLASSES
        foreground = [box for name in classes for box in grouped[name]]
        if any(overlaps(box, area) for box in foreground for area in grouped["reflection"]):
            skipped["reflection_conflicts"] += 1
            continue
        rows.append(row)
        labels[row["image"]] = Counter({name: len(grouped[name]) for name in PHASE2_CLASSES})
    return rows, labels, skipped


def choose_groups(rows: list[dict], labels: dict[str, Counter], target: int,
                  seed: int) -> tuple[set[str], dict[str, str], dict[str, int]]:
    _, unit_by_video = split_rows(rows, 0, 0, seed, "transaction")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[unit_by_video[row["video_id"]]].append(row)
    cabinets: dict[str, list[str]] = defaultdict(list)
    for group, items in groups.items():
        cabinet = items[0]["cabinet_id"]
        if any(row["cabinet_id"] != cabinet for row in items):
            raise ValueError(f"Group crosses cabinets: {group}")
        cabinets[cabinet].append(group)
    totals = {cabinet: sum(len(groups[g]) for g in gs) for cabinet, gs in cabinets.items()}
    all_count = sum(totals.values())
    if target >= all_count:
        raise ValueError("Test target must leave training images")
    aims = {cabinet: target * n / all_count for cabinet, n in totals.items()}

    # Dynamic programming keeps one reproducible subset per reachable count.
    # Its tie break favors label mix close to the cabinet's full label mix.
    options: dict[str, dict[int, tuple[str, ...]]] = {}
    for cabinet, gs in sorted(cabinets.items()):
        gs.sort(key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
        full_labels = sum((labels[row["image"]] for g in gs for row in groups[g]), Counter())
        group_labels = {g: sum((labels[row["image"]] for row in groups[g]), Counter()) for g in gs}
        counts: dict[int, tuple[tuple[str, ...], Counter]] = {0: ((), Counter())}
        limit = min(target, int(aims[cabinet] + 50))

        def mix_cost(n: int, cls: Counter) -> float:
            return sum(abs(cls[name] - full_labels[name] * n / totals[cabinet])
                       for name in PHASE2_CLASSES)

        for group in gs:
            size = len(groups[group])
            for n, (subset, cls) in sorted(list(counts.items()), reverse=True):
                new_n = n + size
                if new_n > limit or new_n == totals[cabinet]:
                    continue
                new_cls = cls + group_labels[group]
                old = counts.get(new_n)
                if old is None or mix_cost(new_n, new_cls) < mix_cost(new_n, old[1]):
                    counts[new_n] = (subset + (group,), new_cls)
        options[cabinet] = {n: subset for n, (subset, _) in counts.items()
                            if n > 0 and abs(n - aims[cabinet]) <= 35}
        if not options[cabinet]:
            raise ValueError(f"No suitable test group subset for {cabinet}")

    # Combine per-cabinet subsets; total count is the primary objective.
    # A small secondary penalty keeps each cabinet near its proportional share.
    combinations: dict[int, tuple[float, dict[str, tuple[str, ...]]]] = {0: (0.0, {})}
    for cabinet in sorted(options):
        next_combinations = {}
        for total, (cost, chosen) in combinations.items():
            for n, subset in options[cabinet].items():
                new_total = total + n
                new_cost = cost + ((n - aims[cabinet]) / max(1, aims[cabinet])) ** 2
                old = next_combinations.get(new_total)
                if old is None or new_cost < old[0]:
                    next_combinations[new_total] = (new_cost, {**chosen, cabinet: subset})
        combinations = next_combinations
    actual = min(combinations, key=lambda n: (abs(n - target), combinations[n][0], n))
    selected = {g for subset in combinations[actual][1].values() for g in subset}
    test_videos = {row["video_id"] for row in rows if unit_by_video[row["video_id"]] in selected}
    return test_videos, unit_by_video, totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Frozen split already exists: {args.output}")
    source_rows = read_csv(args.frames_dir / "frames.csv")
    cabinets = {row["cabinet_id"] for row in source_rows if row["cabinet_id"].startswith("QYK628EKY")}
    if len(cabinets) != 5:
        raise ValueError(f"Expected five order cabinets, got {sorted(cabinets)}")
    rows, labels, skipped = eligible_rows(args.frames_dir, cabinets)
    test_videos, units, totals = choose_groups(rows, labels, args.target, args.seed)
    test_rows = [row for row in rows if row["video_id"] in test_videos]
    train_rows = [row for row in rows if row["video_id"] not in test_videos]
    test_labels = sum((labels[row["image"]] for row in test_rows), Counter())
    train_labels = sum((labels[row["image"]] for row in train_rows), Counter())
    payload = {
        "schema": "phase2_seven_class", "split_group": "transaction",
        "target_test_images": args.target, "seed": args.seed,
        "test_video_ids": sorted(test_videos), "test_images": len(test_rows),
        "train_images": len(train_rows), "eligible_images": len(rows),
        "cabinet_eligible_images": dict(sorted(totals.items())),
        "cabinet_test_images": dict(sorted(Counter(r["cabinet_id"] for r in test_rows).items())),
        "test_instances": dict(test_labels), "train_instances": dict(train_labels),
        "skipped": dict(skipped),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(args.output.with_suffix(".csv"),
              ["image", "video_id", "cabinet_id", "split", "split_group", "external_order_id", "source_mp4"],
              [{**{key: row.get(key, "") for key in ("image", "video_id", "cabinet_id", "external_order_id", "source_mp4")},
                "split": "test" if row["video_id"] in test_videos else "train",
                "split_group": units[row["video_id"]]} for row in rows])
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
