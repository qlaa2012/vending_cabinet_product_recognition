"""Build a YOLO dataset while keeping all frames from one video in one split."""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--allow-partial", action="store_true", help="Use only images with explicit label files; never treat missing labels as empty")
    parser.add_argument("--plan-only", action="store_true", help="Write video_splits.csv without requiring annotations")
    args = parser.parse_args()
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError("val/test ratios must be non-negative and sum to less than 1")
    images = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise FileNotFoundError(f"No images under {args.frames}")
    groups: dict[str, list[Path]] = defaultdict(list)
    for image in images:
        video_id = image.name.split("__f", 1)[0]
        groups[video_id].append(image)
    video_ids = sorted(groups)
    rng = random.Random(args.seed)
    rng.shuffle(video_ids)
    n_test = round(len(video_ids) * args.test_ratio)
    n_val = round(len(video_ids) * args.val_ratio)
    split_by_video = {
        **{v: "test" for v in video_ids[:n_test]},
        **{v: "val" for v in video_ids[n_test:n_test + n_val]},
        **{v: "train" for v in video_ids[n_test + n_val:]},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "video_splits.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "split", "extracted_frames"])
        writer.writeheader()
        writer.writerows({"video_id": v, "split": split_by_video[v], "extracted_frames": len(groups[v])} for v in sorted(video_ids))
    if args.plan_only:
        print(f"Planned {len(video_ids)} video groups: {args.output / 'video_splits.csv'}")
        return
    if any((args.output / "images" / split).exists() and any((args.output / "images" / split).iterdir()) for split in ("train", "val", "test")):
        raise FileExistsError(f"Dataset image directories are not empty: {args.output}. Use a fresh output directory.")
    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
    rows = []
    skipped_unlabeled = 0
    metadata = {}
    if args.metadata and args.metadata.exists():
        with args.metadata.open(encoding="utf-8-sig", newline="") as f:
            metadata = {r["image"]: r for r in csv.DictReader(f)}
    for image in images:
        split = split_by_video[image.name.split("__f", 1)[0]]
        label = args.labels / f"{image.stem}.txt"
        if not label.exists():
            if args.allow_partial:
                skipped_unlabeled += 1
                continue
            raise FileNotFoundError(f"Missing label for {image.name}: {label}")
        for line_no, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), start=1):
            values = line.split()
            if len(values) != 5 or values[0] != "0":
                raise ValueError(f"Invalid single-class YOLO label at {label}:{line_no}: {line}")
            try:
                cx, cy, bw, bh = (float(x) for x in values[1:])
            except ValueError as exc:
                raise ValueError(f"Non-numeric bbox at {label}:{line_no}: {line}") from exc
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1 and 0 <= cx - bw / 2 <= cx + bw / 2 <= 1 and 0 <= cy - bh / 2 <= cy + bh / 2 <= 1):
                raise ValueError(f"Out-of-bounds bbox at {label}:{line_no}: {line}")
        shutil.copy2(image, args.output / "images" / split / image.name)
        shutil.copy2(label, args.output / "labels" / split / label.name)
        rows.append({"image": image.name, "video_id": image.name.split("__f", 1)[0], "split": split, **metadata.get(image.name, {})})
    with (args.output / "split_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({k for r in rows for k in r})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    yaml = f"path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: product\n"
    (args.output / "dataset.yaml").write_text(yaml, encoding="utf-8")
    if not rows:
        raise ValueError("No explicitly labeled images were found")
    used_splits = {split for split in ("train", "val", "test") if any(r["split"] == split for r in rows)}
    print(f"labeled_images={len(rows)} skipped_unlabeled={skipped_unlabeled} total_videos={len(video_ids)} used_splits={sorted(used_splits)}")
    print(f"dataset.yaml: {args.output / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
