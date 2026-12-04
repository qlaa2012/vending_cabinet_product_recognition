"""Select a balanced, deterministic subset of videos for box annotation."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-qty", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261102)
    args = parser.parse_args()
    if args.per_qty <= 0:
        raise ValueError("--per-qty must be positive")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("qty", "unknown")].append(row)
    rng = random.Random(args.seed)
    selected = []
    for qty in sorted(groups, key=lambda x: (x == "unknown", int(x) if x.isdigit() else 0)):
        candidates = groups[qty][:]
        rng.shuffle(candidates)
        selected.extend(candidates[: min(args.per_qty, len(candidates))])
    selected.sort(key=lambda r: (int(r.get("qty", 0)) if r.get("qty", "").isdigit() else 999, r.get("video_id", "")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        fields = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selected)
    print(f"selected={len(selected)} from={len(rows)} output={args.output}")
    for qty in sorted(groups):
        print(f"qty={qty}: {sum(r.get('qty') == qty for r in selected)}/{len(groups[qty])}")


if __name__ == "__main__":
    main()
