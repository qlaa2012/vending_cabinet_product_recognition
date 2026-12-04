"""Restore detector frames from raw_frames without touching annotations."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common import DEFAULT_FRAMES, read_csv, write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--cabinet", action="append", default=[])
    args = parser.parse_args()
    frames_dir = args.frames_dir.resolve()
    rows = read_csv(frames_dir / "frames.csv")
    cabinets = set(args.cabinet)
    changed = 0
    for row in rows:
        if cabinets and row.get("cabinet_id") not in cabinets:
            continue
        source = frames_dir / "raw_frames" / row["image"]
        target = frames_dir / "frames" / row["image"]
        if not source.is_file():
            raise FileNotFoundError(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        row["cabinet_masked"] = "0"
        changed += 1
    if rows:
        write_csv(frames_dir / "frames.csv", list(rows[0]), rows)
    print(f"Restored raw detector frames: {changed}")


if __name__ == "__main__":
    main()
