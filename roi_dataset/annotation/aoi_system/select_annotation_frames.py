"""Select visually diverse annotation candidates without deleting extracted frames.

The input frame set remains unchanged.  The output CSV is only a review queue:
unselected frames stay available for later audit and are simply not reviewed in
the first pass.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import DEFAULT_FRAMES, read_csv, read_image, write_csv


def signature(path: Path) -> np.ndarray:
    # Use the project's Unicode-safe reader; cv2.imread cannot reliably open
    # Windows paths containing non-ASCII directory names.
    image = cv2.cvtColor(read_image(path), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(image, (48, 27), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Remove global brightness before comparing frames from a changing display.
    small = (small - small.mean()) / max(float(small.std()), 1.0)
    return small


def choose(rows: list[dict], frames_dir: Path, diff_threshold: float,
           min_gap_s: float, max_gap_s: float) -> list[dict]:
    by_video: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_video[row["video_id"]].append(row)
    selected: list[dict] = []
    for video_id, video_rows in sorted(by_video.items()):
        video_rows.sort(key=lambda row: int(row["frame_index"]))
        last_sig = None
        last_time = None
        last_selected = -1
        for index, row in enumerate(video_rows):
            current_time = float(row["time_ms"]) / 1000.0
            current_sig = signature(frames_dir / "frames" / row["image"])
            distance = (float(np.mean(np.abs(current_sig - last_sig)))
                        if last_sig is not None else float("inf"))
            gap = current_time - last_time if last_time is not None else float("inf")
            keep = index == 0 or distance >= diff_threshold or gap >= max_gap_s
            # Do not create a dense queue immediately after a selected frame.
            if keep and index != 0 and gap < min_gap_s and distance < diff_threshold * 1.5:
                keep = False
            if keep:
                reason = "first" if index == 0 else "scene_change" if distance >= diff_threshold else "time_fallback"
                selected.append({**row, "candidate": "1", "candidate_reason": reason,
                                 "visual_distance_from_last": "inf" if not np.isfinite(distance) else f"{distance:.6f}"})
                last_sig = current_sig
                last_time = current_time
                last_selected = index
            elif last_sig is None:
                last_sig = current_sig
        # Guarantee coverage of the final timestamp, even if the clip is static.
        if video_rows and last_selected != len(video_rows) - 1:
            row = video_rows[-1]
            if not any(item["image"] == row["image"] for item in selected):
                selected.append({**row, "candidate": "1", "candidate_reason": "last",
                                 "visual_distance_from_last": ""})
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--output", type=Path, help="Defaults to frames-dir/annotation_candidates.csv")
    parser.add_argument("--cabinet", action="append", default=[], help="Limit selection to one or more cabinets")
    parser.add_argument("--diff-threshold", type=float, default=0.10,
                        help="Normalized visual difference for a scene-change candidate")
    parser.add_argument("--min-gap-seconds", type=float, default=0.20)
    parser.add_argument("--max-gap-seconds", type=float, default=1.50,
                        help="Always keep a frame after this much time without a candidate")
    args = parser.parse_args()
    if args.diff_threshold <= 0 or args.min_gap_seconds < 0 or args.max_gap_seconds <= 0:
        parser.error("threshold must be positive; gaps must be nonnegative and max-gap positive")
    if args.min_gap_seconds > args.max_gap_seconds:
        parser.error("--min-gap-seconds cannot exceed --max-gap-seconds")
    frames_dir = args.frames_dir.resolve()
    rows = read_csv(frames_dir / "frames.csv")
    if args.cabinet:
        rows = [row for row in rows if row.get("cabinet_id") in set(args.cabinet)]
    if not rows:
        parser.error("No matching frames")
    selected = choose(rows, frames_dir, args.diff_threshold, args.min_gap_seconds, args.max_gap_seconds)
    output = (args.output or frames_dir / "annotation_candidates.csv").resolve()
    fields = list(rows[0]) + ["candidate", "candidate_reason", "visual_distance_from_last"]
    write_csv(output, fields, selected)
    print(f"Selected {len(selected)} / {len(rows)} frames")
    print(f"Candidate manifest: {output}")


if __name__ == "__main__":
    main()
