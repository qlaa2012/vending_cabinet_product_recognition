"""Run video perception and shadow settlement from the handoff project.

Place videos in pipeline/input_videos and pass --video. Every run writes a new
directory with timestamped perception, tracks, decision and review artifacts.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


HERE = Path(__file__).resolve().parent
ENGINE = HERE / "settlement/implementation/perception_stack/run.py"
ROIS = HERE / "assets/rois"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--roi", type=Path, help="View-specific ROI JSON; overrides cabinet/camera lookup")
    parser.add_argument("--cabinet", help="Cabinet ID used to choose its ROI JSON")
    parser.add_argument("--camera", choices=("main", "deputy"), default="main")
    parser.add_argument("--output", type=Path, help="New empty output directory")
    parser.add_argument("--config", type=Path, help="Pipeline-local configuration JSON")
    parser.add_argument("--device", help="cuda, cuda:0 or cpu")
    parser.add_argument("--session-complete", action="store_true",
                        help="Assert video covers the full transaction; EOF alone is insufficient")
    args = parser.parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        parser.error(f"Video missing: {video}")
    if not args.roi and not args.cabinet:
        parser.error("Pass --roi or --cabinet to select the correct cabinet/view polygon")
    roi = (args.roi if args.roi else ROIS / f"{args.cabinet}_{args.camera}.json").expanduser().resolve()
    if not roi.is_file():
        parser.error(f"View-specific ROI missing: {roi}")
    output = (args.output if args.output else
              HERE / "results" / f"{video.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}").expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Use a new empty output directory: {output}")
    command = [sys.executable, "-B", str(ENGINE), "--video", str(video),
               "--roi", str(roi), "--output", str(output)]
    if args.config:
        command.extend(("--config", str(args.config.expanduser().resolve())))
    if args.device:
        command.extend(("--device", args.device))
    if args.session_complete:
        command.append("--session-complete")
    subprocess.run(command, cwd=HERE, check=True)
    for name in ("perception.txt", "tracked_frames.jsonl", "decision.json", "review.md", "summary.json"):
        if not (output / name).is_file():
            raise RuntimeError(f"Pipeline did not produce {output / name}")
    print(f"[done] timestamped perception and settlement proposal: {output}")


if __name__ == "__main__":
    main()
