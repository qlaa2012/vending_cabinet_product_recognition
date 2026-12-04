"""Keep newly reviewed ROI frames out of training until they have been tested.

The approved image list is a historical two-class training snapshot unless
--promote is called explicitly. Seven-class data use a separate export.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from dataset_library import DEFAULT_LIBRARY
from common import DEFAULT_FRAMES


APPROVED = DEFAULT_LIBRARY / "approved_training_images.txt"


def live_reviews(frames_dir: Path) -> dict[str, str]:
    reviewed = {}
    with (frames_dir / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image = row["image"]
            annotation = frames_dir / "annotations" / (Path(image).stem + ".json")
            if annotation.is_file():
                data = json.loads(annotation.read_text(encoding="utf-8-sig"))
                if data.get("reviewed") is not True or data.get("imagePath") != image:
                    raise ValueError(f"Invalid reviewed annotation: {annotation}")
                reviewed[image] = row["cabinet_id"]
    return reviewed


def write_approved(names: set[str]) -> None:
    APPROVED.parent.mkdir(parents=True, exist_ok=True)
    temporary = APPROVED.with_suffix(".txt.tmp")
    temporary.write_text("".join(f"{name}\n" for name in sorted(names)), encoding="utf-8")
    temporary.replace(APPROVED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "initialize", "promote"))
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--image-list", type=Path,
                        help="For promote: names of reviewed test images to admit; default is all pending")
    args = parser.parse_args()
    reviewed = live_reviews(args.frames_dir)
    trainable = set(reviewed)
    if args.command == "initialize":
        if APPROVED.exists():
            raise FileExistsError(f"Training snapshot already exists: {APPROVED}")
        write_approved(trainable)
    if not APPROVED.is_file():
        parser.error(f"Training snapshot missing: {APPROVED}; run initialize once")
    approved = set(APPROVED.read_text(encoding="utf-8-sig").splitlines())
    invalid = approved - trainable
    if invalid:
        raise ValueError(f"Approved list has {len(invalid)} no-longer-reviewed images")
    pending = trainable - approved
    if args.command == "promote":
        selected = ({line.strip() for line in args.image_list.read_text(encoding="utf-8-sig").splitlines()
                     if line.strip()} if args.image_list else pending)
        if not selected or not selected <= pending:
            raise ValueError("Promotion list must contain only currently pending reviewed images")
        approved.update(selected)
        write_approved(approved)
        pending -= selected
        print(f"Promoted {len(selected)} tested images into the training snapshot")
    counts = Counter(reviewed[image] for image in approved)
    print(json.dumps({"approved": len(approved), "pending_test": len(pending),
                      "approved_by_cabinet": dict(sorted(counts.items())),
                      "approved_list": str(APPROVED)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
