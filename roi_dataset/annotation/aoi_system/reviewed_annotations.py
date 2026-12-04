"""Read the live phase-two human reviews used by the annotation workbench."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from common import DEFAULT_FRAMES, KINDS, PHASE2_CLASSES, read_csv
from external_test_policy import external_test_cabinets


def reviewed_labels(frames_dir: Path, image: str) -> list[str] | None:
    """Return box labels for a completed review, or None for a pending frame."""
    path = frames_dir / "annotations" / (Path(image).stem + ".json")
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (data.get("reviewed") is not True or data.get("phase2_reviewed") is not True
            or data.get("annotation_schema_version") != 3):
        return None
    return [shape.get("label", "") for shape in data.get("shapes", [])]


def summarize(frames_dir: Path = DEFAULT_FRAMES, external_only: bool = False) -> dict:
    """Count instances and distinct reviewed frames by cabinet and label."""
    frames = read_csv(frames_dir / "frames.csv")
    instances = Counter()
    image_counts = Counter()
    cabinets = defaultdict(Counter)
    reviewed = 0
    empty = 0
    unknown = Counter()
    indexed = set()
    external_cabinets = external_test_cabinets() if external_only else None
    indexed_count = 0
    video_ids = set()
    for row in frames:
        if external_cabinets is not None and row["cabinet_id"] not in external_cabinets:
            continue
        indexed_count += 1
        image = row["image"]
        indexed.add(Path(image).stem)
        labels = reviewed_labels(frames_dir, image)
        if labels is None:
            continue
        reviewed += 1
        video_ids.add(row["video_id"])
        empty += not labels
        cabinet = row["cabinet_id"]
        cabinets[cabinet]["reviewed_frames"] += 1
        cabinets[cabinet]["empty_frames"] += not labels
        for label in labels:
            if label not in KINDS:
                unknown[label] += 1
            instances[label] += 1
            cabinets[cabinet][label] += 1
        image_counts.update(set(labels))
    orphan_files = ([] if external_only else
                    [p.name for p in (frames_dir / "annotations").glob("*.json")
                     if p.stem not in indexed])
    order = list(PHASE2_CLASSES) + ["ignore", "multi_item_ambiguous", "reflection"]
    return {
        "scope": "permanent_external_test" if external_only else "all",
        "indexed_frames": indexed_count, "reviewed_frames": reviewed,
        "reviewed_videos": len(video_ids), "empty_frames": empty,
        "classes": {name: {"instances": instances[name], "frames": image_counts[name]}
                    for name in order},
        "by_cabinet": {name: dict(sorted(count.items())) for name, count in sorted(cabinets.items())},
        "unknown_labels": dict(unknown), "orphan_annotation_files": orphan_files,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--external-only", action="store_true",
                        help="Count only reviewed frames from permanent external-test cabinets")
    args = parser.parse_args()
    print(json.dumps(summarize(args.frames_dir, args.external_only), ensure_ascii=False, indent=2))
