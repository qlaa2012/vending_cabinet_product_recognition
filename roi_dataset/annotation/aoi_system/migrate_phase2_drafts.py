"""Back up all live reviewed annotations and turn them into phase-2 review drafts.

Run without --apply to inspect the plan. Close the annotation GUI before --apply.
All previous model drafts are archived and removed from the active review queue.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

from common import DEFAULT_FRAMES, LEGACY_LABELS, KINDS, read_csv


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(frames_dir: Path) -> tuple[list[tuple[Path, Path, dict]], Counter]:
    images = {Path(row["image"]).stem: row["image"] for row in read_csv(frames_dir / "frames.csv")}
    if len(images) != len(read_csv(frames_dir / "frames.csv")):
        raise ValueError("Duplicate image stems in frames.csv")
    records = []
    counts = Counter()
    previous_drafts = list((frames_dir / "drafts").glob("*.json"))
    counts["archived_old_drafts"] = len(previous_drafts)
    for source in sorted((frames_dir / "annotations").glob("*.json")):
        if source.stem not in images:
            raise ValueError(f"Reviewed annotation is missing from frames.csv: {source}")
        data = json.loads(source.read_text(encoding="utf-8-sig"))
        if data.get("reviewed") is not True or data.get("imagePath") != images[source.stem]:
            raise ValueError(f"Invalid reviewed annotation: {source}")
        for shape in data.get("shapes", []):
            label = shape.get("label")
            if label not in KINDS and label not in LEGACY_LABELS:
                raise ValueError(f"Unknown label {label!r}: {source}")
            counts[f"old_{label}"] += 1
        target = frames_dir / "drafts" / source.name
        records.append((source, target, data))
    counts["reviewed_frames"] = len(records)
    return records, counts


def migrate(frames_dir: Path, backup: Path) -> dict:
    records, counts = plan(frames_dir)
    if not records:
        raise ValueError("No reviewed annotations remain to migrate")
    if backup.exists():
        raise FileExistsError(f"Backup directory already exists: {backup}")
    backup_reviews = backup / "annotations"
    backup_drafts = backup / "old_model_drafts"
    stage = backup / "staged_drafts"
    for folder in (backup_reviews, backup_drafts, stage):
        folder.mkdir(parents=True, exist_ok=False)
    manifest = []
    old_drafts = sorted((frames_dir / "drafts").glob("*.json"))
    for old_draft in old_drafts:
        shutil.copy2(old_draft, backup_drafts / old_draft.name)
    for source, target, data in records:
        shutil.copy2(source, backup_reviews / source.name)
        draft = copy.deepcopy(data)
        draft["reviewed"] = False
        draft["annotation_schema_version"] = 3
        draft["phase2_review_required"] = True
        draft["source"] = "phase1_review_migration"
        draft.pop("phone_reviewed", None)
        for shape in draft.get("shapes", []):
            old = shape["label"]
            shape["label"] = LEGACY_LABELS.get(old, old)
            if old in LEGACY_LABELS:
                shape["phase1_label"] = old
        (stage / target.name).write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({"image": data["imagePath"], "old_annotation_sha256": sha256(source)})
    (backup / "manifest.json").write_text(
        json.dumps({"counts": dict(counts), "files": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")
    # The complete backup and staged output exist before changing the live folders.
    processed = []
    try:
        for old_draft in old_drafts:
            old_draft.unlink()
        for source, target, _ in records:
            processed.append((source, target))
            shutil.copy2(stage / target.name, target)
            source.unlink()
    except Exception:
        for source, target in reversed(processed):
            shutil.copy2(backup_reviews / source.name, source)
            target.unlink(missing_ok=True)
        for old_draft in old_drafts:
            shutil.copy2(backup_drafts / old_draft.name, old_draft)
        raise
    counts["remaining_reviewed"] = len(list((frames_dir / "annotations").glob("*.json")))
    counts["backup"] = str(backup)
    (backup / "result.json").write_text(json.dumps(dict(counts), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backup", type=Path)
    args = parser.parse_args()
    frames_dir = args.frames_dir.resolve()
    if args.apply:
        backup = args.backup or frames_dir / f"phase2_migration_backup_{datetime.now():%Y%m%d_%H%M%S}"
        result = migrate(frames_dir, backup)
    else:
        _, counts = plan(frames_dir)
        result = dict(counts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
