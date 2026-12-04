"""Read frozen validation/test video groups from the delivered dataset archive."""
from __future__ import annotations

import csv
from pathlib import Path

from common import HANDOFF_ROOT

ARCHIVE = HANDOFF_ROOT / ("roi_dataset/datasets/"
                                 "roi_6class_domain_fixed400test200val_20261123/"
                                 "export_manifest.csv")


def _manifest_rows(manifest: Path):
    if not manifest.is_file():
        raise FileNotFoundError(f"Frozen domain split manifest is required: {manifest}")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def reserved_video_ids(archive: Path = ARCHIVE) -> set[str]:
    reserved = {row["video_id"] for row in _manifest_rows(archive)
                if row["split"] in {"val", "test"}}
    if not reserved:
        raise ValueError(f"No validation/test video groups in {archive}")
    return reserved


def frozen_image_names(archive: Path = ARCHIVE) -> set[str]:
    return {row["image"] for row in _manifest_rows(archive)
            if row["split"] in {"val", "test"}}
