"""Permanent cabinet-level holdout shared by annotation and training exports."""
from __future__ import annotations

import json
from pathlib import Path


REGISTRY = Path(__file__).with_name("permanent_external_test_cabinets.json")
TRAINING_CANDIDATE_CABINETS = frozenset()


def external_test_cabinets() -> set[str]:
    if not REGISTRY.is_file():
        raise FileNotFoundError(f"Permanent external-test registry is missing: {REGISTRY}")
    data = json.loads(REGISTRY.read_text(encoding="utf-8-sig"))
    cabinets = data.get("cabinets")
    if data.get("schema_version") != 1 or not isinstance(cabinets, list):
        raise ValueError(f"Invalid permanent external-test registry: {REGISTRY}")
    if any(not isinstance(cabinet, str) or not cabinet.strip() for cabinet in cabinets):
        raise ValueError(f"Invalid cabinet ID in {REGISTRY}")
    if len(cabinets) != len(set(cabinets)):
        raise ValueError(f"Duplicate cabinet ID in {REGISTRY}")
    return set(cabinets)


def cabinet_dataset_role(cabinet: str, permanent_external: set[str] | None = None) -> str:
    """Use the same role labels in frame, library, and cabinet inventories."""
    external = external_test_cabinets() if permanent_external is None else permanent_external
    if cabinet in external:
        return "permanent_external_test"
    if cabinet in TRAINING_CANDIDATE_CABINETS:
        return "training_candidate"
    return "development"
