"""Shared files, ROI and annotation helpers for the AOI labeling workflow."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

HANDOFF_ROOT = Path(__file__).resolve().parents[3]
PROJECT = HANDOFF_ROOT / "roi_dataset"
DEFAULT_VIDEOS = PROJECT / "videos"
DEFAULT_SOURCE_MANIFEST = PROJECT / "resources/indexes/source_manifest.csv"
DEFAULT_DEVELOPMENT = HANDOFF_ROOT / "sku_matching/datasets/min_dataset_UBao_37102020"


def registered_video_path(value: str, videos_root: Path) -> Path | None:
    """Rebase historical development videos without opening the old workspace."""
    normalized = value.replace(chr(92), "/")
    marker = "min_dataset_UBao_37102020/"
    if marker in normalized:
        return DEFAULT_DEVELOPMENT / normalized.split(marker, 1)[1]
    path = Path(value)
    if not path.is_absolute():
        return videos_root / path
    resolved = path.resolve()
    return resolved if HANDOFF_ROOT in resolved.parents else None
DEFAULT_ROIS = PROJECT / "resources/cabinet_rois"
DEFAULT_FRAMES = PROJECT / "resources/annotations"
ORDER_COLUMN = "\u5916\u90e8\u8ba2\u5355\u53f7"
URL_COLUMN = "\u89c6\u9891\u94fe\u63a5"
PHASE2_CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone", "other_products")
AUXILIARY_KINDS = {"ignore", "multi_item_ambiguous", "reflection"}
KINDS = set(PHASE2_CLASSES) | AUXILIARY_KINDS
LEGACY_LABELS = {"product": "other_products", "phone": "Phone"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def roi_file(roi_dir: Path, cabinet_id: str, camera: str = "main") -> Path:
    return roi_dir / f"{cabinet_id}_{camera}.json"


def roi_polygons(path: Path, width: int, height: int) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    src_w = int(data["imageWidth"])
    src_h = int(data["imageHeight"])
    if src_w <= 0 or src_h <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {path}")
    aspect_diff = abs(width / height - src_w / src_h) / (src_w / src_h)
    if aspect_diff > 0.01:
        raise ValueError(f"ROI aspect ratio differs from video by {aspect_diff:.1%}: {path}")
    polygons = []
    for shape in data.get("shapes", []):
        if shape.get("label") not in {"container", "exclude"}:
            continue
        points = np.asarray(shape.get("points", []), dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
            raise ValueError(f"Invalid ROI polygon in {path}")
        points[:, 0] *= width / src_w
        points[:, 1] *= height / src_h
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
        polygons.append(np.rint(points).astype(np.int32))
    if not polygons:
        raise ValueError(f"No container/exclude polygon in {path}")
    return polygons


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jpeg(path: Path, frame: np.ndarray, quality: int = 95) -> None:
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded.tofile(str(path))


def read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(str(path), dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Could not decode {path}")
    return frame


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
