"""Run a trained one-class YOLO detector to create editable draft boxes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import DEFAULT_FRAMES, DEFAULT_ROIS, PHASE2_CLASSES, atomic_json, read_csv, read_image, roi_polygons
from external_test_policy import external_test_cabinets


def roi_filter(box: list[float], polygons: list[np.ndarray], width: int, height: int,
               mode: str, min_outside_fraction: float) -> tuple[bool, bool, float]:
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    center_inside = any(cv2.pointPolygonTest(poly, (cx, cy), False) >= 0 for poly in polygons)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, polygons, 1)
    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    inside_fraction = float(mask[iy1:iy2, ix1:ix2].mean()) if ix2 > ix1 and iy2 > iy1 else 1.0
    keep = (not center_inside) if mode == "center_outside" else (1.0 - inside_fraction >= min_outside_fraction)
    return keep, center_inside, inside_fraction


def main() -> None:
    parser = argparse.ArgumentParser(description="Create editable drafts from legacy product/phone or current six-class YOLO weights")
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cabinet", help="Only prelabel one cabinet")
    parser.add_argument("--video-id", action="append", default=[],
                        help="Only prelabel this video_id; repeatable")
    parser.add_argument("--exclude-cabinet", action="append", default=[], help="Keep a cabinet entirely out of this pass")
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    parser.add_argument("--roi-mode", choices=["center_outside", "outside_fraction"], default="center_outside")
    parser.add_argument("--min-outside-fraction", type=float, default=0.5)
    parser.add_argument("--force-drafts", action="store_true", help="Replace existing drafts, never reviewed annotations")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    if not 0 < args.conf < 1:
        parser.error("--conf must be between 0 and 1")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics in the active environment") from exc
    frames_dir = args.frames_dir.resolve()
    rows = read_csv(frames_dir / "frames.csv")
    chosen = []
    for row in rows:
        cabinet = row["cabinet_id"]
        if args.cabinet and cabinet != args.cabinet:
            continue
        if args.video_id and row["video_id"] not in args.video_id:
            continue
        if cabinet in args.exclude_cabinet:
            continue
        stem = Path(row["image"]).stem
        if (frames_dir / "annotations" / f"{stem}.json").is_file():
            continue
        draft = frames_dir / "drafts" / f"{stem}.json"
        if draft.is_file():
            existing = json.loads(draft.read_text(encoding="utf-8-sig"))
            if existing.get("source") == "phase1_review_migration" or existing.get("phase2_review_required"):
                continue  # Never overwrite a human review awaiting phase-2 relabeling.
            if not args.force_drafts:
                continue
        chosen.append((row, draft))
    print(f"Frames for prelabeling: {len(chosen)}")
    if not chosen:
        return
    model = YOLO(str(args.weights.resolve()))
    names = {int(k): str(v) for k, v in dict(model.names).items()}
    permanent_external = external_test_cabinets()
    allowed = ({0: "product"}, {0: "product", 1: "phone"},
               dict(enumerate(PHASE2_CLASSES[:-1])))
    if names not in allowed:
        raise ValueError(f"Expected legacy product/phone or current six-class weights, found {model.names}")
    for i, (row, draft) in enumerate(chosen, 1):
        image = frames_dir / "frames" / row["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
        detector_image = read_image(image)
        height, width = detector_image.shape[:2]
        roi_name = row.get("roi_json", "")
        # Historical frames.csv stores paths from the original workspace.
        # Resolve the ROI by its filename inside the handoff instead.
        roi_path = DEFAULT_ROIS / Path(roi_name.replace(chr(92), "/")).name if roi_name else None
        if roi_path is not None and roi_path.is_file():
            polygons = roi_polygons(roi_path, width, height)
        elif row["cabinet_id"] in permanent_external and not roi_name:
            polygons = None  # External evaluation uses the full original frame.
        else:
            raise FileNotFoundError(f"ROI referenced by frames.csv is missing: {roi_name}")
        result = model.predict(source=detector_image, conf=args.conf, imgsz=args.imgsz,
                               device=args.device, verbose=False)[0]
        h, w = result.orig_shape
        shapes = []
        if result.boxes is not None:
            for box in result.boxes:
                label = names[int(box.cls.item())]
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                keep, center_inside, inside_fraction = (
                    roi_filter([x1, y1, x2, y2], polygons, width, height,
                               args.roi_mode, args.min_outside_fraction)
                    if polygons is not None else (True, False, 0.0)
                )
                if not keep:
                    continue
                shapes.append({
                    "label": label, "points": [[x1, y1], [x2, y2]],
                    "shape_type": "rectangle", "confidence": float(box.conf.item()),
                    "center_inside": center_inside, "inside_fraction": inside_fraction,
                })
        atomic_json(draft, {
            "imagePath": row["image"], "imageWidth": w, "imageHeight": h,
            "reviewed": False, "source": str(args.weights.resolve()), "shapes": shapes,
        })
        if i % 100 == 0 or i == len(chosen):
            print(f"Prelabeled {i}/{len(chosen)}")
    print("Drafts are editable in annotate.py and excluded from training until reviewed.")


if __name__ == "__main__":
    main()
