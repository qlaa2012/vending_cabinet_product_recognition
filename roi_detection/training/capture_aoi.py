"""Run a YOLO detector, reject cabinet-internal boxes, and save AOI crops."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_polygons(path: Path, width: int, height: int) -> list[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    shapes = [s for s in data.get("shapes", []) if s.get("label") in {"container", "cabinet", "inside", "exclude", "reflection"}]
    if not shapes:
        raise ValueError(f"No polygon found in {path}")
    src_w, src_h = float(data.get("imageWidth", width)), float(data.get("imageHeight", height))
    polygons = []
    for shape in shapes:
        points = np.asarray(shape["points"], dtype=np.float32)
        points[:, 0] *= width / src_w
        points[:, 1] *= height / src_h
        polygons.append(np.round(points).astype(np.int32))
    return polygons


def crop_with_margin(frame: np.ndarray, box: list[float], margin: float) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1, y1 = max(0, int(x1 - bw * margin)), max(0, int(y1 - bh * margin))
    x2, y2 = min(w, int(x2 + bw * margin)), min(h, int(y2 + bh * margin))
    return frame[y1:y2, x1:x2], (x1, y1, x2, y2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--roi", required=True, type=Path)
    parser.add_argument("--sample-fps", type=float, default=10.0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--classes", nargs="*", type=int)
    parser.add_argument("--allow-multiclass", action="store_true", help="Diagnostic use only unless every model class is a product category")
    parser.add_argument("--roi-mode", choices=("center_outside", "outside_fraction"), default="center_outside")
    parser.add_argument("--min-outside-fraction", type=float, default=0.5)
    parser.add_argument("--crop-margin", type=float, default=0.05)
    parser.add_argument("--max-detections", type=int, default=30)
    parser.add_argument("--save-overlay", action="store_true")
    parser.add_argument("--mask-cabinet", action="store_true", help="Use the same cabinet mask as training; AOI crops still come from the raw frame")
    args = parser.parse_args()
    if args.sample_fps < 0:
        raise ValueError("--sample-fps must be >= 0")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics in the active environment first") from exc
    model = YOLO(str(args.weights))
    names = {int(k): str(v) for k, v in dict(model.names).items()}
    if names not in ({0: "product"}, {0: "product", 1: "phone"}) and not args.classes and not args.allow_multiclass:
        raise ValueError(f"Expected product or product/phone weights; got {model.names}. "
                         "Use --classes only for explicit diagnostics.")
    product_class = next((key for key, label in names.items() if label == "product"), None)
    if product_class is None and not args.classes:
        raise ValueError("No product class in weights; provide --classes for diagnostics")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    polygons = load_polygons(args.roi, width, height)
    roi_mask = np.zeros((height, width), dtype=np.uint8)
    if polygons:
        cv2.fillPoly(roi_mask, polygons, 1)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}. Use a fresh output directory.")
    (out / "aoi").mkdir(parents=True, exist_ok=True)
    if args.save_overlay:
        (out / "overlays").mkdir(parents=True, exist_ok=True)
    detections_path = out / "detections.jsonl"
    frame_rows = []
    aoi_rows = []
    decoded = 0
    processed = 0
    kept_count = 0
    next_time = 0.0
    with detections_path.open("w", encoding="utf-8") as log:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            time_s = decoded / fps
            decoded += 1
            if args.sample_fps > 0 and time_s + 1e-9 < next_time:
                continue
            if args.sample_fps > 0:
                next_time += 1.0 / args.sample_fps
                while next_time <= time_s + 1e-9:
                    next_time += 1.0 / args.sample_fps
            processed += 1
            model_frame = frame.copy() if args.mask_cabinet else frame
            if args.mask_cabinet:
                cv2.fillPoly(model_frame, polygons, (114, 114, 114))
            kwargs = {"source": model_frame, "conf": args.conf, "imgsz": args.imgsz, "verbose": False}
            if args.device is not None:
                kwargs["device"] = args.device
            if args.classes:
                kwargs["classes"] = args.classes
            elif not args.allow_multiclass:
                kwargs["classes"] = [product_class]
            result = model.predict(**kwargs)[0]
            boxes = result.boxes
            frame_record = {"video": args.video.name, "frame_index": decoded - 1, "time_ms": round(time_s * 1000, 3), "detections": []}
            overlay = frame.copy() if args.save_overlay else None
            if overlay is not None and polygons:
                cv2.polylines(overlay, polygons, True, (0, 255, 0), 2)
            n = min(len(boxes), args.max_detections)
            for i in range(n):
                xyxy = [float(x) for x in boxes.xyxy[i].tolist()]
                conf = float(boxes.conf[i])
                cls = int(boxes.cls[i])
                x1, y1, x2, y2 = map(int, xyxy)
                cx, cy = (xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2
                inside_fraction = 0.0
                if polygons:
                    x1c, y1c, x2c, y2c = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
                    if x2c > x1c and y2c > y1c:
                        inside_fraction = float(roi_mask[y1c:y2c, x1c:x2c].mean())
                center_inside = bool(polygons) and any(cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0 for poly in polygons)
                keep = (not center_inside) if args.roi_mode == "center_outside" else (1.0 - inside_fraction >= args.min_outside_fraction)
                reason = "kept" if keep else "inside_cabinet"
                item = {"bbox": xyxy, "confidence": conf, "class_id": cls, "center_inside": center_inside, "inside_fraction": round(inside_fraction, 6), "keep": keep, "reason": reason, "event_status": "outside_unverified" if keep else "inside_excluded"}
                frame_record["detections"].append(item)
                color = (0, 200, 0) if keep else (0, 0, 255)
                if overlay is not None:
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(overlay, f"{cls}:{conf:.2f}", (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                if keep:
                    crop, crop_box = crop_with_margin(frame, xyxy, args.crop_margin)
                    if crop.size == 0:
                        continue
                    name = f"{args.video.stem}__f{decoded - 1:08d}__d{i:02d}.jpg"
                    path = out / "aoi" / name
                    ok_crop, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if ok_crop:
                        enc.tofile(str(path))
                        item["aoi"] = str(path.relative_to(out)).replace("\\", "/")
                        item["crop_bbox"] = crop_box
                        aoi_rows.append({
                            "aoi": item["aoi"],
                            "video": args.video.name,
                            "frame_index": decoded - 1,
                            "time_ms": round(time_s * 1000, 3),
                            "detection_index": i,
                            "confidence": conf,
                            "class_id": cls,
                            "bbox_xyxy": ",".join(f"{v:.2f}" for v in xyxy),
                            "inside_fraction": round(inside_fraction, 6),
                            "event_status": "outside_unverified",
                        })
                        kept_count += 1
            log.write(json.dumps(frame_record, ensure_ascii=False) + "\n")
            frame_rows.append({"frame_index": decoded - 1, "time_ms": round(time_s * 1000, 3), "raw_count": len(boxes), "kept_count": sum(1 for d in frame_record["detections"] if d["keep"])})
            if overlay is not None:
                overlay_path = out / "overlays" / f"{args.video.stem}__f{decoded - 1:08d}.jpg"
                ok_overlay, encoded_overlay = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok_overlay:
                    encoded_overlay.tofile(str(overlay_path))
    cap.release()
    with (out / "frames.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_index", "time_ms", "raw_count", "kept_count"])
        writer.writeheader(); writer.writerows(frame_rows)
    with (out / "aoi_manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["aoi", "video", "frame_index", "time_ms", "detection_index", "confidence", "class_id", "bbox_xyxy", "inside_fraction", "event_status"])
        writer.writeheader(); writer.writerows(aoi_rows)
    summary = {"video": str(args.video), "weights": str(args.weights), "decoded_frames": decoded, "processed_frames": processed, "raw_detections": sum(r["raw_count"] for r in frame_rows), "kept_detections": kept_count, "roi_mode": args.roi_mode, "mask_cabinet": args.mask_cabinet, "conf": args.conf, "sample_fps": args.sample_fps}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
