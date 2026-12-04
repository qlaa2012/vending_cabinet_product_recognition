"""Measure product-detector false positives in confirmed reflection boxes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DEFAULT_FRAMES, read_csv, read_image, write_csv
from export_yolo import rectangles


def inside(box: list[float], region: list[float]) -> bool:
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


def iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1e-9, area_a + area_b - intersection)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-manifest", type=Path, required=True,
                        help="export_manifest.csv from a video/cabinet-disjoint dataset")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing weights: {args.weights}")
    rows = [row for row in read_csv(args.export_manifest) if row["split"] == args.split]
    rows = [row for row in rows if int(row.get("reflection_count", 0)) > 0]
    if not rows:
        raise ValueError(f"No reviewed reflection examples in {args.split}; annotate some first")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install ultralytics before evaluation") from exc
    model = YOLO(str(args.weights.resolve()))
    names = {int(k): str(v) for k, v in dict(model.names).items()}
    if names not in ({0: "product"}, {0: "product", 1: "phone"}):
        raise ValueError(f"Expected product or product/phone detector, found {model.names}")
    details = []
    frame_hits = 0
    box_hits = 0
    total_reflections = 0
    product_matched = 0
    total_products = 0
    for index, row in enumerate(rows, 1):
        image = Path(row["source_frame"])
        annotation = json.loads(Path(row["source_annotation"]).read_text(encoding="utf-8-sig"))
        frame = read_image(image)
        h, w = frame.shape[:2]
        products, _phones, _uncertain, reflections = rectangles(annotation, w, h)
        result = model.predict(source=str(image), conf=args.conf, imgsz=args.imgsz,
                               device=args.device, verbose=False)[0]
        predictions = []
        if result.boxes is not None:
            for box in result.boxes:
                if int(box.cls.item()) == 0:
                    predictions.append(([float(v) for v in box.xyxy[0].tolist()], float(box.conf.item())))
        reflected = [(box, conf) for box, conf in predictions
                     if any(inside(box, region) for region in reflections)]
        touched = sum(any(inside(box, region) for box, _conf in predictions) for region in reflections)
        matched = sum(any(iou(product, box) >= 0.5 for box, _conf in predictions)
                      for product in products)
        frame_hits += bool(reflected)
        box_hits += touched
        total_reflections += len(reflections)
        total_products += len(products)
        product_matched += matched
        details.append({
            "image": row["image"], "video_id": row["video_id"], "cabinet_id": row["cabinet_id"],
            "reflection_boxes": len(reflections), "predictions_in_reflection": len(reflected),
            "reflection_boxes_hit": touched, "max_reflection_conf": round(max((c for _b, c in reflected), default=0), 5),
            "product_boxes": len(products), "product_boxes_recalled_iou50": matched,
        })
        if index % 100 == 0 or index == len(rows):
            print(f"Evaluated {index}/{len(rows)}")
    summary = {
        "split": args.split, "frames_with_reflection": len(rows),
        "reflection_frame_false_positive_rate": frame_hits / len(rows),
        "reflection_box_hit_rate": box_hits / total_reflections,
        "mean_predictions_in_reflection_per_frame":
            sum(int(row["predictions_in_reflection"]) for row in details) / len(rows),
        "product_recall_iou50_on_same_frames":
            product_matched / total_products if total_products else None,
        "product_box_count_on_same_frames": total_products,
        "confidence_threshold": args.conf, "weights": str(args.weights.resolve()),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "reflection_detail.csv",
              ["image", "video_id", "cabinet_id", "reflection_boxes", "predictions_in_reflection",
               "reflection_boxes_hit", "max_reflection_conf", "product_boxes",
               "product_boxes_recalled_iou50"], details)
    (args.output / "reflection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
