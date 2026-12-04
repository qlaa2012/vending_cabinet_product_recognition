"""Inspect frozen six-class ROI test errors at the current 0.15 confidence."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

from evaluate_roi_holdout import CLASSES, ROOT, DEFAULT_RUN, group, iou


def labels_for(image: Path, size: tuple[int, int]):
    width, height = size
    label = image.parents[2] / "labels/test" / f"{image.stem}.txt"
    rows = []
    for line in label.read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split()[:5])
        rows.append((int(cls), np.array([(x-w/2)*width, (y-h/2)*height,
                                        (x+w/2)*width, (y+h/2)*height])))
    return rows


def pairs(targets, preds):
    edges = sorted(((iou(p[1], t[1]), pi, ti) for pi, p in enumerate(preds)
                    for ti, t in enumerate(targets) if group(p[0]) == group(t[0])),
                   reverse=True)
    assigned_gt, assigned_pred = {}, {}
    for score, pi, ti in edges:
        if score < .5:
            break
        if pi not in assigned_pred and ti not in assigned_gt:
            assigned_gt[ti] = (pi, score)
            assigned_pred[pi] = (ti, score)
    return assigned_gt, assigned_pred


def box_string(box):
    return ",".join(str(round(float(v), 1)) for v in box)


def make_sheet(rows: list[dict], image_dir: Path, output: Path, title: str) -> None:
    if not rows:
        return
    font_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    font = ImageFont.truetype(str(font_path), 18) if font_path.is_file() else ImageFont.load_default()
    small = ImageFont.truetype(str(font_path), 14) if font_path.is_file() else ImageFont.load_default()
    tile_w, tile_h, columns = 470, 340, 4
    sheet = Image.new("RGB", (tile_w*columns, tile_h*((len(rows)+columns-1)//columns)+36), "#101827")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 6), title, font=font, fill="white")
    for index, row in enumerate(rows):
        image = Image.open(image_dir / row["image"]).convert("RGB")
        width, height = image.size
        gt = [float(x) for x in row["gt_box"].split(",")]
        cx, cy = (gt[0]+gt[2])/2, (gt[1]+gt[3])/2
        crop_w = max(260, (gt[2]-gt[0])*3.2)
        crop_h = max(240, (gt[3]-gt[1])*3.2)
        left = max(0, min(width-crop_w, cx-crop_w/2))
        top = max(0, min(height-crop_h, cy-crop_h/2))
        right, bottom = min(width, left+crop_w), min(height, top+crop_h)
        crop = image.crop((int(left), int(top), int(right), int(bottom)))
        x0 = (index % columns)*tile_w
        y0 = 36+(index // columns)*tile_h
        fitted = ImageOps.contain(crop, (tile_w-16, 260))
        ox = x0+(tile_w-fitted.width)//2
        oy = y0+5+(260-fitted.height)//2
        sheet.paste(fitted, (ox, oy))
        scale_x, scale_y = fitted.width/crop.width, fitted.height/crop.height
        def frame_box(values, color):
            draw.rectangle((ox+(values[0]-left)*scale_x, oy+(values[1]-top)*scale_y,
                            ox+(values[2]-left)*scale_x, oy+(values[3]-top)*scale_y),
                           outline=color, width=3)
        frame_box(gt, "#38d77b")
        if row["pred_box"]:
            frame_box([float(x) for x in row["pred_box"].split(",")], "#ff595e")
        label = f"GT {row['gt_class']} -> {row['pred_class'] or 'MISS'}  IoU {row['iou']}  conf {row['pred_conf']}"
        draw.text((x0+10, y0+266), label, font=small, fill="white")
        draw.text((x0+10, y0+290), f"{row['image'][-61:]}  H/W {row['gt_h_w']}",
                  font=small, fill="#b9c8d8")
        draw.text((x0+10, y0+314), f"{row['status']}  video {row['video_id'][-29:]}",
                  font=small, fill="#f7bc60")
    sheet.save(output, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / f"product_capture/runs/train/{DEFAULT_RUN}/weights/best.pt")
    parser.add_argument("--data", type=Path, default=ROOT / f"product_capture/datasets/yolo_train/{DEFAULT_RUN}/dataset.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / f"product_capture/runs/eval/{DEFAULT_RUN}_test300/badcases")
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=.15)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output must be empty: {output}")
    image_dir = args.data.resolve().parent / "images/test"
    if len(list(image_dir.glob("*.jpg"))) != 300:
        parser.error("Expected frozen 300-image test split")
    output.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.model.resolve()))
    rows, detection_rows = [], []
    for result in model.predict(source=str(image_dir), stream=True, batch=1, imgsz=640,
                                conf=args.conf, iou=.7, device=args.device, verbose=False):
        image = Path(result.path)
        size = (result.orig_shape[1], result.orig_shape[0])
        targets = labels_for(image, size)
        predictions = [(int(cls), np.asarray(box, dtype=float), float(conf)) for cls, box, conf in
                       zip(result.boxes.cls.cpu().numpy(), result.boxes.xyxy.cpu().numpy(),
                           result.boxes.conf.cpu().numpy())]
        gt_pairs, pred_pairs = pairs(targets, predictions)
        for ti, (cls, box) in enumerate(targets):
            if ti in gt_pairs:
                pi, overlap = gt_pairs[ti]
                pred_cls, pred_box, pred_conf = predictions[pi]
                status = "correct" if pred_cls == cls else "shape_confusion"
            else:
                near = sorted(((iou(box, pbox), pi) for pi, (_, pbox, _) in enumerate(predictions)),
                              reverse=True)
                overlap, pi = near[0] if near else (0., None)
                if pi is not None:
                    pred_cls, pred_box, pred_conf = predictions[pi]
                else:
                    pred_cls, pred_box, pred_conf = None, None, None
                status = ("cross_group_confusion" if overlap >= .5 else
                          "low_iou_or_no_detection")
            h_w = (box[3]-box[1])/(box[2]-box[0]) if box[2] > box[0] else 0.
            rows.append({"image": image.name, "video_id": image.stem.rsplit("__f", 1)[0],
                         "gt_class": CLASSES[cls], "gt_box": box_string(box),
                         "gt_h_w": round(float(h_w), 2), "status": status,
                         "pred_class": CLASSES[pred_cls] if pred_cls is not None else "",
                         "pred_box": box_string(pred_box) if pred_box is not None else "",
                         "pred_conf": round(pred_conf, 3) if pred_conf is not None else "",
                         "iou": round(float(overlap), 3)})
        for pi, (cls, box, conf) in enumerate(predictions):
            detection_rows.append({"image": image.name, "pred_class": CLASSES[cls],
                                   "pred_conf": round(conf, 3), "pred_box": box_string(box),
                                   "matched_gt": CLASSES[targets[pred_pairs[pi][0]][0]]
                                   if pi in pred_pairs else "",
                                   "matched_iou": round(float(pred_pairs[pi][1]), 3)
                                   if pi in pred_pairs else ""})
    with (output / "gt_cases.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "detections.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(detection_rows[0]))
        writer.writeheader()
        writer.writerows(detection_rows)
    groups = defaultdict(list)
    for row in rows:
        if row["gt_class"] in ("Cuboid", "Pouch"):
            groups[row["gt_class"]].append(row)
    for name, selected in (("cuboid", groups["Cuboid"]),
                           ("pouch_confusions", [r for r in groups["Pouch"] if r["status"] == "shape_confusion"]),
                           ("pouch_misses", [r for r in groups["Pouch"] if r["status"] != "shape_confusion" and r["status"] != "correct"])):
        chosen, per_video = [], Counter()
        for row in sorted(selected, key=lambda x: (x["video_id"], x["image"])):
            if per_video[row["video_id"]] < 3:
                chosen.append(row)
                per_video[row["video_id"]] += 1
        for start in range(0, len(chosen), 16):
            make_sheet(chosen[start:start+16], image_dir, output / f"{name}_{start//16+1:02d}.jpg",
                       f"{name}: green=GT, red=prediction; conf>={args.conf}")
    summary = {"gt_status": dict(Counter(row["status"] for row in rows)),
               "cuboid": dict(Counter((row["status"], row["pred_class"]) for row in groups["Cuboid"])),
               "pouch": dict(Counter((row["status"], row["pred_class"]) for row in groups["Pouch"])),
               "gt_count": len(rows), "prediction_count": len(detection_rows),
               "conf": args.conf}
    # JSON object keys must be strings; preserve tuple keys in readable form.
    summary["cuboid"] = {f"{status}:{pred}": n for (status, pred), n in summary["cuboid"].items()}
    summary["pouch"] = {f"{status}:{pred}": n for (status, pred), n in summary["pouch"].items()}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
