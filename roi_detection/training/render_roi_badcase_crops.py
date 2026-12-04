"""Render one ground-truth crop per video for a chosen ROI class."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--class-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["gt_class"] == args.class_name]
    chosen = {}
    for row in rows:
        x1, y1, x2, y2 = map(float, row["gt_box"].split(","))
        area = (x2 - x1) * (y2 - y1)
        video = row["video_id"]
        if video not in chosen or area > chosen[video][0]:
            chosen[video] = (area, row)
    columns, tile_w, tile_h = 4, 400, 270
    entries = [pair[1] for pair in chosen.values()]
    sheet = Image.new("RGB", (columns * tile_w, ((len(entries) + columns - 1) // columns) * tile_h), "#101827")
    canvas = ImageDraw.Draw(sheet)
    for index, row in enumerate(entries):
        image = Image.open(args.images / row["image"]).convert("RGB")
        x1, y1, x2, y2 = map(float, row["gt_box"].split(","))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        size = max(x2 - x1, y2 - y1) * 1.6
        crop = image.crop((cx - size, cy - size, cx + size, cy + size))
        crop = ImageOps.contain(crop, (tile_w - 12, tile_h - 60))
        ox, oy = (index % columns) * tile_w, (index // columns) * tile_h
        sheet.paste(crop, (ox + (tile_w - crop.width) // 2, oy))
        caption = f"{row['video_id'].split('__')[1][-14:]}  {row['status']} -> {row['pred_class']}"
        canvas.text((ox + 8, oy + tile_h - 54), caption, fill="white")
        canvas.text((ox + 8, oy + tile_h - 34), row["image"][-24:], fill="#a9bdcc")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output, quality=88)
    print(f"{len(entries)} videos, {len(rows)} instances: {args.output}")


if __name__ == "__main__":
    main()
