"""Check downloaded AOI video files can be decoded and summarize their metadata."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-per-cabinet", type=int, default=0,
                        help="Audit at most N videos per URL cabinet; 0 checks all")
    parser.add_argument("--report-dir", type=Path,
                        help="Write audit and preview here instead of the unified video root")
    parser.add_argument("--preview", action="store_true", help="Save one middle-frame preview per cabinet")
    parser.add_argument("--preview-columns", type=int, default=1,
                        help="Number of cabinet preview columns; use 4 for large batches")
    args = parser.parse_args()
    if args.limit < 0 or args.max_per_cabinet < 0 or args.preview_columns < 1:
        parser.error("--limit/--max-per-cabinet must be nonnegative and preview columns positive")
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if args.limit:
        records = records[:args.limit]
    if args.max_per_cabinet:
        picked = Counter()
        selected = []
        for record in records:
            cabinet = record["url_path_device_id"]
            if picked[cabinet] < args.max_per_cabinet:
                selected.append(record)
                picked[cabinet] += 1
        records = selected
    report_dir = (args.report_dir or args.videos).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    previews: dict[str, Image.Image] = {}
    for record in records:
        cabinet = record["url_path_device_id"]
        order = record["外部订单号"]
        path = args.videos / cabinet / f"{order}_main.mp4"
        result = {"cabinet_id": cabinet, "external_order_id": order,
                  "relative_path": str(path.relative_to(args.videos)), "bytes": 0,
                  "frames": 0, "fps": 0.0, "width": 0, "height": 0, "status": "missing"}
        if path.is_file():
            result["bytes"] = path.stat().st_size
            capture = cv2.VideoCapture(str(path))
            if capture.isOpened():
                frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                result.update(frames=frames, fps=round(capture.get(cv2.CAP_PROP_FPS), 3),
                              width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                first_ok, _ = capture.read()
                middle_ok = False
                if frames > 1:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frames // 2)
                    middle_ok, middle = capture.read()
                    if middle_ok and args.preview and cabinet not in previews:
                        previews[cabinet] = Image.fromarray(cv2.cvtColor(middle, cv2.COLOR_BGR2RGB))
                result["status"] = "ok" if first_ok and middle_ok and frames > 1 else "decode_failed"
            else:
                result["status"] = "open_failed"
            capture.release()
        rows.append(result)
        if len(rows) % 100 == 0:
            print(f"Checked {len(rows)}/{len(records)} videos", flush=True)
    output = report_dir / "decode_audit.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary = {"expected": len(records), "status": dict(Counter(row["status"] for row in rows)),
               "by_cabinet": {cabinet: dict(Counter(row["status"] for row in rows if row["cabinet_id"] == cabinet))
                              for cabinet in sorted({row["cabinet_id"] for row in rows})},
               "total_bytes": sum(row["bytes"] for row in rows), "audit_csv": str(output)}
    (report_dir / "decode_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if previews:
        columns = min(args.preview_columns, len(previews))
        tile_w, tile_h = (640, 420) if columns == 1 else (380, 280)
        sheet = Image.new("RGB", (tile_w * columns,
                                  tile_h * ((len(previews) + columns - 1) // columns)), "#111827")
        canvas = ImageDraw.Draw(sheet)
        for index, (cabinet, frame) in enumerate(previews.items()):
            fitted = ImageOps.contain(frame, (tile_w, tile_h - 35))
            x = (index % columns) * tile_w
            y = (index // columns) * tile_h
            sheet.paste(fitted, (x + (tile_w - fitted.width) // 2, y))
            canvas.text((x + 10, y + tile_h - 25), cabinet, fill="white")
        sheet.save(report_dir / "cabinet_midframe_preview.jpg", quality=88)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["status"].get("ok", 0) == len(records) else 1)


if __name__ == "__main__":
    main()
