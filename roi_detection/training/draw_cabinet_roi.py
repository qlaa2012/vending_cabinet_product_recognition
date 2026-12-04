"""Interactively draw a cabinet polygon and save LabelMe-compatible JSON.

Left click adds a point, right click removes the last point, Enter closes the
polygon, S saves, and Q/Esc exits without saving. The polygon is stored in
the original video pixel coordinates, even when the preview is resized.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--time", type=float, default=None,
                        help="Seconds in video; default is the middle frame")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-width", type=int, default=1280)
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_index = (count - 1) // 2 if args.time is None and count else 0
    if args.time is not None:
        frame_index = max(0, round(args.time * fps))
    if count:
        frame_index = min(frame_index, count - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot read frame at {frame_index / fps:.2f}s")
    selected_time = frame_index / fps

    scale = min(1.0, args.max_width / max(width, 1))
    display = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    points: list[tuple[int, int]] = []
    closed = False
    window = "Draw cabinet ROI: left add, right undo, Enter finish, S save, Q quit"

    def redraw() -> None:
        canvas = display.copy()
        pts = [(round(x * scale), round(y * scale)) for x, y in points]
        for p in pts:
            cv2.circle(canvas, p, 4, (0, 0, 255), -1)
        if len(pts) > 1:
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], closed, (0, 255, 0), 2)
        cv2.imshow(window, canvas)

    def on_mouse(event, x, y, _flags, _param) -> None:
        nonlocal closed
        if event == cv2.EVENT_LBUTTONDOWN:
            if closed:
                return
            points.append((int(round(x / scale)), int(round(y / scale))))
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            closed = False
            points.pop()
            redraw()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    redraw()
    saved = False
    while True:
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (13, 10) and len(points) >= 3:
            closed = True
            redraw()
        if key == ord("s") and closed:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": "4.0.0",
                "flags": {},
                "shapes": [{"label": "container", "points": [[x, y] for x, y in points], "shape_type": "polygon", "flags": {}}],
                "imagePath": args.video.name,
                "imageData": None,
                "imageHeight": height,
                "imageWidth": width,
                "sourceVideo": str(args.video),
                "sourceTimeSec": selected_time,
            }
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Saved {len(points)} points to {args.output}")
            saved = True
            break
    cv2.destroyAllWindows()
    if not saved:
        print("ROI not saved")


if __name__ == "__main__":
    main()
