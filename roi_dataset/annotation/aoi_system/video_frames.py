"""Reliable video metadata and frame selection for ROI editing."""
from __future__ import annotations

from pathlib import Path

import cv2


def probe_video(path: Path) -> tuple[float, int, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    if fps <= 0:
        fps = 25.0
    count = max(0, count)
    end_seconds = (count - 1) / fps if count > 0 else 0.0
    return fps, count, end_seconds


def read_video_frame(path: Path, *, seconds: float | None = None,
                     frame_index: int | None = None) -> tuple[object, int, float, float, int, float]:
    """Return BGR frame, index, actual seconds, FPS, count, last-frame seconds.

    When neither seconds nor frame_index is given, select the middle frame.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if fps <= 0:
            fps = 25.0
        end_seconds = (count - 1) / fps if count > 0 else 0.0
        if frame_index is None:
            if seconds is None:
                frame_index = (count - 1) // 2 if count else max(0, round(fps))
            else:
                frame_index = max(0, round(max(0.0, seconds) * fps))
        frame_index = max(0, frame_index)
        if count:
            frame_index = min(frame_index, count - 1)
        candidates = [frame_index]
        if frame_index:
            candidates += [max(0, frame_index - 1),
                           max(0, frame_index - round(fps)), 0]
        ok, frame = False, None
        for candidate in dict.fromkeys(candidates):
            cap.set(cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = cap.read()
            if ok:
                frame_index = candidate
                break
        if not ok:
            raise RuntimeError(f"Cannot read video frame: {path}")
        return frame, frame_index, frame_index / fps, fps, count, end_seconds
    finally:
        cap.release()
