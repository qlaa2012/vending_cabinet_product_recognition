"""Add timestamped hand detections and cabinet entry/exit events to a demo run.

The hand model is the trajectory-domain detector from the 2026-11-12 handoff.
Tracking here is a small online association layer. It does not claim to
reproduce the handoff's offline physical-hand stitching or shopping metrics.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from postprocess import render_frame


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "product_capture/aoi_system"))
DEFAULT_WEIGHTS = ROOT / "product_capture/weights/handoff/hand_det_traj_cabinet_ft2.pt"
ZONE_NAMES = {"Z_shelf": "柜内", "Z_trans": "临界区", "Z_out": "柜外"}


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / max(1, area_a + area_b - inter)


def hand_anchor(box: tuple[int, int, int, int]) -> tuple[float, float]:
    """Top center of the hand box: a fingertip proxy, not a pose landmark."""
    return ((box[0] + box[2]) / 2.0, float(box[1]))


def zone_of(anchor: tuple[float, float], polygons: list[np.ndarray],
            door_y: float, previous: str | None, margin: float) -> str:
    x, y = anchor
    distance = max(cv2.pointPolygonTest(poly, (float(x), float(y)), True)
                   for poly in polygons)
    if distance > (-margin if previous == "Z_shelf" else margin):
        return "Z_shelf"
    if previous == "Z_out":
        return "Z_out" if y > door_y - margin else "Z_trans"
    return "Z_out" if y > door_y + margin else "Z_trans"


@dataclass
class HandTrack:
    hand_id: int
    box: tuple[int, int, int, int]
    last_frame: int
    zone: str
    pending_zone: str | None = None
    pending_count: int = 0
    pending_frame: int = -1
    pending_seconds: float = 0.0


class HandMotionTracker:
    def __init__(self, polygons: list[np.ndarray], image_height: int,
                 *, margin_px: float = 12.0, confirm_frames: int = 2,
                 max_gap_frames: int = 6):
        if confirm_frames < 1 or max_gap_frames < 0:
            raise ValueError("confirm_frames must be positive and max_gap_frames nonnegative")
        self.polygons = polygons
        self.margin = margin_px * image_height / 720.0
        self.door_y = 500.0 * image_height / 720.0
        self.confirm_frames = confirm_frames
        self.max_gap_frames = max_gap_frames
        self.tracks: dict[int, HandTrack] = {}
        self.next_id = 1

    @staticmethod
    def _cost(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float | None:
        iou = box_iou(a, b)
        ac = ((a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0)
        bc = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        distance = math.dist(ac, bc)
        scale = max(math.hypot(a[2] - a[0], a[3] - a[1]),
                    math.hypot(b[2] - b[0], b[3] - b[1]), 1.0)
        if iou < 0.05 and distance > 0.65 * scale:
            return None
        return 1.0 - iou + 0.5 * distance / scale

    def update(self, frame_index: int, seconds: float,
               detections: list[dict]) -> tuple[list[dict], list[dict]]:
        self.tracks = {key: track for key, track in self.tracks.items()
                       if frame_index - track.last_frame <= self.max_gap_frames + 1}
        pairs = []
        for hand_id, track in self.tracks.items():
            for index, detection in enumerate(detections):
                cost = self._cost(track.box, tuple(detection["bbox_xyxy"]))
                if cost is not None:
                    pairs.append((cost, hand_id, index))
        assigned: dict[int, int] = {}
        used_tracks = set()
        for _, hand_id, index in sorted(pairs):
            if hand_id not in used_tracks and index not in assigned:
                assigned[index] = hand_id
                used_tracks.add(hand_id)

        observations, events = [], []
        for index, detection in enumerate(detections):
            box = tuple(detection["bbox_xyxy"])
            anchor = hand_anchor(box)
            hand_id = assigned.get(index)
            if hand_id is None:
                hand_id = self.next_id
                self.next_id += 1
                initial = zone_of(anchor, self.polygons, self.door_y, None, self.margin)
                track = HandTrack(hand_id, box, frame_index, initial)
                self.tracks[hand_id] = track
            else:
                track = self.tracks[hand_id]
                observed = zone_of(anchor, self.polygons, self.door_y,
                                   track.zone, self.margin)
                if observed == track.zone:
                    track.pending_zone = None
                    track.pending_count = 0
                else:
                    if track.pending_zone != observed:
                        track.pending_zone = observed
                        track.pending_count = 0
                        track.pending_frame = frame_index
                        track.pending_seconds = seconds
                    track.pending_count += 1
                    if track.pending_count >= self.confirm_frames:
                        old_zone = track.zone
                        track.zone = observed
                        track.pending_zone = None
                        track.pending_count = 0
                        if (old_zone == "Z_shelf") != (observed == "Z_shelf"):
                            events.append({
                                "type": "enter_cabinet" if observed == "Z_shelf" else "exit_cabinet",
                                "track_id": hand_id,
                                "from_zone": old_zone,
                                "to_zone": observed,
                                "frame_index": track.pending_frame,
                                "timestamp_s": round(track.pending_seconds, 6),
                                "confirmed_at_frame_index": frame_index,
                                "inferred_through_occlusion": False,
                            })
                track.box = box
                track.last_frame = frame_index
            observations.append({
                "track_id": hand_id, "identity_scope": "online_track_only",
                "bbox_xyxy": list(box),
                "anchor_xy": [round(anchor[0], 2), round(anchor[1], 2)],
                "anchor_type": "bbox_top_center", "zone": track.zone,
                "zone_label": ZONE_NAMES[track.zone],
                "detector_confidence": detection["detector_confidence"],
            })
        return observations, events


def predict_hands(model: YOLO, frame: np.ndarray, *, conf: float,
                  imgsz: int, device: str) -> list[dict]:
    result = model.predict(frame, conf=conf, iou=0.7, imgsz=imgsz,
                           device=device, verbose=False)[0]
    height, width = frame.shape[:2]
    detections = []
    for item in result.boxes:
        x1, y1, x2, y2 = [int(round(float(x))) for x in item.xyxy[0].tolist()]
        box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if box[2] > box[0] and box[3] > box[1]:
            detections.append({"bbox_xyxy": box,
                               "detector_confidence": round(float(item.conf.item()), 6)})
    # A high-overlap duplicate hand can otherwise create a spurious extra track.
    kept = []
    for item in sorted(detections, key=lambda entry: entry["detector_confidence"], reverse=True):
        if not any(box_iou(tuple(item["bbox_xyxy"]), tuple(other["bbox_xyxy"])) > 0.60
                   for other in kept):
            kept.append(item)
    return kept


def annotate_results(results: Path, video: Path, weights: Path, *,
                     conf: float = 0.25, imgsz: int = 640, device: str = "cpu",
                     margin_px: float = 12.0, confirm_frames: int = 2,
                     max_gap_frames: int = 6) -> dict:
    """Run the hand pass and atomically add hand evidence to existing results."""
    from common import roi_polygons

    started = time.perf_counter()
    if not 0 < conf < 1 or imgsz <= 0:
        raise ValueError("Hand confidence must be (0,1), imgsz must be positive")
    summary_path, frames_path = results / "summary.json", results / "frames.jsonl"
    if not summary_path.is_file() or not frames_path.is_file():
        raise FileNotFoundError(f"Incomplete perception results: {results}")
    if not video.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Missing video or hand model: {video}, {weights}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    records = [json.loads(line) for line in frames_path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not records or len(records) != int(summary["counts"]["frames"]):
        raise ValueError("Perception frame count does not match summary")
    if [row["frame_index"] for row in records] != sorted({row["frame_index"] for row in records}):
        raise ValueError("Perception frame indices must be unique and increasing")
    model = YOLO(str(weights))
    if {int(k): str(v) for k, v in model.names.items()} != {0: "hand"}:
        raise ValueError(f"Expected single-class hand detector, got {model.names}")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    polygons = roi_polygons(Path(summary["roi_polygon"]), width, height)
    tracker = HandMotionTracker(polygons, height, margin_px=margin_px,
                                confirm_frames=confirm_frames, max_gap_frames=max_gap_frames)
    counts = {"hand_detections": 0, "hand_entries": 0, "hand_exits": 0}
    current_index = -1
    try:
        for record in records:
            target = int(record["frame_index"])
            while current_index < target:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"Video ended before recorded frame {target}")
                current_index += 1
            if record["image_size"] != [width, height]:
                raise ValueError(f"Recorded frame size differs from video at {target}")
            detections = predict_hands(model, frame, conf=conf, imgsz=imgsz, device=device)
            hands, events = tracker.update(target, float(record["timestamp_s"]), detections)
            record["hands"] = hands
            record["hand_events"] = events
            record["hand_status"] = "detected" if hands else "none_detected"
            counts["hand_detections"] += len(hands)
            counts["hand_entries"] += sum(e["type"] == "enter_cabinet" for e in events)
            counts["hand_exits"] += sum(e["type"] == "exit_cabinet" for e in events)
    finally:
        capture.release()

    summary["counts"].update(counts)
    summary["hand_perception"] = {
        "weights": str(weights), "model_class": "hand", "input": "full source frame",
        "conf": conf, "imgsz": imgsz, "device": device,
        "anchor": "bbox_top_center", "zone_margin_px_at_720p": margin_px,
        "door_y_px_at_720p": 500, "confirm_frames": confirm_frames,
        "max_gap_source_frames": max_gap_frames,
        "tracking": "online box association; no offline physical-hand stitching",
        "event_scope": "hand entering/exiting cabinet polygon only; no take/put decision",
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    summary["scope"] = ("per-frame product, phone, and hand perception with provisional "
                        "hand zone transitions; no door, take/put, or checkout decision")
    frames_tmp = frames_path.with_name(frames_path.name + ".hand_tmp")
    text_path = results / "perception.txt"
    text_tmp = text_path.with_name(text_path.name + ".hand_tmp")
    summary_tmp = summary_path.with_name(summary_path.name + ".hand_tmp")
    with frames_tmp.open("w", encoding="utf-8") as jsonl, text_tmp.open("w", encoding="utf-8") as text:
        for record in records:
            jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            text.write(render_frame(record))
    summary_tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    frames_tmp.replace(frames_path)
    text_tmp.replace(text_path)
    summary_tmp.replace(summary_path)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="Defaults to summary.json video")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--zone-margin", type=float, default=12.0)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--max-gap-frames", type=int, default=6)
    args = parser.parse_args()
    results = args.results.resolve()
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    video = (args.video or Path(summary["video"])).resolve()
    counts = annotate_results(results, video, args.weights.resolve(), conf=args.conf,
                              imgsz=args.imgsz, device=args.device,
                              margin_px=args.zone_margin, confirm_frames=args.confirm_frames,
                              max_gap_frames=args.max_gap_frames)
    print(f"Hand perception added to {results}: {counts}", flush=True)


if __name__ == "__main__":
    main()
