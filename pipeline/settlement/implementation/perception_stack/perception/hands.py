"""Hand-only detector and short-term region transitions, independent of SKU inference."""
from __future__ import annotations
import math
from dataclasses import dataclass
import cv2
import numpy as np
from ultralytics import YOLO
ZONE_NAMES={'Z_shelf':'柜内','Z_trans':'临界区','Z_out':'柜外'}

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
    last_seconds: float = 0.0
    last_stable_seconds: float = 0.0

class HandMotionTracker:
    def __init__(self, polygons: list[np.ndarray], image_height: int,
                 *, margin_px: float = 12.0, confirm_frames: int = 2,
                 max_gap_frames: int = 6, door_fraction: float = 0.694444,
                 confirm_seconds: float = 0.04, max_gap_seconds: float = 0.35,
                 transition_max_gap_seconds: float = 0.15):
        if confirm_frames < 1 or max_gap_frames < 0:
            raise ValueError("confirm_frames must be positive and max_gap_frames nonnegative")
        if confirm_seconds < 0 or max_gap_seconds <= 0 or transition_max_gap_seconds <= 0:
            raise ValueError('Hand tracking times must be nonnegative/positive')
        self.confirm_seconds = confirm_seconds
        self.max_gap_seconds = max_gap_seconds
        self.transition_max_gap_seconds = transition_max_gap_seconds
        self._last_seconds = -1.0
        self.polygons = polygons
        self.margin = margin_px * image_height / 720.0
        self.door_y = door_fraction * image_height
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
        if not math.isfinite(seconds) or seconds <= self._last_seconds:
            raise ValueError('Hand tracking requires increasing source timestamps')
        self._last_seconds = seconds
        self.tracks = {key: track for key, track in self.tracks.items()
                       if seconds - track.last_seconds <= self.max_gap_seconds}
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
                track = HandTrack(hand_id, box, frame_index, initial, last_seconds=seconds, last_stable_seconds=seconds)
                self.tracks[hand_id] = track
            else:
                track = self.tracks[hand_id]
                observed = zone_of(anchor, self.polygons, self.door_y,
                                   track.zone, self.margin)
                if observed == track.zone:
                    track.pending_zone = None
                    track.pending_count = 0
                    track.last_stable_seconds = seconds
                else:
                    if track.pending_zone != observed or seconds - track.last_seconds > self.transition_max_gap_seconds:
                        track.pending_zone = observed
                        track.pending_count = 0
                        track.pending_frame = frame_index
                        track.pending_seconds = seconds
                    track.pending_count += 1
                    if track.pending_count >= self.confirm_frames and seconds-track.pending_seconds >= self.confirm_seconds-1e-9:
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
                                "confirmed_at_timestamp_s": seconds,
                                "event_window_s": [track.last_stable_seconds, track.pending_seconds],
                                "event_time_is_point_estimate": False,
                                "inferred_through_occlusion": seconds - track.last_seconds > self.transition_max_gap_seconds,
                                "source": "observed_hand_region_transition",
                                "identity_scope": "short_online_track",
                            })
                track.box = box
                track.last_frame = frame_index
                track.last_seconds = seconds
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
