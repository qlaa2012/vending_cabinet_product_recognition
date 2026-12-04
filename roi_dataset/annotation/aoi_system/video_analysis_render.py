"""Render saved perception results on source frames without loading any models.

The JSONL frame index is the join key. Source/crop timestamps are checked before
encoding. Output is a silent, constant-FPS MP4 at the source nominal frame rate;
source PTS remain in the on-screen labels and the original perception text.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
GREEN = (70, 220, 80)
ORANGE = (255, 165, 40)
BLUE = (80, 165, 255)
GREY = (165, 165, 165)
YELLOW = (255, 215, 50)
HAND_COLORS = {"Z_shelf": (70, 220, 180), "Z_trans": (255, 100, 220), "Z_out": (100, 205, 255)}


@lru_cache(maxsize=8)
def font_at(size):
    for candidate in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf",
                      "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
                      "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size), True
    return ImageFont.load_default(), False


def object_annotations(row):
    """Return RGB annotations; rejected raw SKU guesses must never be displayed."""
    items = []
    for obj in row.get("observations", []):
        phone = obj.get("class") == "phone"
        filtered = obj.get("sku_status") == "cabinet_filtered"
        sku = None if phone or filtered else obj.get("sku_top1")
        identity = obj.get("instance_id") or ("T" + str(obj["track_id"]) if obj.get("track_id") is not None else "untracked")
        shape = "Phone" if phone else obj.get("detector_shape", "product")
        where = "inside" if obj.get("region") == "cabinet_zone" else "outside"
        if obj.get("near_region_boundary"):
            where += "/boundary"
        lines = [f"{identity} {shape} {obj.get('detector_confidence', 0):.2f} {where}"]
        if not phone:
            label = f"SKU: {sku}" if sku else ("SKU: cabinet filtered" if filtered else "SKU: unknown")
            if sku and obj.get("matched_sku_name"):
                label += " " + str(obj["matched_sku_name"])
            lines.append(label)
        motion = obj.get('visual_motion', {})
        activity = obj.get('motion_activity', {})
        if motion:
            score = motion.get('score')
            value = 'unknown' if score is None else f'{score:.2f}'
            lines.append(f"motion={value} {activity.get('state', motion.get('status', 'unknown'))} w={obj.get('candidate_evidence_weight', 1.):.2f}")
        color = BLUE if phone else GREY if filtered else GREEN if sku else ORANGE
        items.append((obj["bbox_xyxy"], color, lines, None))
    for hand in row.get("hands", []):
        zone = hand.get("zone", "unknown")
        label = f"H{hand.get('track_id', '?')} {hand.get('zone_label') or zone} {hand.get('detector_confidence', 0):.2f}"
        items.append((hand["bbox_xyxy"], HAND_COLORS.get(zone, BLUE), [label], hand.get("anchor_xy")))
    return items


def overlay_frame(frame, row, polygons):
    """Draw only this frame's observations; never interpolate or carry boxes."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    thickness = max(1, round(height / 360))
    size = max(12, round(height / 44))
    pending = []
    cv2.polylines(canvas, polygons, True, YELLOW[::-1], thickness, cv2.LINE_AA)
    for box, color, lines, anchor in object_annotations(row):
        if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
            raise ValueError("Invalid detection coordinates")
        x1, y1, x2, y2 = [round(float(v)) for v in box]
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Detection box has no visible area")
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color[::-1], thickness, cv2.LINE_AA)
        if anchor is not None:
            cv2.circle(canvas, tuple(int(round(v)) for v in anchor), max(2, thickness * 2), color[::-1], -1)
        label_height = len(lines) * (size + 5) + 6
        label_y = y1 - label_height if y1 >= label_height else y2 + 2
        pending.append((x1, max(0, min(label_y, height - label_height)), lines, color))
    image = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font, unicode_font = font_at(size)
    occupied = []
    def label(x, y, lines, color, avoid_overlap=True):
        lines = [str(t) if unicode_font else str(t).encode("ascii", "replace").decode("ascii") for t in lines]
        text = "\n".join(lines)
        bounds = draw.multiline_textbbox((0, 0), text, font=font, spacing=3)
        w, h = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
        x, y = max(0, min(x, width - w)), max(0, min(y, height - h))
        original_x, original_y = x, y
        def clear(px, py):
            return all(px + w + 3 <= a or px >= c + 3 or py + h + 3 <= b or py >= d + 3 for a, b, c, d in occupied)
        if avoid_overlap and not clear(x, y):
            candidates = {(max(0, min(px, width - w)), max(0, min(py, height - h)))
                          for px in (x, x + w + 8, x - w - 8)
                          for py in range(0, max(1, height - h + 1), size + 6)}
            for px, py in sorted(candidates, key=lambda p: abs(p[0] - x) + abs(p[1] - y)):
                if clear(px, py):
                    x, y = px, py
                    break
        if abs(x - original_x) + abs(y - original_y) > size:
            draw.line((original_x, original_y, x + min(w // 2, 20), y + h // 2), fill=color, width=1)
        occupied.append((x, y, x + w, y + h))
        draw.rectangle((x, y, min(width - 1, x + w), min(height - 1, y + h)), fill=(22, 24, 30))
        draw.multiline_text((x + 4 - bounds[0], y + 3 - bounds[1]), text, fill=color, font=font, spacing=3)
    events = [str(e.get("type") or e.get("event") or e.get("action") or "hand event") + " H" + str(e.get("track_id", "?"))
              for e in row.get("hand_events", [])]
    label(6, 6, [f"t={row['timestamp_s']:.3f}s  frame={row['frame_index']}  products={sum(o.get('class') == 'product' for o in row.get('observations', []))}  hands={len(row.get('hands', []))}"] + events, (255, 255, 255), False)
    for args in pending:
        label(*args)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def read_records(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid perception JSONL line {line_number}") from exc


def render_analysis(video, roi_path, result_dir, output=None):
    """Validate and render every source frame, then verify the encoded result."""
    from video_analysis import STACK, write_json
    if str(STACK) not in sys.path:
        sys.path.insert(0, str(STACK))
    from perception.io import roi_polygons
    video, roi_path, result_dir = Path(video).resolve(), Path(roi_path).resolve(), Path(result_dir).resolve()
    output = Path(output).resolve() if output else result_dir / "annotated.mp4"
    report_path = output.with_suffix(".render.json")
    partial = output.with_name(output.stem + ".partial.mp4")
    if output.suffix.lower() != ".mp4" or any(p.exists() for p in (output, report_path, partial)):
        raise FileExistsError(f"Use a new MP4 output path: {output}")
    summary = json.loads((result_dir / "summary.json").read_text(encoding="utf-8-sig"))
    if not summary.get("finished") or summary.get("frames_decoded", 0) <= 0 or summary.get("frame_step", 1) != 1:
        raise ValueError("Rendering requires complete, every-frame perception output")
    if summary.get("video") and Path(summary["video"]).resolve() != video:
        raise ValueError("Source video differs from perception summary")
    if summary.get("roi_sha256") and hashlib.sha256(roi_path.read_bytes()).hexdigest() != summary["roi_sha256"]:
        raise ValueError("ROI was changed after inference; use the original ROI")
    capture, writer = cv2.VideoCapture(str(video)), None
    records = read_records(result_dir / "tracked_frames.jsonl")
    count, previous, fallback_count = 0, -1.0, 0
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot decode source video: {video}")
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid source video geometry/FPS")
        if summary.get("image_size", [width, height]) != [width, height] or abs(summary.get("source_fps", fps) - fps) > 0.01:
            raise ValueError("Source video metadata differs from perception summary")
        polygons = roi_polygons(roi_path, width, height)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not open mp4v video encoder")
        print(f"[render] {output.name}: source frame alignment, {width}x{height}, {fps:.3f} FPS", flush=True)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            row = next(records, None)
            if row is None or row.get("frame_index") != count:
                raise ValueError(f"Missing/out-of-order perception at source frame {count}")
            pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            valid = math.isfinite(pts) and pts >= 0 and pts > previous and (count == 0 or pts > 0)
            seconds = pts if valid else max(count / fps, previous + 1 / fps)
            fallback_count += int(not valid)
            previous = seconds
            timestamp = float(row["timestamp_s"])
            if not math.isfinite(timestamp) or abs(timestamp - seconds) > 0.001:
                raise ValueError(f"Perception/source timestamp mismatch at frame {count}")
            if row.get("image_size", [width, height]) != [width, height]:
                raise ValueError(f"Perception image size mismatch at frame {count}")
            for obj in row.get("observations", []):
                crop_time = float(obj.get("roi_capture_timestamp_s", timestamp))
                if obj.get("roi_capture_frame_index", count) != count or not math.isfinite(crop_time) or abs(crop_time - timestamp) > 0.000001:
                    raise ValueError(f"ROI capture timestamp/frame mismatch at frame {count}")
            writer.write(overlay_frame(frame, row, polygons))
            count += 1
            if count % 100 == 0:
                print(f"[render] {count}/{summary['frames_decoded']} frames", flush=True)
        if next(records, None) is not None or count != summary["frames_decoded"] or count == 0:
            raise ValueError("Source, perception and completed summary frame counts differ")
        writer.release()
        writer = None
        verification = cv2.VideoCapture(str(partial))
        encoded_count = 0
        try:
            encoded_fps = float(verification.get(cv2.CAP_PROP_FPS))
            while True:
                ok, decoded = verification.read()
                if not ok:
                    break
                if decoded.shape[:2] != (height, width):
                    raise RuntimeError("Encoded video changed source geometry")
                encoded_count += 1
        finally:
            verification.release()
        if encoded_count != count or abs(encoded_fps - fps) > 0.01:
            raise RuntimeError("Encoded video frame count/FPS verification failed")
        report = {"schema_version": 1, "finished": True, "source_video": str(video), "roi": str(roi_path),
                  "perception": str(result_dir / "tracked_frames.jsonl"), "video": str(output),
                  "frames": count, "image_size": [width, height], "output_fps": fps, "codec": "mp4v",
                  "audio": "not_included", "timestamp_basis": "source_frame_capture", "join_key": "frame_index",
                  "timestamp_tolerance_seconds": 0.001, "source_pts_fallback_frames": fallback_count,
                  "playback_timing": "constant_source_nominal_fps_original_pts_shown_in_overlay",
                  "alignment_verified": True, "encoded_video_verified": True,
                  "colors": {"accepted_product": "green", "unknown_product": "orange", "phone": "blue",
                             "cabinet_filtered": "grey", "cabinet_boundary": "yellow", "hands": "zone_color"}}
        write_json(report_path, report)
        try:
            partial.replace(output)
        except BaseException:
            report_path.unlink(missing_ok=True)
            raise
        print(f"[video] {output} ({count} frames, silent MP4)", flush=True)
        return report
    finally:
        capture.release()
        records.close()
        if writer is not None:
            writer.release()
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True, help="Existing completed perception output directory")
    parser.add_argument("--output", type=Path, help="New MP4 path; defaults to result-dir/annotated.mp4")
    args = parser.parse_args()
    summary = json.loads((args.result_dir / "summary.json").read_text(encoding="utf-8-sig"))
    render_analysis(summary["video"], summary["roi_polygon"], args.result_dir, args.output)


if __name__ == "__main__":
    main()
