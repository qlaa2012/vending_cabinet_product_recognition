"""Read and export exact source frames with saved predictions; never run models."""
from __future__ import annotations
import json
import math
import sys
from pathlib import Path
import cv2
from video_analysis import STACK, absolute, write_json
from video_analysis_render import overlay_frame
from common import write_jpeg


class PredictionFrames:
    """Keep JSONL offsets, not decoded images, in memory. Reject frame drift."""
    def __init__(self, result_dir, video=None, roi=None):
        self.result_dir = absolute(result_dir)
        summary = json.loads((self.result_dir / "summary.json").read_text(encoding="utf-8-sig"))
        if not summary.get("finished") or summary.get("frame_step", 1) != 1:
            raise ValueError("Requires a completed every-frame perception result")
        self.video = absolute(video or summary["video"])
        self.roi = absolute(roi or summary["roi_polygon"])
        self.records_path = self.result_dir / "tracked_frames.jsonl"
        self.offsets, self.timestamps = [], []
        with self.records_path.open("rb") as stream:
            while True:
                position = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line.decode("utf-8-sig"))
                index = len(self.offsets)
                seconds = float(row["timestamp_s"])
                if row.get("frame_index") != index or not math.isfinite(seconds) or seconds < 0 or (index and seconds <= self.timestamps[-1]):
                    raise ValueError(f"Invalid perception frame/time at {index}")
                for obj in row.get("observations", []):
                    crop_time = float(obj.get("roi_capture_timestamp_s", seconds))
                    if obj.get("roi_capture_frame_index", index) != index or not math.isfinite(crop_time) or abs(crop_time - seconds) > 1e-6:
                        raise ValueError(f"ROI capture frame/time mismatch at {index}")
                self.offsets.append(position)
                self.timestamps.append(seconds)
        self.count = len(self.offsets)
        if not self.count or self.count != summary.get("frames_decoded"):
            raise ValueError("Perception frame count differs from completed summary")
        import hashlib
        if summary.get("roi_sha256") and hashlib.sha256(self.roi.read_bytes()).hexdigest() != summary["roi_sha256"]:
            raise ValueError("ROI changed after inference; select its original file")
        self.capture = cv2.VideoCapture(str(self.video))
        try:
            if not self.capture.isOpened():
                raise RuntimeError(f"Cannot open source video: {self.video}")
            self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.fps = float(self.capture.get(cv2.CAP_PROP_FPS))
            if not math.isfinite(self.fps) or self.fps <= 0 or self.width <= 0 or self.height <= 0:
                raise ValueError("Invalid source video geometry/FPS")
            if summary.get("image_size", [self.width, self.height]) != [self.width, self.height] or abs(summary.get("source_fps", self.fps) - self.fps) > 0.01:
                raise ValueError("Source metadata differs from completed analysis")
            if str(STACK) not in sys.path:
                sys.path.insert(0, str(STACK))
            from perception.io import roi_polygons
            self.polygons = roi_polygons(self.roi, self.width, self.height)
        except BaseException:
            self.close()
            raise
        self.next_frame = 0

    def row(self, index):
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.count:
            raise ValueError(f"Frame must be in [0, {self.count - 1}]")
        with self.records_path.open("rb") as stream:
            stream.seek(self.offsets[index])
            row = json.loads(stream.readline().decode("utf-8-sig"))
        if row.get("frame_index") != index or abs(float(row["timestamp_s"]) - self.timestamps[index]) > 1e-6:
            raise ValueError("Perception file changed while reviewing; reopen it")
        return row

    def read(self, index):
        row = self.row(index)
        if self.next_frame != index:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index) or abs(self.capture.get(cv2.CAP_PROP_POS_FRAMES) - index) > 0.5:
                raise RuntimeError(f"Cannot seek exactly to source frame {index}")
        ok, frame = self.capture.read()
        self.next_frame = index + 1 if ok else -1
        if not ok or frame.shape[:2] != (self.height, self.width) or abs(self.capture.get(cv2.CAP_PROP_POS_FRAMES) - (index + 1)) > 0.5:
            raise RuntimeError(f"Cannot read exact source frame {index}; no neighbouring frame substituted")
        pts = float(self.capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
        previous = self.timestamps[index - 1] if index else -1.0
        valid = math.isfinite(pts) and pts >= 0 and pts > previous and (index == 0 or pts > 0)
        seconds = pts if valid else max(index / self.fps, previous + 1 / self.fps)
        if abs(seconds - row["timestamp_s"]) > 0.001 or row.get("image_size", [self.width, self.height]) != [self.width, self.height]:
            raise ValueError(f"Source/perception timestamp or geometry mismatch at frame {index}")
        return frame, row

    def close(self):
        self.capture.release()


def export_frames(result_dir, output, *, video=None, roi=None, start=0, end=None, step=1,
                  content="boxed", cancel=None, progress=None):
    """Export inclusive [start,end] by source-frame stride; retain partial manifest."""
    if content not in {"boxed", "original", "both"}:
        raise ValueError("content must be boxed, original or both")
    source = PredictionFrames(result_dir, video, roi)
    output = absolute(output)
    try:
        end = source.count - 1 if end is None else end
        if any(isinstance(n, bool) or not isinstance(n, int) for n in (start, end, step)) or step < 1 or not 0 <= start <= end < source.count:
            raise ValueError(f"Invalid frame range/stride; available 0..{source.count - 1}")
        if output.exists():
            raise FileExistsError(f"Use a new export directory: {output}")
        output.mkdir(parents=True, exist_ok=False)
        manifest_path = output / "frame_manifest.json"
        manifest = {"schema_version": 1, "status": "running", "source_video": str(source.video),
                    "result_dir": str(source.result_dir), "roi": str(source.roi), "timestamp_basis": "source_frame_capture",
                    "start": start, "end_inclusive": end, "step": step, "content": content,
                    "requested_frames": len(range(start, end + 1, step)), "exported_frames": 0,
                    "records": "frames.jsonl", "image_size": [source.width, source.height]}
        write_json(manifest_path, manifest)
        try:
            with (output / "frames.jsonl").open("w", encoding="utf-8") as records:
                for index in range(start, end + 1, step):
                    if cancel is not None and cancel.is_set():
                        manifest["status"] = "cancelled"
                        break
                    frame, row = source.read(index)
                    name = f"f{index:08d}_t{round(row['timestamp_s'] * 1000):010d}ms"
                    files = {}
                    if content in {"original", "both"}:
                        path = output / (name + "_original.jpg")
                        write_jpeg(path, frame)
                        files["original"] = path.name
                    if content in {"boxed", "both"}:
                        path = output / (name + "_boxed.jpg")
                        write_jpeg(path, overlay_frame(frame, row, source.polygons))
                        files["boxed"] = path.name
                    records.write(json.dumps({"frame_index": index, "timestamp_s": row["timestamp_s"],
                                              "images": files, "prediction": row}, ensure_ascii=False, allow_nan=False) + "\n")
                    manifest["exported_frames"] += 1
                    if manifest["exported_frames"] % 50 == 0:
                        records.flush()
                        write_json(manifest_path, manifest)
                    if progress is not None:
                        progress(manifest["exported_frames"], manifest["requested_frames"])
                else:
                    manifest["status"] = "completed"
        except BaseException as exc:
            manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            write_json(manifest_path, manifest)
        return manifest
    finally:
        source.close()
