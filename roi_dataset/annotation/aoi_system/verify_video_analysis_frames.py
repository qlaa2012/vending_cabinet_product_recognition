"""Small synthetic checks for prediction frame review/export; no models required."""
from __future__ import annotations
import copy
import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
from video_analysis_frames import PredictionFrames, export_frames
from video_analysis_review import AnalysisFrameReview
import video_analysis_gui as gui


def main():
    checks = []
    def check(condition, name):
        assert condition, name
        checks.append(name)
    with tempfile.TemporaryDirectory(prefix="prediction_frames_") as temp:
        base = Path(temp) / "\u9010\u5e27 & spaces"
        result = base / "result"
        result.mkdir(parents=True)
        video, roi = base / "source.mp4", base / "roi.json"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (160, 120))
        check(writer.isOpened(), "create source video in Unicode path")
        for index in range(6):
            writer.write(np.full((120, 160, 3), 30 + 30 * index, dtype=np.uint8))
        writer.release()
        roi.write_text(json.dumps({"imageWidth": 160, "imageHeight": 120, "shapes": [
            {"label": "container", "points": [[0, 0], [80, 0], [80, 119], [0, 119]]}]}), encoding="utf-8")
        rows = []
        capture = cv2.VideoCapture(str(video))
        previous = -1.0
        originals = []
        for index in range(6):
            ok, frame = capture.read()
            assert ok
            originals.append(frame)
            pts = float(capture.get(cv2.CAP_PROP_POS_MSEC)) / 1000
            seconds = pts if np.isfinite(pts) and pts >= 0 and pts > previous and (index == 0 or pts > 0) else max(index / 5, previous + 1 / 5)
            previous = seconds
            rows.append({"frame_index": index, "timestamp_s": seconds, "image_size": [160, 120],
                         "observations": [{"class": "product", "bbox_xyxy": [85, 55, 125, 105], "detector_shape": "Cuboid",
                                           "detector_confidence": 0.9, "sku_top1": "sku_test", "instance_id": "P0001",
                                           "roi_capture_frame_index": index, "roi_capture_timestamp_s": seconds}], "hands": []})
        capture.release()
        summary = {"finished": True, "frames_decoded": 6, "video": str(video), "roi_polygon": str(roi),
                   "image_size": [160, 120], "source_fps": 5, "frame_step": 1}
        (result / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        records_path = result / "tracked_frames.jsonl"
        def write_rows(values):
            records_path.write_text("\n".join(json.dumps(r) for r in values), encoding="utf-8")
        write_rows(rows)
        source = PredictionFrames(result)
        try:
            for index in (0, 1, 5, 2, 1, 0, 4):
                frame, row = source.read(index)
                check(np.array_equal(frame, originals[index]) and row["frame_index"] == index, "exact seek/step frame " + str(index))
            try:
                source.read(6)
            except ValueError:
                check(True, "out of range frame rejected")
            else:
                raise AssertionError("out of range accepted")
        finally:
            source.close()
        report = export_frames(result, base / "both", start=1, end=5, step=2, content="both")
        exported = [json.loads(line) for line in (base / "both/frames.jsonl").read_text(encoding="utf-8").splitlines()]
        check(report["status"] == "completed" and report["exported_frames"] == 3, "range and stride export counts")
        check([r["frame_index"] for r in exported] == [1, 3, 5] and [r["timestamp_s"] for r in exported] == [rows[i]["timestamp_s"] for i in (1, 3, 5)], "export indices and source timestamps preserved")
        check(len(list((base / "both").glob("*.jpg"))) == 6, "both mode exports original and boxed images")
        first = exported[0]
        raw = cv2.imdecode(np.fromfile(str(base / "both" / first["images"]["original"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        boxed = cv2.imdecode(np.fromfile(str(base / "both" / first["images"]["boxed"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        check(raw.shape == boxed.shape == (120, 160, 3) and np.mean(abs(raw.astype(float) - boxed)) > 2, "export preserves resolution with visible predictions")
        check("f00000001_t0000000200ms" in first["images"]["original"] and first["prediction"] == rows[1], "image names and sidecar trace exact prediction")
        try:
            export_frames(result, base / "both")
        except FileExistsError:
            check(True, "existing export protected")
        else:
            raise AssertionError("existing export overwritten")
        cancelled = threading.Event()
        cancelled.set()
        partial = export_frames(result, base / "cancelled", cancel=cancelled)
        check(partial["status"] == "cancelled" and partial["exported_frames"] == 0, "cancelled export retains explicit manifest")
        invalid = copy.deepcopy(rows)
        invalid[1]["observations"][0]["roi_capture_frame_index"] = 0
        write_rows(invalid)
        try:
            PredictionFrames(result)
        except ValueError:
            check(True, "ROI frame mismatch rejected before viewing")
        else:
            raise AssertionError("ROI mismatch accepted")
        write_rows(rows[:-1])
        try:
            PredictionFrames(result)
        except ValueError:
            check(True, "incomplete frame sequence rejected")
        else:
            raise AssertionError("incomplete sequence accepted")
        write_rows(rows)
        root = tk.Tk()
        root.withdraw()
        viewer = None
        try:
            viewer = AnalysisFrameReview(root, result)
            root.update_idletasks()
            check(viewer.index == 0 and viewer.prediction["frame_index"] == 0, "viewer opens first prediction")
            viewer.step(1)
            check(viewer.index == 1 and np.array_equal(viewer.frame, originals[1]), "viewer advances exactly one frame")
            viewer.step(-1)
            check(viewer.index == 0, "viewer moves back exactly one frame")
            viewer.jump_index.set("4")
            viewer.jump()
            check(viewer.index == 4 and "sku_test" in viewer.details.get("1.0", "end"), "frame jump and synchronized prediction details")
            viewer.show_boxes.set(False)
            viewer.redraw()
            check(np.array_equal(viewer.display_frame, originals[4]), "viewer toggles to original pixels")
            viewer.output_root.set(str(base / "gui_export"))
            viewer.content.set("原图+带框图")
            viewer.start_export(current=True)
            deadline = time.monotonic() + 12
            while viewer.exporting and time.monotonic() < deadline:
                root.update()
                time.sleep(0.02)
            check(not viewer.exporting, "background GUI export finishes")
            actual = json.loads((viewer.last_export / "frame_manifest.json").read_text(encoding="utf-8"))
            check(actual["status"] == "completed" and actual["start"] == 4 and actual["end_inclusive"] == 4 and actual["exported_frames"] == 1, "save current frame honors current position")
            viewer.close()
            check(not viewer.winfo_exists(), "viewer closes and releases resources")
            viewer = None
            with mock.patch.object(gui, "SETTINGS", base / "settings.json"):
                panel = gui.VideoAnalysisPanel(ttk.Frame(root), SimpleNamespace(running=False, roi_dir=base))
                panel.last_batch = base / "batch"
                panel.last_batch.mkdir()
                item = {"video": str(video), "roi": str(roi), "output": str(result), "status": "render_failed", "text_status": "completed"}
                (panel.last_batch / "batch_manifest.json").write_text(json.dumps({"videos": [item]}), encoding="utf-8")
                panel.tree.delete(*panel.tree.get_children())
                panel.video_paths = {"0": video}
                panel.tree.insert("", "end", iid="0", values=(video.name, roi.name, ""))
                panel.tree.selection_set("0")
                with mock.patch("video_analysis_review.AnalysisFrameReview") as opener:
                    panel.open_frame_review()
                    check(opener.call_args.args[1] == result and opener.call_args.kwargs["video"] == str(video), "tab opens matching source result even if video encoding failed")
                with mock.patch.object(gui.filedialog, "askdirectory", return_value=str(result)), mock.patch("video_analysis_review.AnalysisFrameReview") as opener:
                    panel.open_frame_review(True)
                    check(opener.called and opener.call_args.args[1] == result, "historical results reopen without inference")
        finally:
            if viewer is not None and viewer.winfo_exists():
                viewer.destroy()
            root.destroy()
    print(json.dumps({"checks_passed": len(checks), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
