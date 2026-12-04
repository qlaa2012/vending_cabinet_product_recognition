"""Targeted video-analysis adapter checks; no training or real model loading."""
from __future__ import annotations
import copy
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk
import video_analysis as runner
import video_analysis_gui as gui
from video_analysis_roi import AnalysisROIEditor


def main():
    checks = []
    def check(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    with tempfile.TemporaryDirectory(prefix="video_analysis_") as temp:
        base = Path(temp) / "\u89c6\u9891 & spaces"
        inputs = base / "videos"
        videos = []
        for folder in ("cabinet_A", "cabinet_B"):
            path = inputs / folder / "same_name.mp4"
            path.parent.mkdir(parents=True)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
            check(writer.isOpened(), "video writer " + folder)
            for _ in range(3):
                writer.write(np.full((48, 64, 3), 180, dtype=np.uint8))
            writer.release()
            videos.append(path.resolve())
        roi = base / "view.json"
        roi.write_text(json.dumps({"imageWidth": 64, "imageHeight": 48, "shapes": [
            {"label": "container", "points": [[0, 0], [30, 0], [30, 47], [0, 47]]}]}), encoding="utf-8")
        cfg = runner.load_configuration()
        asset = base / "model.pt"
        asset.write_bytes(b"test-only asset")
        cfg["assets"] = {k: str(asset) for k in cfg["assets"]}
        config = base / "config.json"
        cfg["asset_root"] = "."
        config.write_text(json.dumps(cfg), encoding="utf-8")
        request = {"config": str(config), "weights": str(asset), "device": "cpu", "roi_conf": 0.31,
                   "videos": [{"video": str(v), "roi": str(roi)} for v in videos]}
        check(runner.discover_videos(inputs) == videos, "recursive discovery with Unicode and spaces")
        calls = []
        def fake_analyze(video, roi_path, output, actual):
            calls.append((video, roi_path, output, actual))
            output.mkdir(parents=True)
            (output / "perception.txt").write_text("[0.000000s] frame=0\n[0.200000s] frame=1\n[0.400000s] frame=2\n", encoding="utf-8")
            (output / "summary.json").write_text(json.dumps({"finished": True, "frames_decoded": 3}), encoding="utf-8")
            rows = [{"frame_index": i, "timestamp_s": i / 5, "image_size": [64, 48], "observations": [], "hands": []} for i in range(3)]
            (output / "tracked_frames.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            actual["inference"]["roi_conf"] = 0.99
        batch = base / "batch"
        check(runner.run_batch(request, batch, fake_analyze) == 0, "batch success")
        manifest = json.loads((batch / "batch_manifest.json").read_text(encoding="utf-8"))
        check(len({v["output"] for v in manifest["videos"]}) == 2, "same-stem videos have distinct outputs")
        check(all(v["status"] == "completed" and v["frames"] == 3 for v in manifest["videos"]), "completion checks per video")
        check(manifest["effective_inference"]["roi_conf"] == 0.31, "configuration copied per video")
        check(all(c[3]["strategy"]["session_complete"] is False for c in calls), "no complete-transaction assertion")
        check(all(c[3]["inference"]["device"] == "cpu" for c in calls), "CPU override reaches full stack")
        check(all(c[3]["assets"]["roi_weights"] == str(asset) for c in calls), "selected weights reach full stack")
        from video_analysis_render import object_annotations, overlay_frame, render_analysis
        check(all(Path(v["annotated_video"]).is_file() and v["render_status"] == "completed" for v in manifest["videos"]), "batch automatically writes both videos")
        reports = [json.loads(Path(v["render_report"]).read_text(encoding="utf-8")) for v in manifest["videos"]]
        check(all(r["frames"] == 3 and r["output_fps"] == 5 and r["image_size"] == [64, 48] and r["encoded_video_verified"] for r in reports), "encoded frame count FPS and geometry verified")
        example = {"frame_index": 0, "timestamp_s": 0.0, "observations": [
            {"class": "product", "bbox_xyxy": [5, 10, 20, 35], "sku_raw_top1": "REJECTED_SKU", "sku_top1": None},
            {"class": "product", "bbox_xyxy": [25, 10, 40, 35], "sku_top1": "ACCEPTED_SKU"},
            {"class": "phone", "bbox_xyxy": [45, 10, 60, 35]}], "hands": []}
        labels = str(object_annotations(example))
        check("REJECTED_SKU" not in labels and "ACCEPTED_SKU" in labels and "unknown" in labels, "overlay displays only accepted SKU top1")
        canvas = np.zeros((120, 200, 3), dtype=np.uint8)
        drawn = overlay_frame(canvas, example, [np.array([[0, 0], [199, 0], [199, 60]], dtype=np.int32)])
        check(np.any(drawn != canvas) and not np.any(canvas), "draws overlays without mutating source frame")
        def reject_render(records, name):
            folder = base / name
            folder.mkdir()
            (folder / "summary.json").write_text(json.dumps({"finished": True, "frames_decoded": 3}), encoding="utf-8")
            (folder / "tracked_frames.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
            try:
                render_analysis(videos[0], roi, folder)
            except (ValueError, RuntimeError):
                check(not (folder / "annotated.mp4").exists() and not (folder / "annotated.partial.mp4").exists(), name + " rejected and partial cleaned")
            else:
                raise AssertionError(name)
        clean_rows = [{"frame_index": i, "timestamp_s": i / 5, "image_size": [64, 48], "observations": [], "hands": []} for i in range(3)]
        reject_render(clean_rows[:2], "missing_frame")
        invalid_rows = copy.deepcopy(clean_rows)
        invalid_rows[1]["timestamp_s"] = 1.2
        reject_render(invalid_rows, "wrong_source_timestamp")
        invalid_rows = copy.deepcopy(clean_rows)
        invalid_rows[1]["observations"] = [{"bbox_xyxy": [5, 10, 20, 35], "roi_capture_frame_index": 0, "roi_capture_timestamp_s": 0.0}]
        reject_render(invalid_rows, "wrong_roi_capture_time")
        reject_render(clean_rows + [clean_rows[-1]], "extra_frame")
        def broken_renderer(*args):
            raise RuntimeError("intentional encoder failure")
        check(runner.run_batch(request, base / "render_failed", fake_analyze, broken_renderer) == 1, "render failure reported to caller")
        render_failed = json.loads((base / "render_failed/batch_manifest.json").read_text(encoding="utf-8"))
        check(all(v["status"] == "render_failed" and v["text_status"] == "completed" and Path(v["text"]).is_file() for v in render_failed["videos"]), "render failure preserves completed text")
        def must_reject(req, text):
            try:
                runner.prepare_request(req)
            except (ValueError, FileNotFoundError):
                checks.append(text)
            else:
                raise AssertionError(text)
        invalid = copy.deepcopy(request)
        invalid["videos"][0].pop("roi")
        must_reject(invalid, "missing per-video ROI rejected")
        invalid = copy.deepcopy(request)
        invalid["roi_conf"] = float("nan")
        must_reject(invalid, "NaN confidence rejected")
        invalid = copy.deepcopy(request)
        invalid["frame_batch"] = 1.5
        must_reject(invalid, "fractional batch rejected")
        invalid = copy.deepcopy(request)
        invalid["videos"].append(invalid["videos"][0])
        must_reject(invalid, "duplicate video rejected")
        wrong = base / "wrong_roi.json"
        data = json.loads(roi.read_text())
        data["imageWidth"] = 128
        wrong.write_text(json.dumps(data), encoding="utf-8")
        invalid = copy.deepcopy(request)
        invalid["videos"][0]["roi"] = str(wrong)
        must_reject(invalid, "ROI aspect mismatch rejected")
        try:
            runner.run_batch(request, batch, fake_analyze)
        except FileExistsError:
            checks.append("existing results protected")
        else:
            raise AssertionError("existing results protected")
        def fail_first(video, roi_path, output, actual):
            if video == videos[0]:
                raise RuntimeError("intentional test failure")
            fake_analyze(video, roi_path, output, actual)
        check(runner.run_batch(request, base / "failed_batch", fail_first) == 1, "partial batch returns failure")
        partial = json.loads((base / "failed_batch/batch_manifest.json").read_text(encoding="utf-8"))
        check([v["status"] for v in partial["videos"]] == ["failed", "completed"], "failure isolated to one video")
        root = tk.Tk()
        root.withdraw()
        saved_roi = []
        try:
            app = SimpleNamespace(running=False, roi_dir=base, dirty=False)
            with mock.patch.object(gui, "SETTINGS", base / "settings.json"):
                panel = gui.VideoAnalysisPanel(ttk.Frame(root), app)
                panel.values["input_dir"].set(str(inputs))
                panel.values["output_dir"].set(str(base / "gui_outputs"))
                panel.values["weights"].set(str(asset))
                panel.refresh_videos()
                check(len(panel.tree.get_children()) == 2, "GUI video discovery")
                panel.tree.selection_set(tuple(panel.video_paths))
                panel.values["roi"].set(str(roi))
                panel.assign_roi()
                check(len(panel.assignments) == 2, "GUI assigns ROI to selected group")
                panel.last_batch = batch
                panel.tree.selection_set(next(iter(panel.video_paths)))
                with mock.patch.object(gui.os, "startfile", create=True) as opener:
                    panel.open_video()
                    check(opener.call_args.args[0] == manifest["videos"][0]["annotated_video"], "GUI opens selected annotated video")
                panel.last_batch = base / "render_failed"
                with mock.patch.object(gui.os, "startfile", create=True) as opener:
                    panel.open_text()
                    check(opener.call_args.args[0] == render_failed["videos"][0]["text"], "GUI opens text when video encoding failed")
                editor = AnalysisROIEditor(panel, videos[0], roi, saved_roi.append)
                root.update_idletasks()
                check(round(editor.position.get()) == 1, "ROI editor selects middle frame")
                check(len(editor.points) == 4, "ROI editor loads existing polygon")
                editor.destroy()
                with mock.patch("video_analysis_gui.threading.Thread") as thread:
                    panel.start()
                    check(thread.called and panel.running, "GUI launches background job")
                    command = thread.call_args.kwargs["args"][0]
                    actual_request = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
                    check(command[:3] == [sys.executable, "-B", "-u"], "same interpreter and unbuffered logs")
                    check(actual_request["weights"] == str(asset), "GUI preserves chosen weights")
                    check(all(v["roi"] == str(roi) for v in actual_request["videos"]), "GUI forwards explicit ROI")
                panel.running = False
                panel.cancel_requested.clear()
                panel.worker([sys.executable, "-u", "-c", "print('adapter-smoke')"])
                messages = []
                while not panel.events.empty():
                    messages.append(panel.events.get_nowait())
                check(("log", "adapter-smoke") in messages and ("done", 0) in messages, "worker forwards logs and exit status")
                panel.cancel_requested.set()
                panel.worker([sys.executable, "-u", "-c", "import time;time.sleep(30)"])
                check(panel.process.poll() is not None, "cancel-before-process-start stops child")
                panel.running = False
                panel.cancel_requested.clear()
                panel.process = None
        finally:
            root.destroy()
    print(json.dumps({"checks_passed": len(checks), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
