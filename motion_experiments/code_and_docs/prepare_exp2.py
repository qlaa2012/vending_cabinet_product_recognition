"""Select a video-grouped pilot set and generate causal adjacent-frame motion maps.

This is a *data preparation* step. It does not change the six-class source
snapshot, model code, or weights.  Every emitted PNG is a single-channel map
with the same spatial dimensions as its corresponding exported RGB frame.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DATASETS = ROOT / "product_capture/datasets"
INTERNAL = DATASETS / "yolo_train/roi_6class_domain_fixed400test200val_20261123"
EXTERNAL = DATASETS / "yolo_train/roi_external_test_reviewed_20261123"
REGISTRY = DATASETS / "roi_library/videos.csv"
DEFAULT_OUT = Path(__file__).resolve().parent / "exp2_pilot_20261130_v3"
VERSION = "absdiff_gray_gaussian3_framealigned_v3"
NAMES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


VIDEO_SEARCH_CACHE: dict[str, Path | None] = {}


def source_path(row: dict, registry: dict[str, Path]) -> Path | None:
    candidates = []
    registered = registry.get(row["video_id"])
    if registered is not None:
        candidates.append(registered)
    relative = row.get("source_mp4", "").replace(chr(92), "/")
    if relative:
        candidates.extend((
            DATASETS / "order_export_20261028_videos" / relative,
            DATASETS / relative,
            ROOT / relative,
        ))
    found = next((p for p in candidates if p.is_file()), None)
    if found is not None:
        return found
    # Some old Windows registry rows contain a replacement character in the
    # Chinese parent directory. Recover by exact MP4 basename, never by a
    # fuzzy order ID; ambiguous basenames remain unresolved.
    basename = Path(relative).name
    if basename not in VIDEO_SEARCH_CACHE:
        matches = []
        for parent in (ROOT / "outputs.part1", DATASETS / "order_export_20261028_videos"):
            if parent.is_dir():
                matches.extend(parent.rglob(basename))
        VIDEO_SEARCH_CACHE[basename] = matches[0] if len(matches) == 1 else None
    return VIDEO_SEARCH_CACHE[basename]


def load_entries() -> tuple[list[dict], dict[str, Path]]:
    registry = {row["video_id"]: Path(row["video_path"]) for row in read_csv(REGISTRY)}
    entries = []
    for base, cohort in ((INTERNAL, "internal"), (EXTERNAL, "external")):
        for row in read_csv(base / "export_manifest.csv"):
            split = row["split"] if cohort == "internal" else "test_external"
            image = base / "images" / row["split"] / row["image"]
            label = base / "labels" / row["split"] / (Path(row["image"]).stem + ".txt")
            video = source_path(row, registry)
            if not image.is_file() or not label.is_file() or video is None:
                raise FileNotFoundError(f"Missing RGB, label or video for {row['image']}: {image}, {label}, {video}")
            index = int(row.get("frame_index") or row["image"].rsplit("__f", 1)[-1].split(".")[0])
            entries.append({
                "image": row["image"], "split": split, "cabinet_id": row["cabinet_id"],
                "video_id": row["video_id"], "frame_index": index,
                "time_ms": row.get("time_ms", ""), "rgb_path": str(image),
                "label_path": str(label), "source_video": str(video),
            })
    groups = defaultdict(set)
    for row in entries:
        groups[row["video_id"]].add(row["split"])
    crossed = {key: sorted(value) for key, value in groups.items() if len(value) > 1}
    if crossed:
        raise ValueError(f"Video leaked across splits: {list(crossed.items())[:3]}")
    return entries, registry


def choose_train(entries: list[dict], target: int, seed: int) -> list[dict]:
    train = [row for row in entries if row["split"] == "train"]
    videos = defaultdict(list)
    for row in train:
        videos[row["video_id"]].append(row)
    all_cabinets = Counter(row["cabinet_id"] for row in train)
    all_classes = class_counts(train)
    class_per_video = {key: class_counts(value) for key, value in videos.items()}
    cabinet_targets = {key: value * target / len(train) for key, value in all_cabinets.items()}
    class_targets = {key: value * target / len(train) for key, value in all_classes.items()}
    rng = random.Random(seed)
    best: list[dict] = []
    best_error = float("inf")
    # Sample whole videos repeatedly, then choose the closest match to the
    # original cabinet and class distributions. No val/test image is sampled.
    for _ in range(300):
        choices = list(videos)
        rng.shuffle(choices)
        chosen_videos = []
        n = 0
        for key in choices:
            if abs(n + len(videos[key]) - target) < abs(n - target) or n < target * 0.85:
                chosen_videos.append(key)
                n += len(videos[key])
            if n >= target * 0.95:
                break
        cabinet_counts = Counter()
        class_totals = Counter()
        for key in chosen_videos:
            cabinet_counts[videos[key][0]["cabinet_id"]] += len(videos[key])
            class_totals.update(class_per_video[key])
        error = abs(n - target) / target
        error += sum(abs(cabinet_counts[key] - value) / max(10, value) for key, value in cabinet_targets.items())
        error += sum(abs(class_totals[key] - value) / max(10, value) for key, value in class_targets.items())
        if error < best_error:
            best_error = error
            best = [row for key in chosen_videos for row in videos[key]]
    return best


def imread(path: str) -> np.ndarray | None:
    # cv2.imread does not reliably support Chinese Windows paths.
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def save_png(path: Path, gray: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError(f"PNG encode failed: {path}")
    encoded.tofile(str(path))


def fit_motion(gray: np.ndarray, max_side: int | None) -> np.ndarray:
    if not max_side or max(gray.shape[:2]) <= max_side:
        return gray
    h, w = gray.shape[:2]
    scale = max_side / max(h, w)
    return cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def match_error(source: np.ndarray, rgb: np.ndarray) -> float:
    if source.shape[:2] != rgb.shape[:2]:
        source = cv2.resize(source, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(source, rgb).mean())


def decode_pair(video: str, frame_index: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return None, None
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index - 1))
        ok_first, first = cap.read()
        if frame_index == 0:
            return None, first if ok_first else None
        ok_second, second = cap.read()
        return (first if ok_first else None), (second if ok_second else None)
    finally:
        cap.release()


def correct_index(video: str, nominal: int, rgb: np.ndarray, nominal_mae: float) -> tuple[int, float]:
    """Recover rare stale export indexes only when a near-exact JPEG match exists."""
    if nominal_mae <= 3:
        return nominal, nominal_mae
    cap = cv2.VideoCapture(video)
    best_index, best_mae = nominal, nominal_mae
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, nominal - 40))
        for index in range(max(0, nominal - 40), nominal + 41):
            ok, frame = cap.read()
            if not ok:
                break
            if index == nominal:
                continue
            mae = match_error(frame, rgb)
            if mae < best_mae:
                best_index, best_mae = index, mae
    finally:
        cap.release()
    if best_index != nominal and best_mae <= 3 and nominal_mae - best_mae >= 2:
        return best_index, best_mae
    return nominal, nominal_mae


def class_counts(rows: list[dict]) -> dict[str, int]:
    counts = Counter()
    for row in rows:
        for line in Path(row["label_path"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                counts[NAMES[int(line.split()[0])]] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-target", type=int, default=1000)
    parser.add_argument("--all-train", action="store_true",
                        help="Use every training frame in the fixed snapshot, preserving its existing split")
    parser.add_argument("--reuse-manifest", type=Path,
                        help="Reuse aligned motion maps from a previous run on the same source snapshot")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--alignment-max-mae", type=float, default=3.0)
    parser.add_argument("--motion-max-side", type=int,
                        help="Preserve aspect ratio and shrink each motion PNG to this maximum side")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--resume-existing", action="store_true",
                        help="Reuse complete PNGs from an interrupted run in the output directory")
    args = parser.parse_args()
    if args.motion_max_side is not None and args.motion_max_side <= 0:
        parser.error("--motion-max-side must be positive")
    entries, _ = load_entries()
    chosen = ([row for row in entries if row["split"] == "train"] if args.all_train
              else choose_train(entries, args.train_target, args.seed))
    chosen += [row for row in entries if row["split"] != "train"]
    chosen.sort(key=lambda row: (row["split"], row["video_id"], row["frame_index"]))
    output = args.output.resolve()
    if output.exists() and not args.audit_only and not args.resume_existing:
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output}")
    rows = []
    failures = []
    corrections = []
    reused = 0
    resumed = 0
    reuse = ({row["image"]: row for row in read_csv(args.reuse_manifest)}
             if args.reuse_manifest else {})
    for number, row in enumerate(chosen, 1):
        map_path = output / "motion" / row["split"] / (Path(row["image"]).stem + ".png")
        if args.resume_existing and map_path.is_file() and not args.audit_only:
            existing = cv2.imdecode(np.fromfile(str(map_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if existing is not None and (args.motion_max_side is None or max(existing.shape[:2]) <= args.motion_max_side):
                result = dict(row)
                result.update({"effective_frame_index": "", "reference_frame_index": "",
                               "motion_path": str(map_path), "motion_status": "ok",
                               "alignment_mae": "", "motion_algorithm_version": VERSION,
                               "resume_note": "verified PNG from interrupted strict-alignment run"})
                rows.append(result)
                resumed += 1
                continue
        prior = reuse.get(row["image"])
        if prior is not None and not args.audit_only:
            old_motion = prior.get("motion_path", "").replace(chr(92), "/")
            marker = "/product_capture/"
            old_motion_path = (ROOT / "product_capture" / old_motion.split(marker, 1)[1]
                               if marker in old_motion else Path(old_motion))
            if (prior.get("motion_status") in ("ok", "warmup_no_history")
                    and prior.get("frame_index") == str(row["frame_index"])
                    and old_motion_path.is_file()):
                map_path = output / "motion" / row["split"] / (Path(row["image"]).stem + ".png")
                map_path.parent.mkdir(parents=True, exist_ok=True)
                if args.motion_max_side:
                    old_gray = cv2.imdecode(np.fromfile(str(old_motion_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if old_gray is None:
                        raise ValueError(f"Unreadable previous motion map: {old_motion_path}")
                    save_png(map_path, fit_motion(old_gray, args.motion_max_side))
                else:
                    try:
                        import os
                        os.link(old_motion_path, map_path)
                    except OSError:
                        import shutil
                        shutil.copy2(old_motion_path, map_path)
                result = dict(row)
                for key in ("effective_frame_index", "reference_frame_index", "motion_status",
                            "alignment_mae", "motion_algorithm_version"):
                    result[key] = prior.get(key, "")
                result["motion_path"] = str(map_path)
                rows.append(result)
                reused += 1
                continue
        rgb = imread(row["rgb_path"])
        effective_index = row["frame_index"]
        prev, current = decode_pair(row["source_video"], effective_index)
        status = "ok"
        mae = None
        if rgb is None or current is None:
            status = "decode_failed"
        else:
            mae = match_error(current, rgb)
            effective_index, corrected_mae = correct_index(row["source_video"], effective_index, rgb, mae)
            if effective_index != row["frame_index"]:
                corrections.append({"image": row["image"], "nominal": row["frame_index"],
                                    "effective": effective_index, "original_mae": round(mae, 3),
                                    "corrected_mae": round(corrected_mae, 3)})
                prev, current = decode_pair(row["source_video"], effective_index)
                mae = corrected_mae
            if mae > args.alignment_max_mae:
                status = "alignment_failed"
            elif effective_index == 0:
                status = "warmup_no_history"
            elif prev is None:
                status = "history_decode_failed"
        if status in ("ok", "warmup_no_history") and not args.audit_only:
            if status == "ok":
                previous_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
                current_gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(current_gray, previous_gray)
                diff = cv2.GaussianBlur(diff, (3, 3), 0)
                if diff.shape != rgb.shape[:2]:
                    diff = cv2.resize(diff, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                diff = np.zeros(rgb.shape[:2], dtype=np.uint8)
            save_png(map_path, fit_motion(diff, args.motion_max_side))
        result = dict(row)
        result.update({"effective_frame_index": effective_index,
                       "reference_frame_index": effective_index - 1 if effective_index else "",
                       "motion_path": str(map_path) if status in ("ok", "warmup_no_history") else "",
                       "motion_status": status, "alignment_mae": round(mae, 3) if mae is not None else "",
                       "motion_algorithm_version": VERSION})
        rows.append(result)
        if status not in ("ok", "warmup_no_history"):
            failures.append({"image": row["image"], "split": row["split"], "status": status, "mae": mae})
        if number % 250 == 0:
            print(f"[motion] {number}/{len(chosen)}", flush=True)
    summary = {
        "source_snapshot": str(INTERNAL), "external_snapshot": str(EXTERNAL),
        "algorithm": VERSION, "seed": args.seed,
        "train_target": "all" if args.all_train else args.train_target,
        "reused_motion_maps": reused,
        "resumed_motion_maps": resumed,
        "motion_max_side": args.motion_max_side,
        "alignment_max_mae": args.alignment_max_mae,
        "counts": dict(Counter(row["split"] for row in rows)),
        "videos": {split: len({row["video_id"] for row in rows if row["split"] == split})
                   for split in {row["split"] for row in rows}},
        "instances": {split: class_counts([row for row in rows if row["split"] == split])
                      for split in {row["split"] for row in rows}},
        "motion_status": dict(Counter(row["motion_status"] for row in rows)),
        "corrected_indices": corrections,
        "failure_count": len(failures), "failures": failures[:20],
    }
    if not args.audit_only:
        fields = list(dict.fromkeys(key for item in rows for key in item))
        write_csv(output / "case_manifest.csv", rows, fields)
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep CLI output compact; the full trace is stored in summary.json.
    console_summary = {key: value for key, value in summary.items() if key not in ("corrected_indices", "failures")}
    console_summary["corrected_index_count"] = len(corrections)
    console_summary["failure_examples"] = failures[:5]
    print(json.dumps(console_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
