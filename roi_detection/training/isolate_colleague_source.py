"""Freeze the imported colleague batch as a separate, auditable source cohort."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path, PureWindowsPath


ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "product_capture/datasets/roi_library"
FRAMES = ROOT / "product_capture/datasets/aoi_top5_frames"
OUT = LIBRARY / "isolated_colleague_20261105"
BATCH = "yolo_dataset_20261105_update1"
VIDEO1 = ROOT / "outputs.part1/min_dataset_UBao_37102020/01_videos_视频及结果/视频及结果1"


def main() -> None:
    with (LIBRARY / "provenance.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["source_batch"] == BATCH]
    if len(rows) != 848 or len({row["image"] for row in rows}) != len(rows):
        raise ValueError(f"Expected 848 unique images from {BATCH}; found {len(rows)}")
    approved = set((LIBRARY / "approved_training_images.txt").read_text(
        encoding="utf-8-sig").splitlines())
    missing_frames = []
    missing_annotations = []
    not_approved = []
    by_group = Counter()
    by_video = set()
    video1_names = set()
    trainable_names = set()
    source_video1 = {path.stem for path in VIDEO1.glob("*.mp4")}
    for row in rows:
        image = row["image"]
        video = PureWindowsPath(row["source_video"])
        by_group[video.parent.name] += 1
        by_video.add((video.parent.name, video.name))
        if video.parent.name == "视频及结果1":
            if video.stem not in source_video1:
                raise ValueError(f"Unmatched video-1 source: {video}")
            video1_names.add(image)
        if image not in approved:
            not_approved.append(image)
        if not (FRAMES / "frames" / image).is_file():
            missing_frames.append(image)
        annotation = FRAMES / "annotations" / f"{Path(image).stem}.json"
        if not annotation.is_file():
            missing_annotations.append(image)
        else:
            if json.loads(annotation.read_text(encoding="utf-8-sig")).get("reviewed") is not True:
                raise ValueError(f"Not reviewed: {annotation}")
            trainable_names.add(image)
    if missing_frames or not_approved:
        raise ValueError(f"Missing frames: {missing_frames[:5]}; not approved: {not_approved[:5]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "image_names.txt").write_text("".join(f"{name}\n" for name in
                                               sorted(row["image"] for row in rows)), encoding="utf-8")
    (OUT / "reviewed_image_names.txt").write_text("".join(f"{name}\n" for name in
                                                        sorted(trainable_names)), encoding="utf-8")
    (OUT / "video1_image_names.txt").write_text("".join(f"{name}\n" for name in
                                                      sorted(video1_names)), encoding="utf-8")
    with (OUT / "provenance.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["image"]))
    summary = {
        "source_batch": BATCH, "images": len(rows), "source_videos": len(by_video),
        "source_groups": dict(sorted(by_group.items())),
        "video1_images": len(video1_names),
        "video1_source_videos": len({PureWindowsPath(row["source_video"]).stem for row in rows
                                      if row["image"] in video1_names}),
        "video1_total_videos": len(source_video1),
        "approved_at_isolation": len(rows), "currently_reviewed_trainable": len(trainable_names),
        "missing_review_annotations": sorted(missing_annotations),
        "purpose": "same-source training cohort; never use video-1 as independent detector evaluation",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
