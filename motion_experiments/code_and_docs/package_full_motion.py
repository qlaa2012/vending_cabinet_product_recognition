"""Package only the new motion maps and training code for an existing RGB export."""
from __future__ import annotations

import argparse
import csv
import json
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--motion-dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    source = args.motion_dataset.resolve()
    motion = source / "motion"
    if args.output.exists():
        p.error("Output already exists; choose a new archive name")
    if not (source / "summary.json").is_file() or not (source / "case_manifest.csv").is_file():
        p.error("Motion generation must finish before packaging")
    with (source / "case_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = Counter(row["split"] for row in rows if row["motion_status"] in ("ok", "warmup_no_history"))
    available = Counter(path.parent.name for path in motion.glob("*/*.png"))
    if expected != available:
        raise ValueError(f"Motion image count mismatch: manifest={expected}, files={available}")
    for row in rows:
        if row["motion_status"] in ("ok", "warmup_no_history"):
            path = motion / row["split"] / f"{Path(row['image']).stem}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
    summary = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if summary.get("motion_max_side") != 640:
        raise ValueError("This package expects motion_max_side=640")
    files = [*motion.glob("*/*.png"), source / "case_manifest.csv", source / "summary.json",
             source / "README.md", source / "baseline_aligned.json",
             EXPERIMENT / "train_full_midfusion.py", EXPERIMENT / "motion_fusion_model.py",
             EXPERIMENT / "prepare_exp2.py", EXPERIMENT / "verify_export_archives.py",
             EXPERIMENT / "summarize_full_rgb_baseline.py",
             ROOT / "product_capture/scripts/evaluate_roi_group_dedup.py",
             EXPERIMENT / "archive_verification_20261201.json",
             EXPERIMENT / "external_archive_verification_20261201.json"]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required package files missing: {missing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
        for path in files:
            mode = zipfile.ZIP_STORED if path.suffix == ".png" else zipfile.ZIP_DEFLATED
            archive.write(path, path.relative_to(ROOT).as_posix(), compress_type=mode)
    temporary.replace(args.output)
    print(json.dumps({"archive": str(args.output.resolve()), "motion_counts": dict(available),
                      "files": len(files), "bytes": args.output.stat().st_size}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
