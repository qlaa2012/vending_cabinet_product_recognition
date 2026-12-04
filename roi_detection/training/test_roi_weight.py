"""Run a frozen ROI test for one six-class detector checkpoint.

Edit MODEL below, then run this file from the handoff root in the YOLO env.
The underlying evaluator has two stages: six-class AP and Product/Phone ROI
metrics at the operating threshold. This wrapper runs both and keeps the
test result tied to the checkpoint SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

# 下次只需修改这一行。也可以不改文件，在命令行传 --model 路径。
MODEL = "artifacts/weights/current_fused_rgb.pt"

EVALUATOR = Path(__file__).resolve().with_name("evaluate_roi_holdout.py")
EVAL_ROOT = ROOT / "runs/eval"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Six-class .pt weight; overrides MODEL above")
    parser.add_argument("--data", type=Path, required=True, help="Unpacked frozen dataset.yaml")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.15)
    args = parser.parse_args()

    model = Path(args.model).expanduser()
    if not model.is_absolute():
        model = ROOT / model
    model = model.resolve()
    if not model.is_file():
        parser.error(f"Weight not found: {model}")
    data = args.data.expanduser().resolve()
    if not data.is_file():
        parser.error(f"Frozen test dataset not found: {data}")
    fingerprint = sha256(model)
    output = EVAL_ROOT / f"roi_6class_{model.stem}_{fingerprint[:8]}_{data.parent.name}"
    summary = output / "summary.json"
    if summary.is_file():
        result = json.loads(summary.read_text(encoding="utf-8"))
        if result["model_sha256"] != fingerprint:
            raise RuntimeError(f"Checkpoint hash differs from existing report: {summary}")
        if (result["imgsz"], result["operating_conf"], result["device"]) != (
                args.imgsz, args.conf, args.device):
            raise RuntimeError("Existing report used different evaluation settings; use a new output name")
        print(f"[existing result] {summary}")
        print(json.dumps({"map50": result["map50"], "map50_95": result["map50_95"],
                          "coarse_metrics": result["coarse_metrics"]}, ensure_ascii=False, indent=2))
        return
    command = [sys.executable, str(EVALUATOR), "--model", str(model),
               "--data", str(data), "--output", str(output),
               "--device", args.device, "--imgsz", str(args.imgsz),
               "--batch", str(args.batch), "--conf", str(args.conf)]
    if not (output / "per_class_metrics.csv").is_file():
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(f"Partial output exists without AP result: {output}")
        subprocess.run(command, cwd=ROOT, check=True)
    subprocess.run([*command, "--coarse-only"], cwd=ROOT, check=True)
    print(f"[result] {summary}")


if __name__ == "__main__":
    main()
