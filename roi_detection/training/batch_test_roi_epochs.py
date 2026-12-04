"""Evaluate total_epoch_130..200 on the frozen ROI test set and summarize trends.

Run in the WSL YOLO environment from the project root. This script never
trains and reuses only reports whose checkpoint SHA-256 matches the input.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from test_roi_weight import sha256


ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "product_capture/weights"
EVAL_ROOT = ROOT / "product_capture/runs/eval"
OUTPUT = EVAL_ROOT / "roi_6class_epoch130_200_batch_20261119"
ENTRY = ROOT / "product_capture/scripts/test_roi_weight.py"
EPOCHS = range(130, 201, 10)
DATA = ROOT / "product_capture/datasets/yolo_train/roi_6class_371_val10_v1/dataset.yaml"
BASELINE = EVAL_ROOT / "roi_6class_371_strongaug_from80_40e_v1_last_test300/summary.json"
FIELDS = ("epoch", "weight_sha256", "map50", "map50_95", "product_precision",
          "product_recall", "product_f1", "product_tp", "product_fp", "product_fn",
          "product_shape_accuracy", "phone_precision", "phone_recall", "phone_f1",
          "phone_tp", "phone_fp", "phone_fn")


def report_for(epoch: int) -> tuple[Path, dict]:
    weight = WEIGHTS / f"total_epoch_{epoch}.pt"
    if not weight.is_file():
        raise FileNotFoundError(weight)
    fingerprint = sha256(weight)
    directory = EVAL_ROOT / f"roi_6class_{weight.stem}_{fingerprint[:8]}_test300"
    summary = directory / "summary.json"
    if not summary.is_file():
        OUTPUT.mkdir(parents=True, exist_ok=True)
        log = OUTPUT / f"epoch_{epoch}.log"
        print(f"[evaluate] epoch {epoch}: {weight.name}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, str(ENTRY), "--model", str(weight)],
                                    cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Epoch {epoch} test failed; see {log}")
    else:
        print(f"[reuse] epoch {epoch}: {summary}", flush=True)
    result = json.loads(summary.read_text(encoding="utf-8"))
    if result["model_sha256"] != fingerprint:
        raise ValueError(f"Weight/report hash mismatch at epoch {epoch}: {summary}")
    if (result["test_images"], result["imgsz"], result["operating_conf"],
            result["coarse_iou_threshold"]) != (300, 640, 0.15, 0.5):
        raise ValueError(f"Evaluation settings differ at epoch {epoch}: {summary}")
    if Path(result["dataset"]).resolve() != DATA.resolve():
        raise ValueError(f"Dataset differs at epoch {epoch}: {summary}")
    return summary, result


def row(epoch: int, result: dict) -> dict:
    product = result["coarse_metrics"]["Product"]
    phone = result["coarse_metrics"]["Phone"]
    return {"epoch": epoch, "weight_sha256": result["model_sha256"],
            "map50": result["map50"], "map50_95": result["map50_95"],
            "product_precision": product["precision"],
            "product_recall": product["recall"], "product_f1": product["f1"],
            "product_tp": product["tp"], "product_fp": product["fp"],
            "product_fn": product["fn"],
            "product_shape_accuracy": product["shape_accuracy_among_matched"],
            "phone_precision": phone["precision"],
            "phone_recall": phone["recall"], "phone_f1": phone["f1"],
            "phone_tp": phone["tp"], "phone_fp": phone["fp"],
            "phone_fn": phone["fn"]}


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def main() -> None:
    summaries = {}
    rows = []
    results = {}
    for epoch in EPOCHS:
        path, result = report_for(epoch)
        summaries[epoch] = path
        results[epoch] = result
        rows.append(row(epoch, result))
        print(f"[done] {epoch}: mAP50-95={pct(result['map50_95'])}, "
              f"Product R={pct(result['coarse_metrics']['Product']['recall'])}", flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else None
    class_names = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")
    class_rows = []
    for epoch, result in results.items():
        for item in result["class_metrics"]:
            class_rows.append({"epoch": epoch, **item})
    with (OUTPUT / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("epoch", "class_id", "class_name",
                                                         "precision", "recall", "map50", "map50_95"))
        writer.writeheader()
        writer.writerows(class_rows)
    lines = ["# ROI 六类权重：130–200 epoch 固定测试集趋势", "",
             "固定 300 张测试图；六类 AP 用 Ultralytics test 评估，合并 Product/Phone "
             "指标在置信度 0.15、IoU≥0.5 下计算。所有权重与报告逐一核对 SHA-256。", "",
             "| 阶段 | 六类 mAP50 | 六类 mAP50-95 | 商品 P | 商品 R | 商品 F1 | "
             "手机 P | 手机 R | 手机 F1 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if baseline:
        prior = row(120, baseline)
        lines.append("| 120（参考） | " + " | ".join(pct(prior[key]) for key in
                     ("map50", "map50_95", "product_precision", "product_recall",
                      "product_f1", "phone_precision", "phone_recall", "phone_f1")) + " |")
    for item in rows:
        lines.append(f"| {item['epoch']} | " + " | ".join(pct(item[key]) for key in
                     ("map50", "map50_95", "product_precision", "product_recall",
                      "product_f1", "phone_precision", "phone_recall", "phone_f1")) + " |")
    lines += ["", "## 逐类 mAP50-95", "",
              "| 阶段 | " + " | ".join(class_names) + " |",
              "| ---: | " + " | ".join("---:" for _ in class_names) + " |"]
    for epoch, result in results.items():
        indexed = {item["class_name"]: item["map50_95"] for item in result["class_metrics"]}
        lines.append(f"| {epoch} | " + " | ".join(pct(indexed[name]) for name in class_names) + " |")
    best_ap = max(rows, key=lambda item: item["map50_95"])
    best_product_f1 = max(rows, key=lambda item: item["product_f1"])
    lines += ["", "## 观察", "",
              f"- 本组最高六类 mAP50-95 为 {best_ap['epoch']} epoch 的 {pct(best_ap['map50_95'])}；"
              "之后到 200 epoch 未持续提高。",
              f"- 本组最高商品 F1 为 {best_product_f1['epoch']} epoch 的 "
              f"{pct(best_product_f1['product_f1'])}。"
              + (f"120 epoch 参考权重为 {pct(row(120, baseline)['product_f1'])}。" if baseline else ""),
              "- 六类 AP 与固定阈值下的 ROI P/R 走势不一致；可能涉及置信度分布变化，"
              "仅凭本表不能断定过拟合。", "",
              "每轮原始 `summary.json` 保留在独立评估目录；`metrics.csv` 提供完整数值、"
              "TP/FP/FN 及权重哈希，`per_class_metrics.csv` 提供逐类数值。",
              "本表用于观察趋势；固定测试集不应反复用于挑选训练轮次或调参。", ""]
    (OUTPUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        x = [item["epoch"] for item in rows]
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for key, label in (("map50", "six-class mAP50"), ("map50_95", "six-class mAP50-95")):
            axes[0].plot(x, [item[key] * 100 for item in rows], marker="o", label=label)
        for key, label in (("product_precision", "Product P"),
                           ("product_recall", "Product R"), ("product_f1", "Product F1"),
                           ("phone_recall", "Phone R")):
            axes[1].plot(x, [item[key] * 100 for item in rows], marker="o", label=label)
        for axis in axes:
            axis.set_ylabel("Percent")
            axis.grid(alpha=0.25)
            axis.legend()
        axes[1].set_xlabel("Total epoch (checkpoint label)")
        fig.tight_layout()
        fig.savefig(OUTPUT / "trends.png", dpi=160)
        plt.close(fig)
    except ImportError:
        print("[plot] matplotlib unavailable; CSV and Markdown reports are complete", flush=True)
    print(f"[report] {OUTPUT / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
