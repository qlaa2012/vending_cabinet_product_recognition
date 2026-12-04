"""Evaluate the delivered LoRA + four-view Mahalanobis matcher on SKU ROI images.

The default test manifest is the historical 1,500-query development holdout.
For a clean 1,494-query comparison, pass its explicit CSV with --queries.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATASET = HERE / "datasets/min_dataset_UBao_37102020"
MANIFEST = HERE / "config/aoi_finetune_v1/test_aoi.csv"
WEIGHTS = HERE / "artifacts/weights"
BASE = WEIGHTS / "dinov3_vits16_lvd1689m.safetensors"
ADAPTER = WEIGHTS / "lora_step_080000_ema_CURRENT.pt"
MATCHER = WEIGHTS / "tta4_cls_patch_gallery_metric_CURRENT.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    parser.add_argument("--queries", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=HERE / "runs/sku_test.json")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--matcher", type=Path, default=MATCHER)
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    dataset = args.dataset_root.expanduser().resolve()
    queries = args.queries.expanduser().resolve()
    if not queries.is_file():
        parser.error(f"Query manifest missing: {queries}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    with queries.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or not {"sku", "relative_path"}.issubset(rows[0]):
        parser.error("Query manifest must contain sku and relative_path")
    paths = [dataset / row["relative_path"] for row in rows]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        parser.error(f"Missing {len(missing)} ROI images; first: {missing[0]}")

    import torch
    from sku_runtime import encode_rois, load_encoder

    assets = {"dino_base": str(args.base.expanduser().resolve()),
              "lora_adapter": str(args.adapter.expanduser().resolve()),
              "sku_metric": str(args.matcher.expanduser().resolve())}
    missing_assets = [path for path in assets.values() if not Path(path).is_file()]
    if missing_assets:
        parser.error(f"Model asset missing: {missing_assets[0]}")
    model, matcher = load_encoder(assets, {"last_blocks": 4, "rank": 8,
                                           "alpha": 16, "dropout": .1}, torch.device(args.device))
    expected = [row["sku"] for row in rows]
    unknown = sorted(set(expected) - set(matcher.codes.tolist()))
    if unknown:
        parser.error(f"Test contains {len(unknown)} SKU codes absent from gallery: {unknown[:5]}")
    hits = {1: 0, 5: 0}
    per_sku: dict[str, dict[str, int]] = {}
    for start in range(0, len(paths), args.batch_size):
        subset = paths[start:start + args.batch_size]
        features = encode_rois(model, subset, torch.device(args.device), args.batch_size)
        predictions = matcher.predict(features, top_k=min(5, len(matcher.codes)), metric="mahalanobis")
        for offset, labels in enumerate(predictions["skus"]):
            true = expected[start + offset]
            stats = per_sku.setdefault(true, {"queries": 0, "top1_correct": 0, "top5_correct": 0})
            stats["queries"] += 1
            for k in hits:
                correct = true in labels[:k]
                hits[k] += int(correct)
                stats[f"top{k}_correct"] += int(correct)
    result = {"dataset": str(dataset), "queries_csv": str(queries),
              "adapter": assets["lora_adapter"], "matcher": assets["sku_metric"],
              "queries": len(paths), "sku_count": len(per_sku),
              "top1": hits[1] / len(paths), "top5": hits[5] / len(paths), "per_sku": per_sku,
              "note": "Same-cabinet development holdout; not an external domain test."}
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("queries", "sku_count", "top1", "top5")}, ensure_ascii=False))
    print(f"[report] {output}")


if __name__ == "__main__":
    main()
