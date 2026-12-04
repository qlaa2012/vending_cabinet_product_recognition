"""Evaluate the frozen 80k EMA LoRA DINOv3 on the new SKU photos.

Gallery features and the shared covariance are fitted exclusively from 商品图片.
商品注册照 are queries; labels are parsed from the last underscore in filenames.
Feature chunks are checkpointed so a lengthy extraction can resume safely.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
SKU_ROOT = HERE.parent
RUNTIME = SKU_ROOT / "runtime"
sys.path.insert(0, str(RUNTIME))
from perception.sku import encode_rois, inject_lora
from perception.matcher import SKUMatcher
from perception.io import sha256

MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"
DEFAULT_BASE = SKU_ROOT / "artifacts/weights/dinov3_vits16_lvd1689m.safetensors"
DEFAULT_ADAPTER = SKU_ROOT / "artifacts/weights/lora_step_080000_ema_CURRENT.pt"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def inventory(directory: Path) -> list[Path]:
    return sorted((p for p in directory.iterdir() if p.suffix.lower() in EXTENSIONS), key=lambda p: p.name)


def sku(path: Path) -> str:
    parts = path.stem.rsplit("_", 1)
    if len(parts) != 2 or not parts[1].isdigit():
        raise ValueError(f"Cannot parse SKU from {path.name}")
    return parts[0]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(model, paths: list[Path], kind: str, output: Path, device: torch.device,
            batch_images: int, chunk_images: int, cache_root: Path | None = None) -> np.ndarray:
    folder = (cache_root or output) / "feature_chunks" / kind
    folder.mkdir(parents=True, exist_ok=True)
    if cache_root is not None:
        cached = sorted(folder.glob("*.npz"))
        if not cached:
            raise FileNotFoundError(f"No cached {kind} features in {folder}")
        arrays = []
        all_names = []
        for cache in cached:
            with np.load(cache, allow_pickle=False) as saved:
                all_names.extend(saved["names"].tolist())
                arrays.append(saved["features"])
        if all_names != [p.name for p in paths]:
            raise ValueError(f"Feature cache inventory changed: {folder}")
        return np.concatenate(arrays)
    arrays = []
    for offset in range(0, len(paths), chunk_images):
        chunk = paths[offset:offset + chunk_images]
        cache = folder / f"{offset:06d}.npz"
        names = np.asarray([p.name for p in chunk])
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                if not np.array_equal(saved["names"], names):
                    raise ValueError(f"Feature cache inventory changed: {cache}")
                features = saved["features"]
        else:
            parts = []
            for start in range(0, len(chunk), batch_images):
                parts.append(encode_rois(model, chunk[start:start + batch_images], device, batch_images))
            features = np.concatenate(parts).astype(np.float32)
            if features.shape != (len(chunk), 768) or not np.isfinite(features).all():
                raise ValueError(f"Invalid feature chunk: {cache}")
            with cache.open("xb") as stream:
                np.savez_compressed(stream, names=names, features=features)
        arrays.append(features)
        print(f"[{kind}] {offset + len(chunk)}/{len(paths)}", flush=True)
    return np.concatenate(arrays)


def stats(ranked: np.ndarray, truth: np.ndarray, codes: np.ndarray) -> dict:
    hit = ranked == truth[:, None]
    return {"queries": len(truth), "skus": len(set(truth)),
            "top1_correct": int(hit[:, 0].sum()),
            **{f"top{k}": round(float(hit[:, :min(k, ranked.shape[1])].any(axis=1).mean()), 6)
               for k in (1, 5, 10)},
            "macro_top1": round(float(np.mean([hit[truth == code, 0].mean()
                                                      for code in codes if (truth == code).any()])), 6)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "evaluation")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-images", type=int, default=4)
    parser.add_argument("--chunk-images", type=int, default=128)
    parser.add_argument("--max-queries", type=int, default=0, help="Smoke test only; 0 evaluates all photos")
    parser.add_argument("--gallery-cache-root", type=Path, help="Reuse verified gallery chunks from a prior run")
    args = parser.parse_args()
    if args.batch_images < 1 or args.chunk_images < 1:
        parser.error("Batch and chunk sizes must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    gallery_paths = inventory(args.data / "gallery_images")
    query_paths = inventory(args.data / "roi_photos")
    if args.max_queries:
        query_paths = query_paths[:args.max_queries]
    gallery_labels = np.asarray([sku(p) for p in gallery_paths])
    truth = np.asarray([sku(p) for p in query_paths])
    if not set(truth).issubset(set(gallery_labels)):
        raise ValueError(f"Unknown query SKUs: {sorted(set(truth) - set(gallery_labels))}")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        parser.error("Completed evaluation exists; choose a new output directory")
    for path in (args.base, args.adapter):
        if not path.is_file():
            parser.error(f"Model asset missing: {path}")
    device = torch.device(args.device)
    started = time.perf_counter()
    model = timm.create_model(MODEL_NAME, pretrained=False, img_size=256, num_classes=0, global_pool="token")
    model.load_state_dict(load_file(str(args.base), device="cpu"), strict=True)
    inject_lora(model, last_blocks=4, rank=8, alpha=16, dropout=0.1)
    adapter = torch.load(args.adapter, map_location="cpu", weights_only=True)
    expected = {key for key in model.state_dict() if "lora_" in key}
    if set(adapter) != expected:
        raise ValueError("LoRA adapter keys do not match the configured architecture")
    model.load_state_dict(adapter, strict=False)
    model.eval().to(device)
    gallery = extract(model, gallery_paths, "gallery", args.output, device, args.batch_images, args.chunk_images,
                      args.gallery_cache_root)
    query = extract(model, query_paths, "query", args.output, device, args.batch_images, args.chunk_images)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    matcher = SKUMatcher.fit(gallery, gallery_labels, shrinkage=0.90,
                             metadata={"encoder": "80k EMA LoRA DINOv3-S/16",
                                       "adapter_sha256": sha256(args.adapter),
                                       "feature_stage": "tta4_cls_patch",
                                       "gallery_source": str(args.data / "gallery_images")})
    matcher.save(args.output / "external_gallery_metric.npz")
    result = matcher.predict(query, top_k=min(10, len(matcher.codes)), metric="mahalanobis")
    ranked = result["skus"]
    predictions = [{"roi": p.name, "true_sku": gt, "pred_sku": rank[0],
                    "correct": int(gt == rank[0]), "top5": "|".join(rank[:5]),
                    "score": float(scores[0]), "margin": float(margin)}
                   for p, gt, rank, scores, margin in zip(query_paths, truth, ranked,
                                                             result["scores"], result["margin"])]
    write_csv(args.output / "predictions.csv", predictions)
    per_sku = [{"sku": code, "gallery": int((gallery_labels == code).sum()),
                "queries": int((truth == code).sum()),
                "top1_correct": int((ranked[truth == code, 0] == code).sum()),
                "top1": float((ranked[truth == code, 0] == code).mean())}
               for code in matcher.codes if (truth == code).any()]
    write_csv(args.output / "per_sku.csv", per_sku)
    summary = {"scope": "External photo-level closed-set SKU matching; not video checkout accuracy",
               "gallery_images": len(gallery_paths), "gallery_skus": len(matcher.codes),
               "query_images": len(query_paths), "query_skus": len(set(truth)),
               "metrics": stats(ranked, truth, matcher.codes),
               "adapter_sha256": sha256(args.adapter),
               "gallery_fit_uses_queries": False, "seconds": round(time.perf_counter()-started, 1),
               "query_distribution": dict(Counter(truth.tolist()))}
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "query_distribution"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
