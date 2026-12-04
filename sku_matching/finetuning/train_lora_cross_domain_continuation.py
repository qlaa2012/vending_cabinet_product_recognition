"""Continue a LoRA EMA adapter with strong augmentation and symmetric InfoNCE."""

import argparse
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file

from cross_domain_infonce import cross_domain_infonce
from strong_image_cache import StrongImageCache
from training_utils import adapter_state, parse_checkpoints, save_adapter
from train_lora_supcon import (
    DEFAULT_DATASET,
    DEFAULT_TRIPLETS,
    DEFAULT_WEIGHTS,
    MODEL_NAME,
    ROOT,
    choose_batch,
    encode,
    inject_lora,
    make_batch,
    read_rows,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "runs/lora_strongaug_cross_domain_infonce_16000_bs32_lr2e4"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def validate_rows(rows, triplets_path, dataset_root):
    manifest_root = triplets_path.parent
    training = read_rows(manifest_root / "train_aoi.csv")
    gallery = read_rows(manifest_root / "gallery_manifest.csv")
    testing = read_rows(manifest_root / "test_aoi.csv")
    if (len(rows), len(training), len(gallery), len(testing)) != (77290, 3929, 561, 1500):
        raise ValueError("unexpected training/gallery/original holdout inventory")
    training_labels = {row["relative_path"]: row["sku"] for row in training}
    gallery_labels = {row["relative_path"]: row["sku"] for row in gallery}
    if set(training_labels) & {row["relative_path"] for row in testing}:
        raise ValueError("training AOI overlaps the original holdout")
    for row in rows:
        if training_labels.get(row["anchor_path"]) != row["anchor_sku"]:
            raise ValueError("anchor is not a labeled training AOI")
        for role in ("positive", "negative"):
            if gallery_labels.get(row[f"{role}_path"]) != row[f"{role}_sku"]:
                raise ValueError("reference is not a labeled 05 gallery image")
        if row["anchor_sku"] != row["positive_sku"] or row["anchor_sku"] == row["negative_sku"]:
            raise ValueError("inconsistent triplet SKU labels")
    if {row["anchor_path"] for row in rows} != set(training_labels):
        raise ValueError("triplets do not cover all training AOI")
    for relative in set(training_labels) | set(gallery_labels):
        if not (dataset_root / relative).is_file():
            raise FileNotFoundError(dataset_root / relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--triplets", type=Path, default=DEFAULT_TRIPLETS)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--init-adapter", type=Path, required=True,
                        help="EMA adapter checkpoint; specify the matching global --start-step")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=16000, help="additional successful updates")
    parser.add_argument("--start-step", type=int, default=16000)
    parser.add_argument("--checkpoints", default="20000,24000,28000,32000")
    parser.add_argument("--batch-size", type=int, default=8, help="triplets; actual image batch is 3x")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--last-blocks", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--cache-variants", type=int, default=4)
    parser.add_argument("--cache-workers", type=int, default=8)
    args = parser.parse_args()
    for name in ("dataset_root", "triplets", "weights", "init_adapter", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if args.steps <= 0 or args.batch_size <= 0 or args.start_step < 0:
        raise ValueError("invalid steps or batch size")
    if not 0 < args.ema_decay < 1 or not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("invalid EMA decay or temperature")
    end_step = args.start_step + args.steps
    checkpoints = parse_checkpoints(args.checkpoints, args.start_step, end_step)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output}")
    for path in (args.dataset_root, args.triplets, args.weights, args.init_adapter):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    rows = read_rows(args.triplets)
    validate_rows(rows, args.triplets, args.dataset_root)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    image_cache = StrongImageCache(rows, args.dataset_root, device, args.image_size, mean, std,
                                   variants=args.cache_variants, workers=args.cache_workers, seed=args.seed)
    model = timm.create_model(MODEL_NAME, pretrained=False, img_size=args.image_size,
                              num_classes=0, global_pool="token")
    model.load_state_dict(load_file(str(args.weights), device="cpu"), strict=True)
    targets = inject_lora(model, args.last_blocks, args.rank, args.alpha, args.dropout)
    initial_adapter = torch.load(args.init_adapter, map_location="cpu", weights_only=True)
    expected = {key: value for key, value in model.state_dict().items() if "lora_" in key}
    if set(initial_adapter) != set(expected):
        raise ValueError("initial adapter keys do not match the LoRA architecture")
    for name, tensor in initial_adapter.items():
        if tensor.shape != expected[name].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid initial adapter tensor: {name}")
    model.load_state_dict(initial_adapter, strict=False)
    model.to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256)
    rng = random.Random(args.seed + args.start_step)
    ema = adapter_state(model)
    config = {
        "model": MODEL_NAME, "weights": str(args.weights), "init_adapter": str(args.init_adapter),
        "dataset_root": str(args.dataset_root), "triplets": str(args.triplets),
        "image_size": args.image_size, "last_blocks": args.last_blocks, "lora_target": targets,
        "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout,
        "temperature": args.temperature, "lr": args.lr, "weight_decay": args.weight_decay,
        "batch_size": args.batch_size, "images_per_batch": args.batch_size * 3,
        "start_step": args.start_step, "additional_steps": args.steps, "end_step": end_step,
        "checkpoints": checkpoints, "seed": args.seed, "ema_decay": args.ema_decay,
        "val_fold": -1, "loss": "symmetric_cross_domain_multi_positive_infonce",
        "loss_definition": "mean over same-SKU positive log probabilities, then valid queries per direction; equal mean of AOI->05 and 05->AOI",
        "same_domain_loss_weight": 0.0,
        "unmatched_gallery_policy": "candidate in AOI->05 denominator; excluded from 05->AOI query average",
        "augmentation": {"horizontal_flip_probability": 0.5, "strong_augmentation": True,
                         "implementation": "OpenCV decode + Albumentations cached variants",
                         "resize": "RGB; white aspect-preserving bicubic pad; ImageNet normalization"},
        "image_cache": image_cache.metadata,
        "comparison_caveat": "User requested batch=32 and lr=2e-4; historical strong-augmentation run used batch=8 and lr=1e-4. Equal updates do not imply equal sample exposure.",
        "optimizer_state": "fresh AdamW, matching the previous augmentation continuation; initializer contains EMA LoRA tensors only",
        "init_adapter_sha256": sha256(args.init_adapter), "weights_sha256": sha256(args.weights),
        "triplets_sha256": sha256(args.triplets),
        "source_sha256": {Path(path).name: sha256(path) for path in
                          (__file__, Path(__file__).with_name("cross_domain_infonce.py"),
                           Path(__file__).with_name("strong_image_cache.py"),
                           Path(__file__).with_name("training_utils.py"),
                           Path(__file__).with_name("train_lora_supcon.py"))},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "timm": timm.__version__, "numpy": np.__version__, "cuda": torch.version.cuda},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "config.json", config)
    write_json(args.output / "status.json", {"status": "running", "global_step": args.start_step})
    print(json.dumps({"status": "started", "train_rows": len(rows), "config": config}, ensure_ascii=False), flush=True)
    losses, checkpoint_meta = [], []
    seen_aoi, seen_triplets = set(), set()
    successful_updates, attempts, consecutive_skips = 0, 0, 0
    start_time = time.perf_counter()
    with (args.output / "training.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        while successful_updates < args.steps:
            attempts += 1
            global_step = args.start_step + successful_updates + 1
            batch_rows = choose_batch(rows, args.batch_size, rng)
            images, labels = image_cache.make_batch(batch_rows, args.seed + global_step)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                features = encode(model, images)
                loss = cross_domain_infonce(features, labels, args.temperature)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"non-finite loss at global step {global_step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if not math.isfinite(grad_norm):
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                consecutive_skips += 1
                log.write(json.dumps({"status": "gradient_overflow", "global_step": global_step, "attempt": attempts}) + "\n")
                if consecutive_skips >= 100:
                    raise RuntimeError("100 consecutive non-finite gradient attempts")
                continue
            scaler.step(optimizer)
            scaler.update()
            consecutive_skips = 0
            successful_updates += 1
            losses.append(float(loss.detach()))
            for row in batch_rows:
                seen_aoi.add(row["anchor_path"])
                seen_triplets.add((row["anchor_path"], row["positive_path"], row["negative_path"]))
            with torch.no_grad():
                current = adapter_state(model)
                for name in ema:
                    ema[name].mul_(args.ema_decay).add_(current[name], alpha=1 - args.ema_decay)
            global_step = args.start_step + successful_updates
            elapsed = time.perf_counter() - start_time
            if global_step in checkpoints:
                checkpoint_dir = args.output / f"step_{global_step:06d}" / "ema"
                save_adapter(ema, checkpoint_dir)
                checkpoint_meta.append({"global_step": global_step, "additional_step": successful_updates,
                                        "adapter": str((checkpoint_dir / "lora_increment.pt").relative_to(args.output)),
                                        "sha256": sha256(checkpoint_dir / "lora_increment.pt"),
                                        "loss": losses[-1], "elapsed_seconds": elapsed})
            if successful_updates == 1 or successful_updates % 200 == 0 or successful_updates == args.steps:
                record = {"status": "running", "global_step": global_step, "additional_step": successful_updates,
                          "attempts": attempts, "skipped_updates": attempts - successful_updates,
                          "loss": losses[-1], "loss_mean_last_200": float(np.mean(losses[-200:])),
                          "grad_norm": grad_norm, "elapsed_seconds": elapsed,
                          "eta_seconds": elapsed / successful_updates * (args.steps - successful_updates),
                          "unique_aoi_seen": len(seen_aoi), "unique_triplets_seen": len(seen_triplets)}
                log.write(json.dumps(record) + "\n")
                write_json(args.output / "status.json", record)
                print(json.dumps(record), flush=True)
    if successful_updates != args.steps or len(checkpoint_meta) != len(checkpoints):
        raise RuntimeError("training/checkpoint count mismatch")
    for name, tensor in ema.items():
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"non-finite final EMA tensor: {name}")
    elapsed = time.perf_counter() - start_time
    summary = {"status": "passed", **config, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "amp": amp, "train_rows": len(rows), "validation_rows": 0,
               "successful_updates": successful_updates, "attempts": attempts,
               "skipped_updates": attempts - successful_updates,
               "trainable_parameters": sum(parameter.numel() for parameter in trainable),
               "elapsed_seconds": elapsed, "seconds_per_step": elapsed / successful_updates,
               "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else None,
               "loss_first": losses[0], "loss_last": losses[-1],
               "unique_aoi_seen": len(seen_aoi), "unique_triplets_seen": len(seen_triplets),
               "successful_triplet_draws": successful_updates * args.batch_size,
               "checkpoints": checkpoint_meta,
               "note": "Strong augmentation with symmetric cross-domain InfoNCE. All fixed checkpoints are evaluated after training; no holdout-driven early stopping or tuning."}
    write_json(args.output / "summary.json", summary)
    write_json(args.output / "status.json", {"status": "passed", "global_step": end_step, "elapsed_seconds": elapsed})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
