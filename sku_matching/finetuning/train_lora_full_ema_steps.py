# -*- coding: utf-8 -*-
"""Train one full-data LoRA trajectory and save EMA checkpoints at fixed steps.

The run deliberately has no validation fold.  All checkpoints share one
training trajectory so the step sweep measures convergence rather than adding
seed or data-order variation between independently trained models.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from safetensors.torch import load_file
from training_utils import adapter_state, parse_checkpoints, save_adapter

from train_lora_supcon import (
    MODEL_NAME,
    choose_batch,
    encode,
    inject_lora,
    make_batch,
    read_rows,
    supervised_contrastive_loss,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets/min_dataset_UBao_37102020"
DEFAULT_TRIPLETS = ROOT / "config/aoi_finetune_v1/train_triplets.csv"
DEFAULT_WEIGHTS = ROOT / "artifacts/weights/dinov3_vits16_lvd1689m.safetensors"
DEFAULT_OUTPUT = ROOT / "runs/lora_full_ema_steps_16000"
DEFAULT_CHECKPOINTS = "2000,4000,6000,8000,12000,16000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--triplets", type=Path, default=DEFAULT_TRIPLETS)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--checkpoints", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--last-blocks", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--ema-start-step", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    args.dataset_root = args.dataset_root.resolve()
    args.triplets = args.triplets.resolve()
    args.weights = args.weights.resolve()
    args.output = args.output.resolve()
    checkpoints = parse_checkpoints(args.checkpoints, args.steps)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for path in (args.dataset_root, args.triplets, args.weights):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output}")
    if args.ema_start_step <= 0 or args.ema_start_step > args.steps:
        raise ValueError("ema-start-step must be in [1, steps]")
    if not 0 < args.ema_decay < 1:
        raise ValueError("ema-decay must be in (0, 1)")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    rows = read_rows(args.triplets)
    if len(rows) != 77290:
        raise ValueError(f"unexpected triplet inventory: {len(rows)}")
    model = timm.create_model(MODEL_NAME, pretrained=False, img_size=args.image_size,
                              num_classes=0, global_pool="token")
    model.load_state_dict(load_file(str(args.weights), device="cpu"), strict=True)
    targets = inject_lora(model, args.last_blocks, args.rank, args.alpha, args.dropout)
    model.to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256)
    rng = random.Random(args.seed)
    ema = None
    losses = []
    successful_updates = 0
    checkpoint_set = set(checkpoints)
    checkpoint_meta = []
    start_time = time.perf_counter()
    # Count optimizer updates, rather than loop iterations. A non-finite
    # gradient is skipped; it must not silently remove a requested checkpoint.
    attempts = 0
    while successful_updates < args.steps:
        attempts += 1
        batch_rows = choose_batch(rows, args.batch_size, rng)
        images, labels = make_batch(batch_rows, args.dataset_root, device, args.image_size,
                                    args.seed + attempts, mean, std)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            features = encode(model, images)
            loss = supervised_contrastive_loss(features, labels, args.temperature)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        if not math.isfinite(grad_norm):
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            continue
        scaler.step(optimizer)
        scaler.update()
        successful_updates += 1
        losses.append(float(loss.detach()))
        if successful_updates >= args.ema_start_step:
            current = adapter_state(model)
            if ema is None:
                ema = {name: value.clone() for name, value in current.items()}
            else:
                for name in ema:
                    ema[name].mul_(args.ema_decay).add_(current[name], alpha=1 - args.ema_decay)
        if successful_updates in checkpoint_set:
            if ema is None:
                raise RuntimeError("EMA has not started at checkpoint")
            checkpoint_dir = args.output / f"step_{successful_updates:06d}" / "ema"
            save_adapter(ema, checkpoint_dir)
            checkpoint_meta.append({
                "step": successful_updates,
                "adapter": str((checkpoint_dir / "lora_increment.pt").relative_to(args.output)),
                "loss": losses[-1],
                "elapsed_seconds": time.perf_counter() - start_time,
            })
            print(json.dumps({"checkpoint": successful_updates, "loss": losses[-1],
                              "adapter": str(checkpoint_dir / "lora_increment.pt")}, ensure_ascii=False), flush=True)
        if successful_updates == 1 or successful_updates % 200 == 0:
            print(json.dumps({"step": successful_updates, "attempts": attempts,
                              "loss": losses[-1] if losses else None,
                              "grad_norm": grad_norm}), flush=True)

    if successful_updates != args.steps or len(checkpoint_meta) != len(checkpoints):
        raise RuntimeError(f"training ended at {successful_updates}; checkpoints={len(checkpoint_meta)}/{len(checkpoints)}")
    elapsed = time.perf_counter() - start_time
    config = {
        "model": MODEL_NAME, "weights": str(args.weights), "dataset_root": str(args.dataset_root),
        "triplets": str(args.triplets), "image_size": args.image_size,
        "last_blocks": args.last_blocks, "lora_target": targets, "rank": args.rank,
        "alpha": args.alpha, "dropout": args.dropout, "temperature": args.temperature,
        "lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size,
        "steps": args.steps, "checkpoints": checkpoints, "val_fold": -1, "seed": args.seed,
        "ema_decay": args.ema_decay, "ema_start_step": args.ema_start_step,
    }
    summary = {"status": "passed", **config, "device": str(device),
               "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
               "amp": amp, "train_rows": len(rows), "validation_rows": 0,
               "successful_updates": successful_updates, "attempts": attempts,
               "trainable_parameters": sum(parameter.numel() for parameter in trainable),
               "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
               "elapsed_seconds": elapsed, "seconds_per_step": elapsed / args.steps,
               "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
               "checkpoints": checkpoint_meta,
               "note": "One full-data trajectory; EMA starts at step 1. No validation fold. The existing 1494-image holdout is evaluated only after all checkpoints are produced."}
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
