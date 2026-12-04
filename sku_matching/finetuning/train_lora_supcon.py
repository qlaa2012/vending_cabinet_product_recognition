# -*- coding: utf-8 -*-
"""DINOv3 LoRA + supervised contrastive training.

This is the portable training entry point. It only writes the LoRA adapter;
the frozen DINOv3 checkpoint is loaded separately and is never overwritten.
"""
import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
from perception.sku import inject_lora

DEFAULT_DATASET = ROOT / "datasets/min_dataset_UBao_37102020"
DEFAULT_TRIPLETS = ROOT / "config/aoi_finetune_v1/train_triplets.csv"
DEFAULT_WEIGHTS = ROOT / "artifacts/weights/dinov3_vits16_lvd1689m.safetensors"
DEFAULT_OUTPUT = ROOT / "runs/lora_supcon"
MODEL_NAME = "vit_small_patch16_dinov3.lvd1689m"


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def split_rows(rows, val_fold):
    if val_fold < 0:
        return rows, []
    train = [row for row in rows if int(row["cv_fold"]) != val_fold]
    valid = [row for row in rows if int(row["cv_fold"]) == val_fold]
    if not train or not valid:
        raise ValueError(f"cv_fold={val_fold} produced an empty train or validation split")
    return train, valid


def read_image(dataset_root, relative_path, size, flip, mean, std):
    with (dataset_root / relative_path).open("rb") as handle:
        image = Image.open(handle)
        image = ImageOps.exif_transpose(image).convert("RGB")
    if flip:
        image = ImageOps.mirror(image)
    image = ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=(255, 255, 255))
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - mean) / std


def make_batch(rows, dataset_root, device, size, seed, mean, std):
    rng = random.Random(seed)
    images, labels = [], []
    for row in rows:
        for path_key, label_key in (
            ("anchor_path", "anchor_sku"),
            ("positive_path", "positive_sku"),
            ("negative_path", "negative_sku"),
        ):
            images.append(read_image(dataset_root, row[path_key], size, rng.random() < 0.5, mean, std))
            labels.append(row[label_key])
    return torch.stack(images).to(device, non_blocking=True), labels


def supervised_contrastive_loss(features, labels, temperature):
    features = F.normalize(features.float(), dim=-1)
    logits = features @ features.T / temperature
    eye = torch.eye(len(labels), device=features.device, dtype=torch.bool)
    logits = logits.masked_fill(eye, -torch.inf)
    same = torch.tensor(
        [[left == right for right in labels] for left in labels],
        device=features.device,
        dtype=torch.bool,
    ) & ~eye
    positive_count = same.sum(dim=1)
    valid = positive_count > 0
    if not valid.any():
        raise RuntimeError("batch has no anchor-positive pair")
    log_probability = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    per_sample = log_probability.masked_fill(~same, 0).sum(dim=1) / positive_count.clamp_min(1)
    # Triplet negatives are singleton labels by construction. They remain in
    # the denominator but are not required to have a positive pair themselves.
    return -per_sample[valid].mean()


def encode(model, images):
    tokens = model.forward_features(images)
    return F.normalize(model.forward_head(tokens).float(), dim=-1)


def choose_batch(rows, batch_size, rng):
    if len(rows) >= batch_size:
        return rng.sample(rows, batch_size)
    return [rng.choice(rows) for _ in range(batch_size)]


def run_loss(model, rows, args, device, mean, std, seed):
    rng = random.Random(seed)
    selected = choose_batch(rows, args.batch_size, rng)
    images, labels = make_batch(selected, args.dataset_root, device, args.image_size, seed, mean, std)
    features = encode(model, images)
    loss = supervised_contrastive_loss(features, labels, args.temperature)
    return loss


def save_adapter(model, output):
    adapter = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items() if "lora_" in name}
    torch.save(adapter, output / "lora_increment.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--triplets", type=Path, default=DEFAULT_TRIPLETS)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rows", type=int, default=0, help="debug row limit; 0 uses all rows")
    parser.add_argument("--val-fold", type=int, default=-1, help="0-2 for held-out training fold; -1 disables validation")
    parser.add_argument("--val-batches", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--last-blocks", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261026)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    args.dataset_root = args.dataset_root.resolve()
    args.triplets = args.triplets.resolve()
    args.weights = args.weights.resolve()
    args.output = args.output.resolve()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu or fix the WSL CUDA environment")
    for path in (args.dataset_root, args.triplets, args.weights):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    # Images are decoded and normalized on CPU, then the complete batch is
    # transferred by make_batch. Keeping these constants on CPU avoids a
    # device mismatch during per-image preprocessing.
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

    rows = read_rows(args.triplets)
    if args.rows:
        rows = rows[: args.rows]
    train_rows, val_rows = split_rows(rows, args.val_fold)
    if len(train_rows) < args.batch_size:
        raise ValueError("not enough training triplets for the requested batch size")

    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        img_size=args.image_size,
        num_classes=0,
        global_pool="token",
    )
    model.load_state_dict(load_file(str(args.weights), device="cpu"), strict=True)
    targets = inject_lora(model, args.last_blocks, args.rank, args.alpha, args.dropout)
    model.to(device).train()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=256)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = {
        "model": MODEL_NAME,
        "weights": str(args.weights),
        "dataset_root": str(args.dataset_root),
        "triplets": str(args.triplets),
        "image_size": args.image_size,
        "last_blocks": args.last_blocks,
        "lora_target": targets,
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "temperature": args.temperature,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "val_fold": args.val_fold,
        "seed": args.seed,
    }
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    losses, validation_losses = [], []
    rng = random.Random(args.seed)
    start = time.perf_counter()
    for step in range(1, args.steps + 1):
        batch_rows = choose_batch(train_rows, args.batch_size, rng)
        images, labels = make_batch(batch_rows, args.dataset_root, device, args.image_size, args.seed + step, mean, std)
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
            print(json.dumps({"step": step, "status": "amp_overflow", "grad_norm": grad_norm}), flush=True)
            continue
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))

        record = {"step": step, "steps": args.steps, "loss": losses[-1], "grad_norm": grad_norm}
        if val_rows and (step == 1 or step % args.eval_every == 0 or step == args.steps):
            model.eval()
            with torch.no_grad():
                val_values = [
                    float(run_loss(model, val_rows, args, device, mean, std, args.seed + 100000 + step + index))
                    for index in range(args.val_batches)
                ]
            model.train()
            validation_losses.append(float(np.mean(val_values)))
            record["val_loss"] = validation_losses[-1]
        print(json.dumps(record), flush=True)

    elapsed = time.perf_counter() - start
    save_adapter(model, args.output)
    summary = {
        "status": "passed",
        **config,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "amp": amp,
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": elapsed,
        "seconds_per_step": elapsed / max(args.steps, 1),
        "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 1024 ** 2 if device.type == "cuda" else None,
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "validation_loss_last": validation_losses[-1] if validation_losses else None,
        "output": "lora_increment.pt",
        "note": "After training, re-extract 05/06 features and rebuild SKU centers, shared covariance, and 90% shrinkage before evaluation.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
