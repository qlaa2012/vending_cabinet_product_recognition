"""Train one YOLO26m with a P3/P4 motion side branch on the fixed ROI split.

RGB images and labels come from the existing six-class export. Only motion PNGs
are additional data. Geometric augmentation transforms RGB, motion and boxes
together; photometric augmentation touches RGB alone.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("Cylinder", "Cuboid", "Pouch", "Flat_Pack", "Irregular", "Phone")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Existing RGB six-class dataset.yaml")
    p.add_argument("--motion-root", type=Path, required=True, help="Directory with train/val/test/test_external PNGs")
    p.add_argument("--model", type=Path, required=True, help="Official pretrained or previous motion-model .pt")
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--stage", choices=("strong", "weak"), required=True,
                   help="Geometric strength only; mosaic is disabled for paired motion")
    p.add_argument("--photo-profile", choices=("none", "light", "light_wb",
                                                "light_shadow", "light_sensor", "strong", "weak"),
                   help="RGB-only photometric augmentation; defaults to stage")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="0")
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--fraction", type=float, default=1.0, help="Training image fraction; keep 1.0 for final runs")
    p.add_argument("--geometry-profile", choices=("standard", "wider"), default="standard",
                   help="Wider synchronized affine geometry ablation")
    p.add_argument("--lr0", type=float)
    p.add_argument("--save-completed-period", type=int, default=10)
    p.add_argument("--save-completed-start", type=int, default=0,
                   help="First completed epoch eligible for periodic checkpoints")
    p.add_argument("--check-only", action="store_true", help="Validate paired data and one augmented sample without training")
    p.add_argument("--audit-augmentation", action="store_true",
                   help="Check paired geometric transforms and RGB-only photometric transforms")
    p.add_argument("--eval-only", action="store_true", help="Evaluate an existing motion checkpoint")
    p.add_argument("--eval-split", choices=("val", "test"), default="test")
    p.add_argument("--motion-test-subdir", default="test",
                   help="Use test_external when evaluating the external-only RGB export")
    p.add_argument("--motion-mode", choices=("real", "zero", "shifted"), default="real",
                   help="Evaluation ablation: genuine, absent, or spatially misaligned motion")
    args = p.parse_args()
    if args.epochs <= 0 or args.batch <= 0 or args.workers < 0:
        p.error("epochs/batch must be positive and workers nonnegative")
    if not 0 < args.fraction <= 1:
        p.error("fraction must be in (0, 1]")
    if args.save_completed_period < 0 or args.save_completed_start < 0:
        p.error("save-completed-period/start must be nonnegative")
    if args.photo_profile is None:
        args.photo_profile = args.stage
    if args.name != Path(args.name).name or args.name in ("", ".", ".."):
        p.error("name must be one directory name")
    data, motion_root = args.data.resolve(), args.motion_root.resolve()
    if not data.is_file() or not motion_root.is_dir() or not args.model.is_file():
        p.error("data, motion-root or model path missing")
    if (args.project / args.name).exists() and not (args.check_only or args.audit_augmentation):
        p.error("run directory already exists; choose a new name")
    if sum((args.check_only, args.audit_augmentation, args.eval_only)) > 1:
        p.error("Choose only one of --check-only, --audit-augmentation and --eval-only")
    if not args.eval_only and args.motion_mode != "real":
        p.error("--motion-mode zero/shifted applies only to --eval-only")

    import cv2
    import numpy as np
    import torch
    import albumentations as A
    from ultralytics import YOLO
    from ultralytics.data.augment import Compose, Format, LetterBox, Mosaic, RandomPerspective
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import unwrap_model
    from motion_fusion_model import MotionFusionDetectionModel

    def image_files(split):
        return sorted((data.parent / "images" / split).glob("*.jpg"))

    def motion_split(split):
        return args.motion_test_subdir if split == "test" else split

    counts = {}
    missing_by_split = {}
    image_names_by_split = {}
    for split in ((args.eval_split,) if args.eval_only else ("train", "val", "test")):
        images = image_files(split)
        if not images:
            raise ValueError(f"Empty {split}: {data.parent}")
        image_names_by_split[split] = {image.name for image in images}
        labels = data.parent / "labels" / split
        missing_labels = [image.name for image in images if not (labels / f"{image.stem}.txt").is_file()]
        if missing_labels:
            raise FileNotFoundError(f"{split}: {len(missing_labels)} missing labels, first={missing_labels[:3]}")
        missing_by_split[split] = {image.name for image in images
                                   if not (motion_root / motion_split(split) / f"{image.stem}.png").is_file()}
        counts[split] = len(images) - len(missing_by_split[split])
    # A paired dataset may omit rigorously unaligned source frames. In that
    # case an explicit train/val manifest is required instead of silent reuse.
    paired_manifest = motion_root.parent / "case_manifest.csv"
    if paired_manifest.exists():
        import csv
        with paired_manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        paired_counts = {split: sum(r["split"] == motion_split(split)
                                    and r["motion_status"] in ("ok", "warmup_no_history")
                                    for r in rows) for split in counts}
        expected_missing = {split: {r["image"] for r in rows if r["split"] == motion_split(split)
                                    and r["image"] in image_names_by_split[split]
                                    and r["motion_status"] not in ("ok", "warmup_no_history")}
                            for split in counts}
        if expected_missing != missing_by_split:
            raise ValueError("Missing motion PNGs do not match the manifest's alignment failures")
        if paired_counts != counts:
            raise ValueError(f"RGB snapshot and motion maps differ: RGB={counts} motion={paired_counts}. "
                             "Use the paired dataset manifest/filtered RGB export for training.")

    class ZeroMotionPerspective(RandomPerspective):
        def apply_image(self, labels, params=None):
            img, matrix, size = labels["img"], params["M"], params["size"]
            if img.shape[2] != 4:
                raise ValueError("Expected B,G,R,M affine input")
            border = (114, 114, 114, 0)
            img = (cv2.warpPerspective(img, matrix, dsize=size, borderValue=border)
                   if self.perspective else cv2.warpAffine(img, matrix[:2], dsize=size, borderValue=border))
            labels["img"] = img
            labels["resized_shape"] = img.shape[:2]
            return labels

    class ZeroMotionLetterBox(LetterBox):
        def apply_image(self, labels, params):
            result = super().apply_image(labels, params)
            img = result["img"]
            if img.shape[2] != 4:
                raise ValueError("Expected B,G,R,M letterbox input")
            top, bottom, left, right = (params[k] for k in ("top", "bottom", "left", "right"))
            if top:
                img[:top, :, 3] = 0
            if bottom:
                img[-bottom:, :, 3] = 0
            if left:
                img[:, :left, 3] = 0
            if right:
                img[:, -right:, 3] = 0
            return result

    def patch_padding(transform, seen=None):
        seen = set() if seen is None else seen
        if id(transform) in seen:
            return
        seen.add(id(transform))
        if isinstance(transform, Mosaic):
            if transform.p:
                raise ValueError("Mosaic must be disabled for paired motion training")
        if isinstance(transform, RandomPerspective):
            transform.__class__ = ZeroMotionPerspective
        elif isinstance(transform, LetterBox):
            transform.__class__ = ZeroMotionLetterBox
        for child in getattr(transform, "transforms", ()):
            patch_padding(child, seen)
        for name in ("pre_transform",):
            child = getattr(transform, name, None)
            if child is not None:
                patch_padding(child, seen)

    class MotionFormat(Format):
        photo_profile = "none"

        def _format_img(self, img):
            if img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f"Expected B,G,R,M pixels, got {img.shape}")
            if self.photo_profile != "none":
                img = img.copy()
                rgb = img[:, :, :3]
                strong = self.photo_profile == "strong"
                if random.random() < (0.60 if strong else 0.40 if self.photo_profile.startswith("light") else 0.30):
                    if random.random() < 0.5:
                        alpha = random.uniform(0.85, 1.15) if strong else random.uniform(0.94, 1.06)
                        beta = random.uniform(-36, 36) if strong else random.uniform(-13, 13)
                        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                    else:
                        gamma = random.uniform(0.85, 1.15) if strong else random.uniform(0.95, 1.05)
                        table = np.clip((np.arange(256) / 255.0) ** gamma * 255, 0, 255).astype(np.uint8)
                        rgb = cv2.LUT(rgb, table)
                if not self.photo_profile.startswith("light") and random.random() < (0.15 if strong else 0.05):
                    if random.random() < 0.5:
                        rgb = cv2.GaussianBlur(rgb, (3, 3), random.uniform(0.15, 0.8))
                    else:
                        kernel = np.zeros((3, 3), dtype=np.float32)
                        kernel[random.randrange(3), :] = 1 / 3
                        rgb = cv2.filter2D(rgb, -1, kernel)
                if strong and random.random() < 0.10:
                    ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, random.randint(75, 95)])
                    if ok:
                        rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if self.photo_profile == "light_wb" and random.random() < 0.35:
                    shift = random.uniform(-0.09, 0.09)
                    gains = np.array([1.0 + shift, 1.0, 1.0 - shift], dtype=np.float32)
                    rgb = np.clip(rgb.astype(np.float32) * gains, 0, 255).astype(np.uint8)
                if self.photo_profile == "light_shadow" and random.random() < 0.35:
                    height, width = rgb.shape[:2]
                    center_x, center_y = random.uniform(0, width), random.uniform(0, height)
                    radius_x = random.uniform(0.25, 0.55) * width
                    radius_y = random.uniform(0.25, 0.55) * height
                    yy, xx = np.ogrid[:height, :width]
                    mask = np.exp(-0.5 * (((xx - center_x) / radius_x) ** 2
                                          + ((yy - center_y) / radius_y) ** 2))
                    amplitude = random.uniform(0.10, 0.25)
                    direction = -1 if random.random() < 0.7 else 1
                    factor = 1 + direction * amplitude * mask
                    rgb = np.clip(rgb.astype(np.float32) * factor[:, :, None], 0, 255).astype(np.uint8)
                if self.photo_profile == "light_sensor" and random.random() < 0.35:
                    if random.random() < 0.5:
                        ok, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, random.randint(82, 96)])
                        if ok:
                            rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    else:
                        noise = np.random.normal(0, random.uniform(2, 5), rgb.shape)
                        rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                img[:, :, :3] = rgb
            return torch.from_numpy(np.ascontiguousarray(img[:, :, [2, 1, 0, 3]].transpose(2, 0, 1)))

    class MotionDataset(YOLODataset):
        format_class = MotionFormat

        def __init__(self, *a, photo_profile="none", **kw):
            self.format_class = type("ConfiguredMotionFormat", (MotionFormat,), {"photo_profile": photo_profile})
            super().__init__(*a, **kw)
            self.cv2_flag = cv2.IMREAD_COLOR

        def get_img_files(self, img_path):
            files = super().get_img_files(img_path)
            return [f for f in files if (motion_root / motion_split(Path(f).parent.name)
                                         / f"{Path(f).stem}.png").is_file()]

        def load_image(self, i, rect_mode=True, resize_short=False):
            rgb, original_hw, resized_hw = super().load_image(i, rect_mode, resize_short)
            split, stem = Path(self.im_files[i]).parent.name, Path(self.im_files[i]).stem
            path = motion_root / motion_split(split) / f"{stem}.png"
            motion = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if motion is None:
                raise FileNotFoundError(path)
            if motion.shape != rgb.shape[:2]:
                motion = cv2.resize(motion, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            if args.eval_only and args.motion_mode == "zero":
                motion = np.zeros_like(motion)
            elif args.eval_only and args.motion_mode == "shifted":
                motion = np.roll(motion, shift=(motion.shape[0] // 3, motion.shape[1] // 3), axis=(0, 1))
            return np.dstack((rgb, motion)), original_hw, resized_hw

        def build_transforms(self, hyp):
            transforms = super().build_transforms(hyp)
            patch_padding(transforms)
            return transforms

    def build_dataset(hyp, img_path, batch, data_dict, mode, stride, rect=False):
        return MotionDataset(img_path=img_path, imgsz=hyp.imgsz, batch_size=batch,
                             augment=mode == "train", hyp=hyp, rect=rect, cache=None,
                             single_cls=False, stride=stride, pad=0.5 if mode == "val" else 0,
                             prefix=f"{mode}: ", task="detect", classes=None,
                             data=data_dict, fraction=args.fraction if mode == "train" else 1.0,
                             photo_profile=args.photo_profile if mode == "train" else "none")

    class MotionValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return build_dataset(self.args, img_path, batch, self.data, mode, self.stride, rect=True)

        def plot_val_samples(self, batch, ni):
            return

        def plot_predictions(self, batch, preds, ni):
            return

    class FusionTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return build_dataset(self.args, img_path, batch, self.data, mode, stride, rect=mode == "val")

        def get_validator(self):
            from copy import copy
            return MotionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = self.set_model_names_for_load(
                MotionFusionDetectionModel(cfg=cfg, nc=self.data["nc"], verbose=verbose and RANK == -1))
            if weights:
                model.load(weights)
            return model

        def preprocess_batch(self, batch):
            if batch["img"].shape[1] != 4:
                raise ValueError("Expected paired RGB+motion input")
            return super().preprocess_batch(batch)

        def plot_training_samples(self, batch, ni):
            return

    if args.check_only:
        import yaml
        data_dict = yaml.safe_load(data.read_text(encoding="utf-8"))
        if tuple(data_dict["names"].values()) != CLASSES:
            raise ValueError(f"Wrong class order: {data_dict['names']}")
        from ultralytics.cfg import DEFAULT_CFG
        from ultralytics.utils import IterableSimpleNamespace
        profile = ((0.0, 6.0, 0.065, 0.30, 0.30) if args.geometry_profile == "wider"
                   else (0.0, 4.0, 0.045, 0.20, 0.25)) if args.stage == "strong" else (0.0, 3.0, 0.035, 0.15, 0.20)
        hyp = IterableSimpleNamespace(**{**vars(DEFAULT_CFG), "imgsz": 640, "mosaic": profile[0],
                                       "degrees": profile[1], "translate": profile[2],
                                       "scale": profile[3], "fliplr": profile[4],
                                       "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
                                       "augmentations": [A.to_dict(A.NoOp(p=1.0))]})
        sample = build_dataset(hyp, str(data.parent / "images/train"), 1, data_dict, "train", 32)
        item = sample[0]
        if tuple(item["img"].shape) != (4, 640, 640):
            raise AssertionError(item["img"].shape)
        if not sample.transforms:
            raise AssertionError("Missing training transforms")
        print(json.dumps({"counts": counts, "sample_shape": list(item["img"].shape),
                          "motion_min": int(item["img"][3].min()), "motion_max": int(item["img"][3].max()),
                          "mosaic": 0.0,
                          "stage": args.stage}, ensure_ascii=False), flush=True)
        return

    if args.audit_augmentation:
        import yaml
        from ultralytics.cfg import DEFAULT_CFG
        from ultralytics.utils import IterableSimpleNamespace

        data_dict = yaml.safe_load(data.read_text(encoding="utf-8"))
        if tuple(data_dict["names"].values()) != CLASSES:
            raise ValueError(f"Wrong class order: {data_dict['names']}")
        hyp = IterableSimpleNamespace(**{**vars(DEFAULT_CFG), "imgsz": 640,
                                       "mosaic": 0.0, "degrees": 6.0 if args.geometry_profile == "wider" else 4.0,
                                       "translate": 0.065 if args.geometry_profile == "wider" else 0.045,
                                       "scale": 0.30 if args.geometry_profile == "wider" else 0.20,
                                       "fliplr": 1.0, "flipud": 0.0,
                                       "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0,
                                       "augmentations": [A.to_dict(A.NoOp(p=1.0))]})
        original_profile = args.photo_profile
        args.photo_profile = "none"
        cases = {}
        try:
            for name, mosaic in (("affine_flip", 0.0),):
                hyp.mosaic = mosaic
                sample = build_dataset(hyp, str(data.parent / "images/train"), 1,
                                       data_dict, "train", 32)
                original_load = sample.load_image

                def paired_load(index, rect_mode=True, resize_short=False):
                    pixels, original_hw, resized_hw = original_load(index, rect_mode, resize_short)
                    height, width = pixels.shape[:2]
                    marker = np.clip(40 + np.arange(height)[:, None] // 8
                                     + np.arange(width)[None, :] // 8, 1, 220).astype(np.uint8)
                    return np.repeat(marker[:, :, None], 4, axis=2), original_hw, resized_hw

                sample.load_image = paired_load
                checked_pixels = 0
                checked_boxes = 0
                for index in range(8):
                    item = sample[index]
                    pixels = item["img"]
                    if tuple(pixels.shape) != (4, 640, 640):
                        raise AssertionError(f"{name}: image shape {tuple(pixels.shape)}")
                    occupied = torch.from_numpy(cv2.erode(
                        (pixels[3].numpy() > 0).astype(np.uint8),
                        np.ones((15, 15), dtype=np.uint8))) > 0
                    mismatches = int((pixels[2][occupied] != pixels[3][occupied]).sum())
                    if not occupied.any() or mismatches / int(occupied.sum()) > 0.0005:
                        raise AssertionError(f"{name}: RGB/motion geometry mismatch "
                                             f"{mismatches}/{int(occupied.sum())} interior pixels")
                    boxes = item["bboxes"]
                    if not torch.isfinite(boxes).all() or (boxes < 0).any() or (boxes > 1).any():
                        raise AssertionError(f"{name}: invalid transformed boxes")
                    checked_pixels += int(occupied.sum())
                    checked_boxes += len(boxes)
                cases[name] = {"images": 8, "matched_pixels": checked_pixels,
                               "valid_boxes": checked_boxes}

            marker = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64).astype(np.uint8)
            image = np.repeat(marker[:, :, None], 4, axis=2)
            formatter = MotionFormat.__new__(MotionFormat)
            formatter.photo_profile = args.photo_profile if args.photo_profile != "none" else "light"
            changed = 0
            for _ in range(32):
                result = formatter._format_img(image)
                if not torch.equal(result[3], torch.from_numpy(marker)):
                    raise AssertionError("RGB photometric transform modified motion channel")
                changed += int(not torch.equal(result[0], result[3]))
            if not changed:
                raise AssertionError("RGB photometric transform was never applied")
            print(json.dumps({"geometric": cases, "photo_trials": 32,
                              "rgb_changed_trials": changed, "motion_changed_trials": 0},
                             ensure_ascii=False), flush=True)
        finally:
            args.photo_profile = original_profile
        return

    if args.eval_only:
        metrics = YOLO(str(args.model.resolve())).val(
            validator=MotionValidator, data=str(data), split=args.eval_split,
            imgsz=640, batch=min(args.batch, 8), workers=args.workers, device=args.device,
            conf=0.001, iou=0.7, plots=False, save_txt=True, save_conf=True,
            project=str(args.project.resolve()), name=args.name, exist_ok=False)
        sys.path.insert(0, str(ROOT / "product_capture/scripts"))
        from evaluate_roi_group_dedup import dedup, measures, read_boxes
        labels = data.parent / "labels" / args.eval_split
        gt = {path.stem: read_boxes(path) for path in labels.glob("*.txt")
              if (motion_root / motion_split(args.eval_split) / f"{path.stem}.png").is_file()}
        predictions = {stem: read_boxes(Path(metrics.save_dir) / "labels" / f"{stem}.txt", True)
                       for stem in gt}
        post = {stem: dedup(boxes)[0] for stem, boxes in predictions.items()}
        result = {"model": str(args.model.resolve()), "dataset": str(data),
                  "motion_root": str(motion_root), "split": args.eval_split,
                  "motion_mode": args.motion_mode,
                  "images": len(gt), "six_class_map50": float(metrics.box.map50),
                  "six_class_map50_95": float(metrics.box.map),
                  "raw": {kind: measures(predictions, gt, kind) for kind in ("product", "phone")},
                  "group_dedup": {kind: measures(post, gt, kind) for kind in ("product", "phone")}}
        (Path(metrics.save_dir) / "motion_eval_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    model = YOLO(str(args.model.resolve()))
    strong = args.stage == "strong"
    geometry = (0.30, 6.0, 0.065, 0.30) if args.geometry_profile == "wider" else (0.25, 4.0, 0.045, 0.20)
    kwargs = dict(data=str(data), project=str(args.project.resolve()), name=args.name, exist_ok=False,
                  epochs=args.epochs, imgsz=640, batch=args.batch, nbs=64, workers=args.workers,
                  fraction=args.fraction,
                  device=args.device, seed=args.seed, deterministic=True, patience=0,
                  optimizer="AdamW", lr0=args.lr0 if args.lr0 is not None else (0.001 if strong else 0.0002),
                  lrf=0.1, warmup_epochs=3.0 if strong else 1.0,
                  mosaic=0.0, close_mosaic=0,
                  mixup=0.0, cutmix=0.0, copy_paste=0.0, erasing=0.0,
                  fliplr=geometry[0] if strong else 0.20, flipud=0.0,
                  degrees=geometry[1] if strong else 3.0, translate=geometry[2] if strong else 0.035,
                  scale=geometry[3] if strong else 0.15, shear=0.0, perspective=0.0,
                  hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
                  augmentations=[A.to_dict(A.NoOp(p=1.0))], plots=False, cache=False,
                  amp=True, val=True, save=True, save_period=-1)

    if args.save_completed_period:
        def save_completed(trainer):
            epoch = int(trainer.epoch) + 1
            if epoch < args.save_completed_start or epoch % args.save_completed_period:
                return
            source = Path(trainer.last)
            target = source.parent / f"completed_epoch{epoch}.pt"
            temporary = source.parent / f".{target.name}.tmp"
            shutil.copy2(source, temporary)
            temporary.replace(target)
            print(f"[checkpoint] {target}", flush=True)
        model.add_callback("on_model_save", save_completed)


    print(f"[train] stage={args.stage} photo={args.photo_profile} geometry={args.geometry_profile} model={args.model} data={data} motion={motion_root} "
          f"counts={counts} lr0={kwargs['lr0']} batch={args.batch} nbs=64", flush=True)
    model.train(trainer=FusionTrainer, **kwargs)
    run = args.project.resolve() / args.name
    (run / "motion_training_metadata.json").write_text(json.dumps({
        "model": str(args.model.resolve()), "data": str(data), "motion_root": str(motion_root),
        "counts": counts, "stage": args.stage, "photo_profile": args.photo_profile,
        "geometry_profile": args.geometry_profile,
        "save_completed_start": args.save_completed_start,
        "train_kwargs": {k: v for k, v in kwargs.items()
                                                          if isinstance(v, (str, int, float, bool))}
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
