"""Paired RGB versus RGB+adjacent-frame-motion pilot for six-class YOLO.

Run in the WSL wsl_imgseg environment. The source snapshots are read-only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PILOT = Path(__file__).resolve().parent / 'exp2_pilot_20261130_v3'
OUTPUT = Path(__file__).resolve().parent / 'paired_exp2_20261130'
NAMES = ('Cylinder', 'Cuboid', 'Pouch', 'Flat_Pack', 'Irregular', 'Phone')
SPLITS = ('train', 'val', 'test', 'test_external')


def source_path(raw: str) -> Path:
    # The manifest was written on Windows. Its root can differ in WSL.
    normalized = raw.replace('\\', '/')
    marker = '/product_capture/'
    if marker not in normalized:
        raise ValueError(f'No project-relative path: {raw}')
    return ROOT / 'product_capture' / normalized.split(marker, 1)[1]


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare() -> None:
    import cv2
    with (PILOT / 'case_manifest.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    usable = [r for r in rows if r['motion_status'] in ('ok', 'warmup_no_history')]
    if len(usable) != 2002:
        raise ValueError(f'Expected 2002 paired samples, found {len(usable)}')
    counts = Counter(r['split'] for r in usable)
    if dict(counts) != {'train': 948, 'val': 198, 'test': 397, 'test_external': 459}:
        raise ValueError(f'Unexpected split: {counts}')
    for r in usable:
        rgb, label, motion = (source_path(r[k]) for k in ('rgb_path', 'label_path', 'motion_path'))
        if not all(p.is_file() for p in (rgb, label, motion)):
            raise FileNotFoundError((rgb, label, motion))
        rgb_img = cv2.imread(str(rgb), cv2.IMREAD_COLOR)
        motion_img = cv2.imread(str(motion), cv2.IMREAD_GRAYSCALE)
        if rgb_img is None or motion_img is None or rgb_img.shape[:2] != motion_img.shape:
            raise ValueError(f'Missing/misaligned input for {r["image"]}')
        split = r['split']
        name = Path(r['image']).stem
        link(rgb, OUTPUT / 'rgb/images' / split / r['image'])
        link(label, OUTPUT / 'rgb/labels' / split / f'{name}.txt')
        rgba_path = OUTPUT / 'rgba/images' / split / f'{name}.png'
        rgba_path.parent.mkdir(parents=True, exist_ok=True)
        if not rgba_path.is_file():
            import numpy as np
            rgba = np.dstack((rgb_img, motion_img))  # B,G,R,M; formatter emits R,G,B,M.
            if not cv2.imwrite(str(rgba_path), rgba, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise IOError(rgba_path)
        link(label, OUTPUT / 'rgba/labels' / split / f'{name}.txt')
    for kind, channels in [('rgb', 3), ('rgba', 4)]:
        p = OUTPUT / kind
        lines = [f'path: {p.as_posix()}', 'train: images/train', 'val: images/val',
                 'test: images/test', f'channels: {channels}', 'names:']
        lines.extend(f'  {i}: {n}' for i, n in enumerate(NAMES))
        (p / 'dataset.yaml').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUTPUT / 'paired_summary.json').write_text(json.dumps({'counts': counts, 'source': str(PILOT),
        'excluded_alignment_failed': 21, 'warmup_no_history': 2}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[prepared]', OUTPUT, dict(counts), flush=True)


def train(kind: str, epochs: int, batch: int, imgsz: int, seed: int = 20261130,
          name: str | None = None) -> None:
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import Format
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for the paired pilot')
    data = OUTPUT / kind / 'dataset.yaml'
    if not data.is_file():
        raise FileNotFoundError(f'Run prepare first: {data}')

    class FourChannelFormat(Format):
        def _format_img(self, img):
            if img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f'Expected B,G,R,M pixels, got {img.shape}')
            img = np.ascontiguousarray(img[:, :, [2, 1, 0, 3]].transpose(2, 0, 1))
            return torch.from_numpy(img)

    class FourChannelDataset:  # mixin with YOLODataset to preserve base loader behavior
        format_class = FourChannelFormat

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    from ultralytics.data.dataset import YOLODataset
    class MotionDataset(FourChannelDataset, YOLODataset):
        pass

    def build_motion_dataset(args, img_path, batch, data, mode, stride, rect=False):
        return MotionDataset(img_path=img_path, imgsz=args.imgsz, batch_size=batch,
            augment=mode == 'train', hyp=args, rect=rect, cache=None,
            single_cls=False, stride=stride, pad=0.5 if mode == 'val' else 0.0,
            prefix=f'{mode}: ', task='detect', classes=None, data=data, fraction=1.0)

    class MotionValidator(DetectionValidator):
        def build_dataset(self, img_path, mode='val', batch=None):
            return build_motion_dataset(self.args, img_path, batch, self.data, mode, self.stride)

        def plot_val_samples(self, batch, ni):
            return  # generic Ultralytics plotter assumes RGB

        def plot_predictions(self, batch, preds, ni):
            return

    class MotionTrainer(DetectionTrainer):
        def build_dataset(self, img_path, mode='train', batch=None):
            from ultralytics.utils.torch_utils import unwrap_model
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return build_motion_dataset(self.args, img_path, batch, self.data, mode, stride, rect=mode == 'val')

        def get_validator(self):
            from copy import copy
            return MotionValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            conv = model.model[0].conv
            if conv.weight.shape[1] != 4:
                raise ValueError(f'First convolution is not 4-channel: {conv.weight.shape}')
            with torch.no_grad():
                conv.weight[:, 3].zero_()  # matched RGB start, motion branch learns from zero.
            return model

        def plot_training_samples(self, batch, ni):
            return

    model_path = ROOT / 'product_capture/weights/pretrained/yolo26m.pt'
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    model = YOLO(str(model_path))
    run_name = name or f'exp2_{kind}_{epochs}e_seed{seed}'
    # Explicit NoOp suppresses Ultralytics' default Albumentations photometric
    # operators. Those would act on RGB only and change the arm comparison.
    import albumentations as A
    kwargs = dict(data=str(data), project=str(OUTPUT / 'runs'), name=run_name, exist_ok=False,
                  epochs=epochs, imgsz=imgsz, batch=batch, workers=0, device=0, seed=seed,
                  deterministic=True, patience=0, optimizer='AdamW', lr0=0.001, lrf=0.1,
                  warmup_epochs=2.0, nbs=64, mosaic=0.0, mixup=0.0, cutmix=0.0,
                  fliplr=0.2, flipud=0.0, degrees=3.0, translate=0.035, scale=0.15,
                  hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0,
                  augmentations=[A.to_dict(A.NoOp(p=1.0))], plots=False, cache=False,
                  amp=True, val=True, save=True)
    print('[train]', kind, kwargs, flush=True)
    model.train(trainer=MotionTrainer if kind == 'rgba' else None, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'train'])
    parser.add_argument('--kind', choices=['rgb', 'rgba'], default='rgb')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--seed', type=int, default=20261130)
    parser.add_argument('--name', help='Training run name; defaults to kind, epochs and seed')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    else:
        train(args.kind, args.epochs, args.batch, args.imgsz, args.seed, args.name)


if __name__ == '__main__':
    main()
