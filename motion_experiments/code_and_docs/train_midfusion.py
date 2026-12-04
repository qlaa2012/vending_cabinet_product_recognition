"""Train/test a P3+P4 motion side branch on the Exp 2 paired snapshot."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = Path(__file__).resolve().parent / "paired_exp2_20261130"
SEED = 20261130


def check_equivalence():
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from motion_fusion_model import MotionFusionDetectionModel

    pretrained = YOLO(str(ROOT / "product_capture/weights/pretrained/yolo26m.pt")).model
    fusion = MotionFusionDetectionModel(cfg=deepcopy(pretrained.yaml), nc=80, verbose=False)
    fusion.load(pretrained)
    pretrained.eval()
    fusion.eval()
    torch.manual_seed(SEED)
    rgb = torch.rand(1, 3, 256, 256)
    motion = torch.rand(1, 1, 256, 256)
    with torch.inference_mode():
        reference = pretrained(rgb)
        with_motion = fusion(torch.cat((rgb, motion), 1))
        no_motion = fusion(torch.cat((rgb, torch.zeros_like(motion)), 1))

    def tensors(value):
        if isinstance(value, torch.Tensor):
            return [value]
        if isinstance(value, dict):
            return [t for v in value.values() for t in tensors(v)]
        if isinstance(value, (list, tuple)):
            return [t for v in value for t in tensors(v)]
        return []

    a, b, c = tensors(reference), tensors(with_motion), tensors(no_motion)
    if len(a) != len(b) or len(a) != len(c):
        raise AssertionError((len(a), len(b), len(c)))
    delta_motion = max((x-y).abs().max().item() for x, y in zip(a, b))
    delta_zero = max((x-y).abs().max().item() for x, y in zip(a, c))
    print(f"[equivalence] with_motion={delta_motion:.9g} zero_motion={delta_zero:.9g}")
    if max(delta_motion, delta_zero) > 1e-6:
        raise AssertionError("Zero-initialized fusion changed the pretrained RGB outputs")

    # Compare the exact six-class initialization used by both training arms.
    cfg = deepcopy(pretrained.yaml)
    torch.manual_seed(SEED)
    standard6 = DetectionModel(cfg=deepcopy(cfg), ch=3, nc=6, verbose=False)
    standard6.load(pretrained)
    torch.manual_seed(SEED)
    fusion6 = MotionFusionDetectionModel(cfg=deepcopy(cfg), nc=6, verbose=False)
    fusion6.load(pretrained)
    standard6.eval()
    fusion6.eval()
    with torch.inference_mode():
        standard_output = tensors(standard6(rgb))
        fusion_output = tensors(fusion6(torch.cat((rgb, motion), 1)))
    delta_six = max((x-y).abs().max().item() for x, y in zip(standard_output, fusion_output))
    weights_six = max((x-y).abs().max().item() for (name, x), (name2, y)
                      in zip(standard6.model.state_dict().items(), fusion6.model.state_dict().items())
                      if x.is_floating_point() and name == name2)
    print(f"[six_class] output={delta_six:.9g} rgb_weights={weights_six:.9g}")
    if max(delta_six, weights_six) > 1e-6:
        raise AssertionError("Six-class fusion start differs from RGB start")
    standard6.train()
    fusion6.train()
    with torch.no_grad():
        standard_train_output = tensors(standard6(rgb))
        fusion_train_output = tensors(fusion6(torch.cat((rgb, motion), 1)))
    delta_train = max((x-y).abs().max().item() for x, y in zip(standard_train_output, fusion_train_output))
    print(f"[six_class_train_mode] output={delta_train:.9g}")
    if delta_train > 1e-6:
        raise AssertionError("Training-mode fusion start differs from RGB start")


def train(epochs: int, batch: int, dropout: float, name: str,
          rgb_anchor: Path | None = None, freeze_rgb: bool = False):
    import albumentations as A
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import Format
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
    from ultralytics.utils import RANK
    from ultralytics.utils.torch_utils import unwrap_model
    from motion_fusion_model import MotionFusionDetectionModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    data = BASE / "rgba/dataset.yaml"
    if not data.is_file():
        raise FileNotFoundError(data)

    class FourChannelFormat(Format):
        def _format_img(self, img):
            if img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f"Expected B,G,R,M pixels, got {img.shape}")
            img = np.ascontiguousarray(img[:, :, [2, 1, 0, 3]].transpose(2, 0, 1))
            return torch.from_numpy(img)

    class MotionDataset(YOLODataset):
        format_class = FourChannelFormat

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    def build_dataset(args, img_path, batch_size, data_dict, mode, stride, rect=False):
        return MotionDataset(img_path=img_path, imgsz=args.imgsz, batch_size=batch_size,
                             augment=mode == "train", hyp=args, rect=rect, cache=None,
                             single_cls=False, stride=stride, pad=0.5 if mode == "val" else 0,
                             prefix=f"{mode}: ", task="detect", classes=None,
                             data=data_dict, fraction=1.0)

    class MotionValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return build_dataset(self.args, img_path, batch, self.data, mode, self.stride)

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
                MotionFusionDetectionModel(cfg=cfg, nc=self.data["nc"], verbose=verbose and RANK == -1)
            )
            if weights:
                model.load(weights)
            model.motion_dropout = dropout
            model.freeze_rgb = freeze_rgb
            return model

        def plot_training_samples(self, batch, ni):
            return

    pretrained = rgb_anchor or ROOT / "product_capture/weights/pretrained/yolo26m.pt"
    if not pretrained.is_file():
        raise FileNotFoundError(pretrained)
    model = YOLO(str(pretrained))
    kwargs = dict(data=str(data), project=str(BASE / "runs"), name=name, exist_ok=False,
                  epochs=epochs, imgsz=640, batch=batch, workers=0, device=0, seed=SEED,
                  deterministic=True, patience=0, optimizer="AdamW", lr0=0.001, lrf=0.1,
                  warmup_epochs=2.0, nbs=64, mosaic=0.0, mixup=0.0, cutmix=0.0,
                  fliplr=0.2, flipud=0.0, degrees=3.0, translate=0.035, scale=0.15,
                  hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, erasing=0.0,
                  augmentations=[A.to_dict(A.NoOp(p=1.0))], plots=False, cache=False,
                  amp=True, val=True, save=True)
    if freeze_rgb:
        # Freeze every native RGB layer, including the detection head. The
        # independent motion branch remains trainable.
        kwargs["freeze"] = list(range(len(model.model.model)))
    print(f"[train] name={name} epochs={epochs} motion_dropout={dropout} "
          f"rgb_anchor={pretrained} freeze_rgb={freeze_rgb}", flush=True)
    model.train(trainer=FusionTrainer, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--motion-dropout", type=float, default=0.0)
    parser.add_argument("--rgb-anchor", type=Path,
                        help="Initialize RGB detector from a six-class checkpoint")
    parser.add_argument("--freeze-rgb", action="store_true",
                        help="Keep RGB weights and BatchNorm statistics fixed")
    parser.add_argument("--name", default="exp3_midfusion_p3p4_12e_seed20261130")
    args = parser.parse_args()
    if not 0 <= args.motion_dropout < 1:
        parser.error("--motion-dropout must be in [0, 1)")
    if args.freeze_rgb and args.rgb_anchor is None:
        parser.error("--freeze-rgb requires --rgb-anchor")
    if args.action == "check":
        check_equivalence()
    else:
        train(args.epochs, args.batch, args.motion_dropout, args.name,
              args.rgb_anchor, args.freeze_rgb)


if __name__ == "__main__":
    main()
