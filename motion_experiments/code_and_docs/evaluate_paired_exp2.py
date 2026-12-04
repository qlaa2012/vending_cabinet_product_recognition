"""Evaluate the paired RGB/RGB+motion pilot on held-out splits.

Run with the WSL wsl_imgseg Python interpreter. The four-channel validator
uses the same loader and channel order as run_paired_exp2.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "paired_exp2_20261130"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("rgb", "rgba", "fusion"), required=True)
    parser.add_argument("--split", choices=("val", "test", "test_external"), required=True)
    parser.add_argument("--weight", choices=("best", "last"), default="best")
    parser.add_argument("--motion-mode", choices=("real", "zero", "shifted"), default="real",
                        help="Fusion ablation: original, absent, or spatially misaligned motion map")
    parser.add_argument("--run-name", help="Override the training run directory and evaluation prefix")
    args = parser.parse_args()
    if args.motion_mode != "real" and args.kind != "fusion":
        parser.error("--motion-mode applies only to --kind fusion")

    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import Format
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.models.yolo.detect import DetectionValidator
    if args.kind == "fusion":
        from motion_fusion_model import MotionFusionDetectionModel  # noqa: F401; checkpoint class

    class FourChannelFormat(Format):
        def _format_img(self, img):
            if img.ndim != 3 or img.shape[2] != 4:
                raise ValueError(f"Expected B,G,R,M pixels, got {img.shape}")
            if args.motion_mode == "zero":
                img = img.copy()
                img[:, :, 3] = 0
            elif args.motion_mode == "shifted":
                img = img.copy()
                img[:, :, 3] = np.roll(img[:, :, 3],
                                       shift=(img.shape[0] // 3, img.shape[1] // 3),
                                       axis=(0, 1))
            img = np.ascontiguousarray(img[:, :, [2, 1, 0, 3]].transpose(2, 0, 1))
            return torch.from_numpy(img)

    class MotionDataset(YOLODataset):
        format_class = FourChannelFormat

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.cv2_flag = cv2.IMREAD_UNCHANGED

    class MotionValidator(DetectionValidator):
        def build_dataset(self, img_path, mode="val", batch=None):
            return MotionDataset(
                img_path=img_path, imgsz=self.args.imgsz, batch_size=batch,
                augment=False, hyp=self.args, rect=True, cache=None,
                single_cls=False, stride=self.stride, pad=0.5,
                prefix="test: ", task="detect", classes=None,
                data=self.data, fraction=1.0,
            )

        def plot_val_samples(self, batch, ni):
            return

        def plot_predictions(self, batch, preds, ni):
            return

    data_kind = "rgba" if args.kind == "fusion" else args.kind
    name = args.run_name or ("exp3_midfusion_p3p4_12e_seed20261130" if args.kind == "fusion"
            else f"exp2_{args.kind}_12e_seed20261130")
    weight = BASE / "runs" / name / "weights" / f"{args.weight}.pt"
    if not weight.is_file():
        raise FileNotFoundError(weight)

    # Keep original dataset.yaml unchanged; test_external is substituted for
    # the test key in a dedicated evaluation manifest.
    source_yaml = (BASE / data_kind / "dataset.yaml").read_text(encoding="utf-8")
    if args.split != "test":
        source_yaml = source_yaml.replace("test: images/test\n", f"test: images/{args.split}\n")
    eval_yaml = BASE / data_kind / f"dataset_eval_{args.split}.yaml"
    eval_yaml.write_text(source_yaml, encoding="utf-8")

    run_name = f"{args.run_name or args.kind}_{args.weight}_{args.split}"
    if args.motion_mode != "real":
        run_name += f"_{args.motion_mode}"
    metrics = YOLO(str(weight)).val(
        validator=MotionValidator if data_kind == "rgba" else None,
        data=str(eval_yaml), split="test", imgsz=640, batch=4, workers=0,
        device=0, conf=0.001, iou=0.7, plots=False,
        save_txt=True, save_conf=True,
        project=str(BASE / "evaluation"), name=run_name, exist_ok=True,
    )
    result = {
        "kind": args.kind, "split": args.split, "weight": args.weight,
        "motion_mode": args.motion_mode,
        "images": len(list((BASE / data_kind / "images" / args.split).glob("*"))),
        "mean_precision": float(metrics.box.mp),
        "mean_recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "classes": {},
    }
    for index, class_id in enumerate(metrics.box.ap_class_index):
        result["classes"][metrics.names[int(class_id)]] = {
            "precision": float(metrics.box.p[index]),
            "recall": float(metrics.box.r[index]),
            "map50": float(metrics.box.ap50[index]),
            "map50_95": float(metrics.box.ap[index].mean()),
        }
    out = BASE / "evaluation" / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[result]", out, json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
