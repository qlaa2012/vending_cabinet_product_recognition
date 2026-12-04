"""Reproducible YOLO augmentation profiles for handheld product detection."""
from __future__ import annotations

import os
from typing import Any


PROFILES = ("standard", "handheld_geometry", "handheld_light",
            "handheld_light_blur", "handheld_v1", "handheld_v1_mosaic10",
            "handheld_sixclass_stronger")


def build_augmentation(profile: str, epochs: int) -> dict[str, Any]:
    """Return YOLO kwargs; serialized Albumentations ops remain checkpoint-safe."""
    if profile == "standard":
        return {}
    if profile not in PROFILES:
        raise ValueError(f"Unknown augmentation profile: {profile}")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    try:
        import albumentations as A
    except ImportError as exc:
        raise RuntimeError("handheld profiles require albumentations in the training environment") from exc

    # Image-only transforms preserve the product boxes and the surrounding
    # hand/cabinet context. OneOf avoids stacking two blurs on a small ROI.
    transforms = []
    if profile == "handheld_sixclass_stronger":
        transforms.extend([
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=(-0.20, 0.20),
                                           contrast_limit=(-0.15, 0.15), p=1.0),
                A.RandomGamma(gamma_limit=(85, 115), p=1.0),
            ], p=0.60),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.15, 0.8), p=1.0),
                A.MotionBlur(blur_limit=(3, 5), p=1.0),
            ], p=0.15),
            A.ImageCompression(quality_range=(75, 100), p=0.10),
        ])
    if profile in ("handheld_light", "handheld_light_blur", "handheld_v1",
                   "handheld_v1_mosaic10"):
        transforms.append(A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(-0.15, 0.15),
                                       contrast_limit=(-0.10, 0.10), p=1.0),
            A.RandomGamma(gamma_limit=(90, 110), p=1.0),
        ], p=0.40))
    if profile in ("handheld_light_blur", "handheld_v1", "handheld_v1_mosaic10"):
        transforms.append(A.OneOf([
            A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.15, 0.8), p=1.0),
            A.MotionBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.10))
    if profile in ("handheld_v1", "handheld_v1_mosaic10"):
        transforms.append(A.ImageCompression(quality_range=(75, 100), p=0.07))
    if not transforms:
        transforms = [A.NoOp(p=1.0)]  # [] would select Ultralytics' default Albumentations ops
    mosaic = (0.20 if profile == "handheld_sixclass_stronger" else
              0.10 if profile == "handheld_v1_mosaic10" else 0.0)
    sixclass = profile == "handheld_sixclass_stronger"
    return {
        "mosaic": mosaic,
        "close_mosaic": min(20, max(1, epochs // 4)) if mosaic else 0,
        "mixup": 0.0,
        "cutmix": 0.0,
        "copy_paste": 0.0,
        "degrees": 4.0 if sixclass else 3.0,
        "translate": 0.045 if sixclass else 0.035,
        "scale": 0.20 if sixclass else 0.15,
        "shear": 0.0,
        "perspective": 0.0,
        "fliplr": 0.25 if sixclass else 0.20,
        "flipud": 0.0,
        "hsv_h": 0.005,
        "hsv_s": 0.20 if sixclass else 0.15,
        "hsv_v": 0.08 if sixclass else 0.06,
        "erasing": 0.0,
        "augmentations": [A.to_dict(transform) for transform in transforms],
    }
