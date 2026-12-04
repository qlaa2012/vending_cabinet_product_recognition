"""Precompute strong-augmentation variants and sample them from device memory."""

import random
import time
from concurrent.futures import ThreadPoolExecutor

import albumentations as A
import cv2
import numpy as np
import torch


def _letterbox(image, size):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    left = (size - resized_width) // 2
    top = (size - resized_height) // 2
    canvas[top:top + resized_height, left:left + resized_width] = resized
    return canvas


class StrongImageCache:
    def __init__(self, rows, dataset_root, device, image_size, mean, std,
                 variants=4, workers=8, seed=0):
        if variants < 1 or workers < 1:
            raise ValueError("variants and workers must be positive")
        started = time.perf_counter()
        roles = ("anchor_path", "positive_path", "negative_path")
        paths = sorted({row[role] for row in rows for role in roles})
        self.path_indices = {path: index * variants for index, path in enumerate(paths)}
        host_images = torch.empty((len(paths) * variants, 3, image_size, image_size), dtype=torch.uint8)
        def load_variants(item):
            index, relative = item
            image_path = dataset_root / relative
            encoded = np.fromfile(image_path, dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"unable to decode image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = _letterbox(image, image_size)
            transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.15),
                    A.RandomGamma(gamma_limit=(85, 115)),
                ], p=0.6),
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 3), sigma_limit=(0.15, 0.8)),
                    A.MotionBlur(blur_limit=(3, 5)),
                ], p=0.15),
                A.ImageCompression(quality_range=(75, 100), p=0.1),
            ])
            transform.set_random_seed(seed + index)
            for variant_index in range(variants):
                augmented = transform(image=image)["image"]
                tensor = torch.from_numpy(np.ascontiguousarray(augmented)).permute(2, 0, 1)
                host_images[index * variants + variant_index].copy_(tensor)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            list(executor.map(load_variants, enumerate(paths)))

        self.images = host_images.to(device)
        self.mean = mean.to(device)
        self.std = std.to(device)
        self.variants = variants
        self.metadata = {
            "mode": "opencv_albumentations_gpu_uint8_cached_variants",
            "unique_images": len(paths),
            "variants_per_image": variants,
            "bytes": self.images.numel() * self.images.element_size(),
            "build_seconds": time.perf_counter() - started,
            "workers": workers,
        }

    def make_batch(self, rows, seed):
        rng = random.Random(seed)
        indices, labels = [], []
        roles = (("anchor_path", "anchor_sku"),
                 ("positive_path", "positive_sku"),
                 ("negative_path", "negative_sku"))
        for row in rows:
            for path_key, label_key in roles:
                indices.append(self.path_indices[row[path_key]] + rng.randrange(self.variants))
                labels.append(row[label_key])
        indices = torch.tensor(indices, dtype=torch.long, device=self.images.device)
        images = self.images.index_select(0, indices).float().div_(255.0)
        return images.sub_(self.mean).div_(self.std), labels
