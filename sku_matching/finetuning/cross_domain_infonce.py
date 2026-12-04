"""Symmetric SKU-supervised InfoNCE restricted to AOI/gallery pairs."""

import math

import torch
import torch.nn.functional as F


def directional_loss(logits, positive_mask):
    positive_count = positive_mask.sum(dim=1)
    valid = positive_count > 0
    if not bool(valid.any()):
        raise ValueError("cross-domain direction has no positive pairs")
    log_probability = F.log_softmax(logits[valid], dim=1)
    positive_log_probability = log_probability.masked_fill(~positive_mask[valid], 0)
    return -(positive_log_probability.sum(dim=1) / positive_count[valid]).mean()


def cross_domain_infonce(features, labels, temperature=0.07):
    """Use interleaved (AOI, positive 05, negative 05) triplet batches.

    Each direction averages log probabilities over all same-SKU positives,
    then over queries with at least one cross-domain positive. The two
    directions receive equal weight. Gallery items without an AOI match
    remain candidates in AOI->05, but are not queries in 05->AOI.
    No AOI/AOI or gallery/gallery similarity enters the loss.
    """
    if features.ndim != 2 or features.shape[0] != len(labels):
        raise ValueError("features must be a matrix with one row per label")
    if len(labels) == 0 or len(labels) % 3:
        raise ValueError("expected nonempty interleaved AOI/positive/negative triplets")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if any(labels[index] != labels[index + 1] or labels[index] == labels[index + 2]
           for index in range(0, len(labels), 3)):
        raise ValueError("triplet labels must satisfy anchor=positive!=negative")
    normalized = F.normalize(features.float(), dim=-1)
    positions = torch.arange(len(labels), device=features.device)
    aoi_mask = positions % 3 == 0
    aoi_labels = labels[::3]
    gallery_labels = [label for index, label in enumerate(labels) if index % 3 != 0]
    positive_mask = torch.tensor(
        [[aoi == gallery for gallery in gallery_labels] for aoi in aoi_labels],
        device=features.device,
        dtype=torch.bool,
    )
    with torch.autocast(device_type=features.device.type, enabled=False):
        logits = normalized[aoi_mask] @ normalized[~aoi_mask].T / temperature
        aoi_to_gallery = directional_loss(logits, positive_mask)
        gallery_to_aoi = directional_loss(logits.T, positive_mask.T)
        return (aoi_to_gallery + gallery_to_aoi) * 0.5
