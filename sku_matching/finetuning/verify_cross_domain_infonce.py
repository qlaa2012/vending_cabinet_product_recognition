"""Numerically verify the cross-domain loss without loading images or weights."""

import math

import torch
import torch.nn.functional as F

from cross_domain_infonce import cross_domain_infonce, directional_loss


def reference_loss(features, labels, temperature):
    normalized = F.normalize(features.double(), dim=-1)
    aoi_indices = list(range(0, len(labels), 3))
    gallery_indices = [index for index in range(len(labels)) if index % 3]
    directions = []
    for queries, candidates in ((aoi_indices, gallery_indices), (gallery_indices, aoi_indices)):
        query_losses = []
        for query in queries:
            positives = [candidate for candidate in candidates if labels[candidate] == labels[query]]
            if not positives:
                continue
            scores = torch.stack([normalized[query] @ normalized[candidate] / temperature
                                  for candidate in candidates])
            denominator = torch.logsumexp(scores, dim=0)
            query_losses.append(torch.stack([
                denominator - normalized[query] @ normalized[candidate] / temperature
                for candidate in positives
            ]).mean())
        directions.append(torch.stack(query_losses).mean())
    return torch.stack(directions).mean()


def main():
    torch.manual_seed(20261026)
    labels = ["A", "A", "B", "A", "A", "C", "B", "B", "A", "D", "D", "E"]
    features = torch.randn(len(labels), 16, requires_grad=True)
    actual = cross_domain_infonce(features, labels, 0.07)
    expected = reference_loss(features, labels, 0.07)
    torch.testing.assert_close(actual.double(), expected, rtol=2e-6, atol=2e-6)
    actual.backward()
    assert features.grad is not None and torch.isfinite(features.grad).all()
    assert (features.grad.abs().sum(dim=1) > 0).all()
    permutation = [9, 10, 11, 3, 4, 5, 0, 1, 2, 6, 7, 8]
    reordered = cross_domain_infonce(features.detach()[permutation], [labels[index] for index in permutation])
    torch.testing.assert_close(actual.detach(), reordered)
    single = cross_domain_infonce(torch.eye(3), ["A", "A", "B"])
    torch.testing.assert_close(single, torch.tensor(math.log(2) / 2))
    logits = torch.randn(3, 4)
    mask = torch.tensor([[True, False, False, False], [False, True, True, False], [False] * 4])
    torch.testing.assert_close(directional_loss(logits, mask), directional_loss(logits[:2], mask[:2]))
    try:
        cross_domain_infonce(torch.randn(3, 4), ["A", "B", "C"])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid triplet was accepted")
    if torch.cuda.is_available():
        gpu_features = features.detach().cuda().requires_grad_(True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            gpu_loss = cross_domain_infonce(gpu_features, labels)
        torch.testing.assert_close(gpu_loss.cpu(), actual.detach(), rtol=2e-4, atol=2e-4)
        gpu_loss.backward()
        assert torch.isfinite(gpu_features.grad).all()
    print("CROSS_DOMAIN_INFONCE_VERIFIED: reference, gradients, duplicate-SKU positives, singleton gallery, symmetry, CUDA AMP")


if __name__ == "__main__":
    main()
