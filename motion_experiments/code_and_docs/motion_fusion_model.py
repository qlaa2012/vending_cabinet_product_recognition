"""YOLO26m with an independent RGB backbone and a small motion side branch.

The experiment input is R,G,B,M. At initialization the motion projections are
zero, so the model is exactly the pretrained RGB detector for any motion map.
An all-zero motion map also bypasses the side branch after training.
"""
from __future__ import annotations

import torch
from torch import nn

from ultralytics.nn.modules import Conv
from ultralytics.nn.tasks import DetectionModel


class MotionFusionDetectionModel(DetectionModel):
    FUSION_SCALE = 0.2
    def __init__(self, cfg="yolo26m.yaml", nc=6, verbose=True):
        # DetectionModel builds strides using a dummy RGB forward. Fusion is
        # enabled only after that setup is complete.
        self._fusion_ready = False
        super().__init__(cfg=cfg, ch=3, nc=nc, verbose=verbose)
        self.motion_p3 = nn.Sequential(
            Conv(1, 32, 3, 2), Conv(32, 64, 3, 2), Conv(64, 96, 3, 2),
        )  # stride 8, matching backbone layer 4
        self.motion_p4 = Conv(96, 128, 3, 2)  # stride 16, matching layer 6
        # Bias-free projections avoid Ultralytics' 0.1 bias warmup LR causing
        # a large additive feature offset on the first training batches.
        self.motion_to_p3 = nn.Conv2d(96, 512, 1, bias=False)
        self.motion_to_p4 = nn.Conv2d(128, 512, 1, bias=False)
        self.gate_p3 = nn.Conv2d(512 + 96, 1, 1, bias=False)
        self.gate_p4 = nn.Conv2d(512 + 128, 1, 1, bias=False)
        for projection in (self.motion_to_p3, self.motion_to_p4):
            nn.init.zeros_(projection.weight)
        for gate in (self.gate_p3, self.gate_p4):
            nn.init.zeros_(gate.weight)
        self.motion_dropout = 0.0
        self.freeze_rgb = False
        self._fusion_ready = True

    def train(self, mode=True):
        super().train(mode)
        # Freezing parameters alone would still update RGB BatchNorm statistics.
        # Keep only RGB normalizers in eval mode. The detection head must stay
        # in training mode so it returns the raw outputs expected by the loss.
        if mode and getattr(self, "freeze_rgb", False):
            for module in self.model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def _predict_once(self, x, profile=False, embed=None):
        if not getattr(self, "_fusion_ready", False):
            return super()._predict_once(x, profile=profile, embed=embed)
        if x.ndim != 4 or x.shape[1] not in (3, 4):
            raise ValueError(f"Expected N×3/4×H×W input, got {tuple(x.shape)}")
        rgb = x[:, :3]
        motion = x[:, 3:4] if x.shape[1] == 4 else torch.zeros_like(x[:, :1])
        if self.training and self.motion_dropout > 0:
            keep = (torch.rand((len(motion), 1, 1, 1), device=x.device) >= self.motion_dropout)
            motion = motion * keep
        presence = (motion.abs().flatten(1).amax(1) > 0).to(x.dtype).view(-1, 1, 1, 1)
        motion_p3 = self.motion_p3(motion)
        motion_p4 = self.motion_p4(motion_p3)

        y, dt, embeddings = [], [], []
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        x = rgb
        for module in self.model:
            if module.f != -1:
                x = y[module.f] if isinstance(module.f, int) else [x if j == -1 else y[j] for j in module.f]
            if profile:
                self._profile_one_layer(module, x, dt)
            x = module(x)
            if module.i == 4:
                if x.shape[-2:] != motion_p3.shape[-2:]:
                    raise ValueError("P3 motion/RGB spatial size mismatch")
                gate = torch.sigmoid(self.gate_p3(torch.cat((x, motion_p3), dim=1)))
                x = x + presence * gate * self.FUSION_SCALE * torch.tanh(self.motion_to_p3(motion_p3))
            elif module.i == 6:
                if x.shape[-2:] != motion_p4.shape[-2:]:
                    raise ValueError("P4 motion/RGB spatial size mismatch")
                gate = torch.sigmoid(self.gate_p4(torch.cat((x, motion_p4), dim=1)))
                x = x + presence * gate * self.FUSION_SCALE * torch.tanh(self.motion_to_p4(motion_p4))
            y.append(x if module.i in self.save else None)
            if module.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1))
                if module.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x
