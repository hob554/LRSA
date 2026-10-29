"""Frozen multi-stage feature adapters for P4 backbone controls."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import Swin_T_Weights, Wide_ResNet50_2_Weights, swin_t, wide_resnet50_2


def _fuse_three_stages(features: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
    stage1, stage2, stage3 = features
    target = stage2.shape[-2:]
    if stage1.shape[-2:] != (target[0] * 2, target[1] * 2):
        raise ValueError("Stage 1 must be twice the target resolution.")
    if stage3.shape[-2:] != (max(1, target[0] // 2), max(1, target[1] // 2)):
        raise ValueError("Stage 3 must be half the target resolution.")
    aligned = (
        F.avg_pool2d(stage1, kernel_size=2, stride=2),
        stage2,
        F.interpolate(stage3, size=target, mode="bilinear", align_corners=False),
    )
    return torch.cat([F.normalize(feature, p=2, dim=1) for feature in aligned], dim=1)


class _FrozenAdapter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._frozen = False

    def freeze(self):
        self.requires_grad_(False)
        self._frozen = True
        self.eval()
        return self

    def train(self, mode: bool = True):
        super().train(False if self._frozen else mode)
        return self


class WideResNet50FeatureAdapter(_FrozenAdapter):
    output_dim = 256 + 512 + 1024

    def __init__(self, weights: Wide_ResNet50_2_Weights | None = None) -> None:
        super().__init__()
        self.backbone = wide_resnet50_2(weights=weights)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        model = self.backbone
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        stage1 = model.layer1(x)
        stage2 = model.layer2(stage1)
        stage3 = model.layer3(stage2)
        return stage1, stage2, stage3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fuse_three_stages(self.forward_features(x))


class SwinTinyFeatureAdapter(_FrozenAdapter):
    output_dim = 96 + 192 + 384

    def __init__(self, weights: Swin_T_Weights | None = None) -> None:
        super().__init__()
        self.backbone = swin_t(weights=weights)

    @staticmethod
    def _to_nchw(x: torch.Tensor) -> torch.Tensor:
        return x.permute(0, 3, 1, 2).contiguous()

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        features = self.backbone.features
        x = features[0](x)
        stage1 = features[1](x)
        x = features[2](stage1)
        stage2 = features[3](x)
        x = features[4](stage2)
        stage3 = features[5](x)
        return self._to_nchw(stage1), self._to_nchw(stage2), self._to_nchw(stage3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fuse_three_stages(self.forward_features(x))
