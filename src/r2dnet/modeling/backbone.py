"""Full-resolution residual pyramid backbone."""

from __future__ import annotations

import torch
from torch import nn


def group_count(channels: int, maximum: int = 32) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class RPBlock(nn.Module):
    def __init__(self, input_channels: int, ratios=(1.0, 0.5, 0.25), bn_momentum=0.1) -> None:
        super().__init__()
        channels = [int(input_channels * ratio) for ratio in ratios]
        if any(value <= 0 for value in channels):
            raise ValueError("RPBlock ratios produce a zero-channel branch")
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(input_channels, output, 2 * index + 1, padding=index),
                nn.BatchNorm2d(output, momentum=bn_momentum),
                nn.ReLU(),
            )
            for index, output in enumerate(channels)
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(sum(channels), input_channels, 1),
            nn.BatchNorm2d(input_channels, momentum=bn_momentum),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fuse_conv(torch.cat([branch(inputs) for branch in self.branches], dim=1)) + inputs


class FullResolutionBackbone(nn.Module):
    def __init__(self, input_channels: int, width=64, depth=5, ratios=(1.0, 0.5, 0.25), bn_momentum=0.1) -> None:
        super().__init__()
        if depth <= 0:
            raise ValueError("backbone depth must be positive")
        self.output_channels = [width] * depth
        self.startconv = nn.Conv2d(input_channels, width, 3, padding=1)
        self.rpblocks = nn.ModuleList(
            RPBlock(width, ratios=ratios, bn_momentum=bn_momentum) for _ in range(depth)
        )

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        features = []
        current = self.startconv(images)
        for block in self.rpblocks:
            current = block(current)
            features.append(current)
        return features
