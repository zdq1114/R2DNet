"""Dense fusion of full-resolution RP features."""

import torch
from torch import nn

from .backbone import group_count


class ConcatFeatureFusion(nn.Module):
    def __init__(self, input_channels: list[int], output_channels: int) -> None:
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(sum(input_channels), output_channels, 1, bias=False),
            nn.GroupNorm(group_count(output_channels), output_channels),
            nn.GELU(),
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        if not features or len({feature.shape[-2:] for feature in features}) != 1:
            raise ValueError("features must be non-empty and share one spatial shape")
        return self.projection(torch.cat(features, dim=1))
