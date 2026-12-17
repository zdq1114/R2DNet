"""Single semantic branch retaining the original full-resolution RP blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..config import DataConfig, R2DNetModelConfig
from .backbone import FullResolutionBackbone
from .fusion import ConcatFeatureFusion
from .heads import SegmentationHead


class R2DNetSegmenter(nn.Module):
    """RP backbone + dense semantic head; SRD is used only during training."""

    architecture_name = "r2dnet"

    def __init__(self, model_config: R2DNetModelConfig, data_config: DataConfig) -> None:
        super().__init__()
        self.num_classes = model_config.num_classes
        self.input_channels = data_config.input_bands
        self.backbone_name = model_config.backbone_name.strip().lower()
        if self.backbone_name != "rp_blocks":
            raise ValueError(f"unsupported R2DNet backbone: {self.backbone_name}")
        self.backbone = FullResolutionBackbone(
            input_channels=self.input_channels,
            width=model_config.backbone_width,
            depth=model_config.backbone_depth,
            ratios=tuple(model_config.backbone_ratios),
            bn_momentum=model_config.backbone_bn_momentum,
        )
        self.fusion = ConcatFeatureFusion(
            self.backbone.output_channels, model_config.dense_dim
        )
        self.semantic_head = SegmentationHead(
            model_config.dense_dim,
            model_config.num_classes,
            kernel_size=model_config.segmentation_head_kernel_size,
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if images.ndim != 4 or images.shape[1] != self.input_channels:
            raise ValueError(
                f"expected images shaped [B,{self.input_channels},H,W], got "
                f"{tuple(images.shape)}"
            )
        block_features = self.backbone(images)
        dense_features = self.fusion(block_features)
        if dense_features.shape[-2:] != images.shape[-2:]:
            dense_features = F.interpolate(
                dense_features,
                size=images.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return {"logits": self.semantic_head(dense_features)}

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self(images)["logits"]
        probabilities = logits.softmax(dim=1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "semantic_prediction": probabilities.argmax(dim=1),
        }


def build_r2dnet(
    model_config: R2DNetModelConfig, data_config: DataConfig
) -> nn.Module:
    """Build the selected semantic network without changing the SRD pipeline."""

    architecture = model_config.architecture_name.strip().lower()
    if architecture == "r2dnet":
        return R2DNetSegmenter(model_config, data_config)
    raise ValueError(f"unsupported semantic architecture: {architecture}")
