"""Progressive semantic region diffusion adapted from Xu et al., ICCV 2021."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..config import SemanticRegionDiffusionConfig


@dataclass
class SRDOutput:
    pseudo_labels: torch.Tensor
    gates: torch.Tensor
    eligible: torch.Tensor
    thresholds: torch.Tensor
    seed_mask: torch.Tensor
    coverage: torch.Tensor


class DynamicThresholdNetwork(nn.Module):
    """Learn the coefficient in gamma = mu + g(mu, variance) * sigma."""

    def __init__(self, hidden_dim: int, maximum_scale: float) -> None:
        super().__init__()
        self.maximum_scale = float(maximum_scale)
        self.layers = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.kaiming_normal_(self.layers[0].weight, nonlinearity="relu")
        nn.init.zeros_(self.layers[0].bias)
        nn.init.zeros_(self.layers[2].weight)
        nn.init.zeros_(self.layers[2].bias)

    def forward(self, mean: torch.Tensor, variance: torch.Tensor) -> torch.Tensor:
        statistics = torch.stack((mean, variance), dim=-1)
        coefficient = torch.sigmoid(self.layers(statistics).squeeze(-1))
        # coefficient = self.layers(statistics).squeeze(-1)
        return coefficient * self.maximum_scale


class SemanticRegionDiffusion(nn.Module):
    """Diffuse sparse semantic seeds through adaptive class-wise confidence gates."""

    def __init__(self, num_classes: int, config: SemanticRegionDiffusionConfig) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.steps = int(config.diffusion_steps)
        self.base_radius = int(config.base_radius)
        self.slope = float(config.soft_binarization_slope)
        self.threshold_mode = config.threshold_mode
        self.fixed_threshold = float(config.fixed_threshold)
        self.diffusion_scope = config.diffusion_scope
        self.learns_threshold = self.threshold_mode == "dynamic"
        self.threshold_network = DynamicThresholdNetwork(
            config.threshold_hidden_dim, config.threshold_max_scale
        )

    @staticmethod
    def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
        batch, classes, height, width = mask.shape
        expanded = F.max_pool2d(
            mask.float().reshape(batch * classes, 1, height, width),
            kernel_size=2 * radius + 1,
            stride=1,
            padding=radius,
        )
        return expanded.reshape(batch, classes, height, width).bool()

    def forward(
        self,
        probabilities: torch.Tensor,
        seeds: torch.Tensor,
        ignore_index: int,
    ) -> SRDOutput:
        if probabilities.ndim != 4 or probabilities.shape[1] != self.num_classes:
            raise ValueError("probabilities must have shape [B,C,H,W]")
        if seeds.shape != probabilities.shape[:1] + probabilities.shape[-2:]:
            raise ValueError("seeds must have shape [B,H,W]")
        valid_seed = seeds.ne(ignore_index)
        safe_seed = seeds.masked_fill(~valid_seed, 0)
        current = F.one_hot(safe_seed, self.num_classes).permute(0, 3, 1, 2).bool()
        current &= valid_seed[:, None]
        final_gates = torch.zeros_like(probabilities)
        final_eligible = torch.zeros_like(current)
        final_thresholds = torch.zeros(
            probabilities.shape[:2], device=probabilities.device, dtype=probabilities.dtype
        )

        for step in range(self.steps):
            radius = self.base_radius * (step + 1)
            if self.diffusion_scope == "neighborhood":
                neighborhood = self._dilate(current, radius)
            else:
                # Removing spatial adjacency must not invent classes that are
                # absent from the reliable seeds. Every represented class may
                # nevertheless compete at every pixel in the complete patch.
                represented = current.flatten(2).any(dim=-1)
                neighborhood = represented[:, :, None, None].expand_as(current)
            count = neighborhood.flatten(2).sum(-1).clamp_min(1).to(probabilities.dtype)
            mean = (probabilities * neighborhood).flatten(2).sum(-1) / count
            centered = probabilities - mean[:, :, None, None]
            variance = (centered.square() * neighborhood).flatten(2).sum(-1) / count
            if self.threshold_mode == "dynamic":
                coefficient = self.threshold_network(mean, variance)
                threshold = (
                    mean + coefficient * variance.clamp_min(1e-8).sqrt()
                ).clamp(0, 1)
            elif self.threshold_mode == "fixed":
                threshold = torch.full_like(mean, self.fixed_threshold)
            else:
                threshold = mean.clamp(0, 1)
            # Paper Eq. (9): differentiable soft binarization using the
            # positive confidence margin max(M - gamma, 0).
            positive_margin = F.relu(probabilities - threshold[:, :, None, None])
            # positive_margin = probabilities - threshold[:, :, None, None]
            gates = torch.sigmoid(self.slope * positive_margin)
            unlabeled = ~current.any(dim=1, keepdim=True)
            eligible = neighborhood & unlabeled
            candidate_scores = gates * eligible
            best_score, best_class = candidate_scores.max(dim=1)
            accepted = best_score.gt(0.5)
            new_labels = F.one_hot(best_class, self.num_classes).permute(0, 3, 1, 2).bool()
            current |= new_labels & accepted[:, None]
            final_gates = gates
            final_eligible = neighborhood
            final_thresholds = threshold

        labeled = current.any(dim=1)
        pseudo_labels = current.to(probabilities.dtype).argmax(dim=1)
        pseudo_labels = pseudo_labels.masked_fill(~labeled, ignore_index)
        coverage = labeled.flatten(1).float().mean(dim=1)
        return SRDOutput(
            pseudo_labels=pseudo_labels,
            gates=final_gates,
            eligible=final_eligible,
            thresholds=final_thresholds,
            seed_mask=valid_seed,
            coverage=coverage,
        )
