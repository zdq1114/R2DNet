"""Segmentation and strategy objectives for progressive SRD training."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import SemanticRegionDiffusionConfig
from .modeling import SRDOutput


def coarse_labels_to_seeds(
    labels: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int,
    stride: int,
    boundary_radius: int,
) -> torch.Tensor:
    """Sample sparse class-interior seeds from spatially aligned coarse labels."""

    if labels.ndim != 3:
        raise ValueError("labels must have shape [B,H,W]")
    batch, height, width = labels.shape
    valid = labels.ne(ignore_index)
    safe = labels.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe, num_classes).permute(0, 3, 1, 2).bool()
    one_hot &= valid[:, None]
    if boundary_radius > 0:
        inverse = (~one_hot).float().reshape(batch * num_classes, 1, height, width)
        touches_other = F.max_pool2d(
            inverse,
            kernel_size=2 * boundary_radius + 1,
            stride=1,
            padding=boundary_radius,
        ).reshape(batch, num_classes, height, width).bool()
        interior = one_hot & ~touches_other
    else:
        interior = one_hot

    grid = torch.zeros((height, width), dtype=torch.bool, device=labels.device)
    offset = stride // 2
    grid[offset::stride, offset::stride] = True
    selected = interior & grid[None, None]
    seeds = torch.full_like(labels, ignore_index)
    seed_locations = selected.any(dim=1)
    seed_classes = selected.to(torch.uint8).argmax(dim=1)
    seeds[seed_locations] = seed_classes[seed_locations]
    return seeds


def _class_balanced_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int,
    power: float,
) -> torch.Tensor:
    valid = labels.ne(ignore_index)
    if not bool(valid.any()):
        return logits.sum() * 0.0
    if power == 0:
        return F.cross_entropy(logits, labels, ignore_index=ignore_index)
    counts = torch.bincount(labels[valid], minlength=logits.shape[1]).float()
    present = counts.gt(0)
    weights = torch.zeros_like(counts)
    weights[present] = counts[present].pow(-power)
    weights[present] /= weights[present].mean()
    return F.cross_entropy(logits, labels, weight=weights, ignore_index=ignore_index)


def probability_smoothness(probabilities: torch.Tensor) -> torch.Tensor:
    """Mean L1 difference to the eight-neighborhood (four undirected pairs)."""

    offsets = ((0, 1), (1, 0), (1, 1), (1, -1))
    losses = []
    height, width = probabilities.shape[-2:]
    for dy, dx in offsets:
        if dx >= 0:
            first = probabilities[
                :, :, : height - dy if dy else height, : width - dx if dx else width
            ]
            second = probabilities[:, :, dy:, dx:]
        else:
            first = probabilities[:, :, : height - dy if dy else height, -dx:]
            second = probabilities[:, :, dy:, :dx]
        losses.append((first - second).abs().mean())
    return torch.stack(losses).mean()


class SRDTrainingCriterion(nn.Module):
    def __init__(self, config: SemanticRegionDiffusionConfig, ignore_index: int) -> None:
        super().__init__()
        self.config = config
        self.ignore_index = int(ignore_index)

    def coarse_label_ce_loss(
        self, logits: torch.Tensor, coarse_labels: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Unweighted CE for dense coarse-label warm-up."""

        labels = coarse_labels.detach()
        valid = labels.ne(self.ignore_index)
        loss_ce = (
            F.cross_entropy(logits, labels, ignore_index=self.ignore_index)
            if bool(valid.any())
            else logits.sum() * 0.0
        )
        zero = logits.sum() * 0.0
        return {
            "loss_coarse_ce": loss_ce,
            "loss_seg_ce": loss_ce,
            "loss_smooth": zero,
            "loss_seg_total": loss_ce,
        }

    def reliable_region_mce_loss(
        self, logits: torch.Tensor, reliable_labels: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Masked CE averaged only over pixels retained as reliable regions."""

        labels = reliable_labels.detach()
        valid = labels.ne(self.ignore_index)
        if bool(valid.any()):
            per_pixel = F.cross_entropy(
                logits,
                labels,
                ignore_index=self.ignore_index,
                reduction="none",
            )
            loss_mce = per_pixel[valid].mean()
        else:
            loss_mce = logits.sum() * 0.0
        zero = logits.sum() * 0.0
        loss_smooth = (
            probability_smoothness(logits.softmax(dim=1))
            if self.config.reliable_mce_include_smoothness
            else zero
        )
        loss_total = loss_mce + self.config.smoothness_weight * loss_smooth
        return {
            "loss_reliable_mce": loss_mce,
            "loss_seg_ce": loss_mce,
            "loss_smooth": loss_smooth,
            "loss_seg_total": loss_total,
        }

    def coarse_reliable_segmentation_loss(
        self,
        logits: torch.Tensor,
        coarse_labels: torch.Tensor,
        reliable_labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Joint dense coarse CE, reliable-region masked CE, and smoothness."""

        coarse = coarse_labels.detach()
        reliable = reliable_labels.detach()
        valid_coarse = coarse.ne(self.ignore_index)
        valid_reliable = reliable.ne(self.ignore_index)

        loss_coarse = (
            F.cross_entropy(logits, coarse, ignore_index=self.ignore_index)
            if bool(valid_coarse.any())
            else logits.sum() * 0.0
        )
        if bool(valid_reliable.any()):
            reliable_per_pixel = F.cross_entropy(
                logits,
                reliable,
                ignore_index=self.ignore_index,
                reduction="none",
            )
            loss_reliable = reliable_per_pixel[valid_reliable].mean()
        else:
            loss_reliable = logits.sum() * 0.0

        loss_smooth = probability_smoothness(logits.softmax(dim=1))
        loss_total = (
            self.config.coarse_ce_weight * loss_coarse
            + self.config.reliable_mce_weight * loss_reliable
            + self.config.smoothness_weight * loss_smooth
        )
        return {
            "loss_coarse_ce": loss_coarse,
            "loss_reliable_mce": loss_reliable,
            "loss_seg_ce": (
                self.config.coarse_ce_weight * loss_coarse
                + self.config.reliable_mce_weight * loss_reliable
            ),
            "loss_smooth": loss_smooth,
            "loss_seg_total": loss_total,
        }

    def segmentation_loss(
        self, logits: torch.Tensor, supervision: SRDOutput | torch.Tensor
    ) -> dict[str, torch.Tensor]:
        pseudo_labels = (
            supervision.pseudo_labels
            if isinstance(supervision, SRDOutput)
            else supervision
        )
        loss_ce = _class_balanced_cross_entropy(
            logits,
            pseudo_labels.detach(),
            self.ignore_index,
            self.config.class_balance_power,
        )
        loss_smooth = probability_smoothness(logits.softmax(dim=1))
        loss_total = loss_ce + self.config.smoothness_weight * loss_smooth
        return {
            "loss_seg_ce": loss_ce,
            "loss_smooth": loss_smooth,
            "loss_seg_total": loss_total,
        }

    def strategy_loss(
        self,
        diffusion: SRDOutput,
        probabilities: torch.Tensor,
        seeds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid_seed = seeds.ne(self.ignore_index)
        gate_probabilities = diffusion.gates / diffusion.gates.sum(dim=1, keepdim=True).clamp_min(
            1e-8
        )
        gate_log_probabilities = gate_probabilities.clamp_min(1e-8).log()
        if bool(valid_seed.any()):
            loss_seed = F.nll_loss(
                gate_log_probabilities, seeds, ignore_index=self.ignore_index
            )
        else:
            loss_seed = diffusion.gates.sum() * 0.0

        predicted = probabilities.argmax(dim=1)
        consistency_mask = diffusion.eligible.any(dim=1)
        if bool(consistency_mask.any()):
            loss_consistency = F.nll_loss(
                gate_log_probabilities.permute(0, 2, 3, 1)[consistency_mask],
                predicted[consistency_mask],
            )
        else:
            loss_consistency = diffusion.gates.sum() * 0.0
        loss_total = (
            self.config.strategy_seed_weight * loss_seed
            + self.config.strategy_consistency_weight * loss_consistency
        )
        return {
            "loss_srd_seed": loss_seed,
            "loss_srd_consistency": loss_consistency,
            "loss_srd_total": loss_total,
        }
