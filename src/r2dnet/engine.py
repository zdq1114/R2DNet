"""Alternating RP segmenter/SRD training lifecycle."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm.auto import tqdm

from .config import R2DNetExperimentConfig
from .criterion import SRDTrainingCriterion, coarse_labels_to_seeds
from .seed_generation import RegionSeedGenerator
from .rrg import RRGSeedCache
from .utils import save_checkpoint

LOGGER = logging.getLogger(__name__)


def build_optimizers(model, diffuser, config: R2DNetExperimentConfig):
    common = {
        "momentum": config.train.momentum,
        "weight_decay": config.train.weight_decay,
    }
    model_optimizer = torch.optim.SGD(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config.train.learning_rate,
        **common,
    )
    strategy_optimizer = torch.optim.SGD(
        (parameter for parameter in diffuser.parameters() if parameter.requires_grad),
        lr=config.train.strategy_learning_rate,
        **common,
    )
    return model_optimizer, strategy_optimizer


def set_poly_learning_rates(
    model_optimizer: torch.optim.Optimizer,
    strategy_optimizer: torch.optim.Optimizer,
    *,
    step: int,
    total_steps: int,
    config: R2DNetExperimentConfig,
) -> tuple[float, float]:
    progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
    factor = (1.0 - progress) ** config.train.poly_power
    model_lr = config.train.learning_rate * factor
    strategy_lr = config.train.strategy_learning_rate * factor
    for group in model_optimizer.param_groups:
        group["lr"] = model_lr
    for group in strategy_optimizer.param_groups:
        group["lr"] = strategy_lr
    return model_lr, strategy_lr


class R2DNetTrainer:
    """Alternate segmentation and dynamic-threshold updates for every batch."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        diffuser: torch.nn.Module,
        criterion: SRDTrainingCriterion,
        data_loader,
        device: torch.device,
        config: R2DNetExperimentConfig,
        output_dir: str | Path,
        loader_generator: torch.Generator | None = None,
    ) -> None:
        self.model = model
        self.architecture = getattr(model, "architecture_name", "r2dnet")
        self.diffuser = diffuser
        self.criterion = criterion
        self.data_loader = data_loader
        self.device = device
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loader_generator = loader_generator
        self.model_optimizer, self.strategy_optimizer = build_optimizers(model, diffuser, config)
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=config.train.amp and device.type == "cuda"
        )
        self.start_epoch = 0
        self.global_step = 0
        self.best_loss = float("inf")
        self.best_epoch = -1
        self.region_seed_generator = (
            RegionSeedGenerator(
                num_classes=config.model.num_classes,
                ignore_index=config.data.ignore_index,
                data_config=config.data,
                region_config=config.regions,
            )
            if config.srd.seed_method == "region_similarity"
            else None
        )
        self.rrg_seed_cache = (
            RRGSeedCache(
                config.srd.rrg_cache_dir,
                ignore_index=config.data.ignore_index,
            )
            if config.srd.seed_method == "rrg_cache"
            else None
        )
        self.writer = self._build_writer()

    def _build_writer(self):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            LOGGER.warning("TensorBoard unavailable; event logging disabled")
            return None
        return SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.diffuser.train()
        if hasattr(self.data_loader.dataset, "set_epoch"):
            self.data_loader.dataset.set_epoch(epoch)
        totals: dict[str, float] = {}
        steps = 0
        total_steps = self.config.train.epochs * len(self.data_loader)
        log_started = time.perf_counter()
        logged_steps = 0
        scheduled_warmup_epoch = epoch < self.config.srd.warmup_epochs
        diffusion_disabled = self.config.srd.diffusion_steps == 0
        # T=0 is the no-diffusion ablation: retain the original reliable
        # regions as supervision for every epoch and never optimize the
        # threshold strategy.  T>=1 follows the existing schedule unchanged.
        warmup_epoch = scheduled_warmup_epoch or diffusion_disabled
        warmup_supervision = self.config.srd.warmup_supervision
        joint_coarse_reliable = self.config.srd.coarse_ce_weight > 0
        coarse_label_warmup_epoch = (
            scheduled_warmup_epoch
            and warmup_supervision == "coarse_ce"
            and not joint_coarse_reliable
        )
        LOGGER.info(
            "epoch=%d supervision=%s",
            epoch + 1,
            (
                "output_coarse_label_ce"
                if coarse_label_warmup_epoch
                else (
                    "output_coarse_ce+reliable_region_mce+smooth"
                    if joint_coarse_reliable
                    else "output_reliable_region_mce"
                    if warmup_epoch
                    else "output_reliable_region_srd"
                )
            ),
        )
        progress = tqdm(
            self.data_loader,
            total=len(self.data_loader),
            desc=f"SRD epoch {epoch + 1}/{self.config.train.epochs}",
            unit="iter",
            dynamic_ncols=True,
        )
        for batch in progress:
            cpu_images = batch["images"]
            cpu_coarse_labels = batch["coarse_labels"]
            warmup = warmup_epoch
            coarse_label_warmup = coarse_label_warmup_epoch
            if coarse_label_warmup:
                # Reliable regions and SRD are deliberately inactive during
                # dense coarse-label warm-up.
                seeds = None
            elif self.region_seed_generator is not None:
                seeds = self.region_seed_generator.generate_seeds(
                    cpu_images, cpu_coarse_labels
                )
            elif self.rrg_seed_cache is not None:
                seeds = self.rrg_seed_cache.load_batch(batch["metadata"])
            else:
                seeds = coarse_labels_to_seeds(
                    cpu_coarse_labels,
                    num_classes=self.config.model.num_classes,
                    ignore_index=self.config.data.ignore_index,
                    stride=self.config.srd.seed_stride,
                    boundary_radius=self.config.srd.seed_boundary_radius,
                )
            images = cpu_images.to(self.device, non_blocking=True)
            coarse_labels = cpu_coarse_labels.to(self.device, non_blocking=True)
            if seeds is not None:
                seeds = seeds.to(self.device, non_blocking=True)
            model_lr, strategy_lr = set_poly_learning_rates(
                self.model_optimizer,
                self.strategy_optimizer,
                step=self.global_step,
                total_steps=total_steps,
                config=self.config,
            )

            # Step A (paper Eq. 11): hold SRD fixed and update segmentation.
            self.model_optimizer.zero_grad(set_to_none=True)
            if coarse_label_warmup:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.config.train.amp and self.device.type == "cuda",
                ):
                    logits = self.model(images)["logits"]
                    segmentation_losses = self.criterion.coarse_label_ce_loss(
                        logits, coarse_labels
                    )
                probabilities = logits.detach().float().softmax(dim=1)
                diffusion_for_seg = None
            else:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.config.train.amp and self.device.type == "cuda",
                ):
                    logits = self.model(images)["logits"]
                probabilities = logits.detach().float().softmax(dim=1)
                if warmup:
                    diffusion_for_seg = None
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=self.config.train.amp and self.device.type == "cuda",
                    ):
                        if joint_coarse_reliable:
                            segmentation_losses = (
                                self.criterion.coarse_reliable_segmentation_loss(
                                    logits, coarse_labels, seeds
                                )
                            )
                        else:
                            segmentation_losses = (
                                self.criterion.reliable_region_mce_loss(logits, seeds)
                            )
                else:
                    with torch.no_grad():
                        diffusion_for_seg = self.diffuser(
                            probabilities, seeds, self.config.data.ignore_index
                        )
                    segmentation_supervision = diffusion_for_seg
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        enabled=self.config.train.amp and self.device.type == "cuda",
                    ):
                        if joint_coarse_reliable:
                            segmentation_losses = (
                                self.criterion.coarse_reliable_segmentation_loss(
                                    logits,
                                    coarse_labels,
                                    segmentation_supervision.pseudo_labels,
                                )
                            )
                        else:
                            segmentation_losses = self.criterion.segmentation_loss(
                                logits, segmentation_supervision
                            )
            self.scaler.scale(segmentation_losses["loss_seg_total"]).backward()
            if self.config.train.grad_clip_norm > 0:
                self.scaler.unscale_(self.model_optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.train.grad_clip_norm
                )
            self.scaler.step(self.model_optimizer)
            self.scaler.update()

            # Step B (paper Eq. 12): hold segmentation fixed and update SRD.
            self.strategy_optimizer.zero_grad(set_to_none=True)
            if coarse_label_warmup:
                zero = probabilities.sum() * 0.0
                strategy_losses = {
                    "loss_srd_seed": zero,
                    "loss_srd_consistency": zero,
                    "loss_srd_total": zero,
                }
                diffused_coverage = zero
                threshold_mean = zero
            elif warmup:
                zero = probabilities.sum() * 0.0
                strategy_losses = {
                    "loss_srd_seed": zero,
                    "loss_srd_consistency": zero,
                    "loss_srd_total": zero,
                }
                diffused_coverage = seeds.ne(self.config.data.ignore_index).float().mean()
                threshold_mean = zero
            elif not getattr(self.diffuser, "learns_threshold", True):
                # Fixed and class-mean thresholds are deterministic ablations:
                # they generate pseudo-labels but have no strategy parameters
                # to learn. Keep the loss/logging contract without performing
                # a meaningless backward pass through a hard-coded threshold.
                diffusion_for_strategy = self.diffuser(
                    probabilities, seeds, self.config.data.ignore_index
                )
                zero = probabilities.sum() * 0.0
                strategy_losses = {
                    "loss_srd_seed": zero,
                    "loss_srd_consistency": zero,
                    "loss_srd_total": zero,
                }
                diffused_coverage = diffusion_for_strategy.coverage.mean()
                threshold_mean = diffusion_for_strategy.thresholds.mean()
            else:
                diffusion_for_strategy = self.diffuser(
                    probabilities, seeds, self.config.data.ignore_index
                )
                strategy_losses = self.criterion.strategy_loss(
                    diffusion_for_strategy, probabilities, seeds
                )
                strategy_losses["loss_srd_total"].backward()
                if self.config.train.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.diffuser.parameters(), self.config.train.grad_clip_norm
                    )
                self.strategy_optimizer.step()
                diffused_coverage = diffusion_for_strategy.coverage.mean()
                threshold_mean = diffusion_for_strategy.thresholds.mean()

            steps += 1
            self.global_step += 1
            seed_coverage = (
                probabilities.sum() * 0.0
                if seeds is None
                else seeds.ne(self.config.data.ignore_index).float().mean()
            )
            coarse_coverage = coarse_labels.ne(
                self.config.data.ignore_index
            ).float().mean()
            values = {
                **segmentation_losses,
                **strategy_losses,
                "coarse_coverage": coarse_coverage,
                "seed_coverage": seed_coverage,
                "diffused_coverage": diffused_coverage,
                "threshold_mean": threshold_mean,
            }
            scalars = {name: float(value.detach().float().cpu()) for name, value in values.items()}
            for name, value in scalars.items():
                totals[name] = totals.get(name, 0.0) + value
                if self.writer is not None:
                    self.writer.add_scalar(f"train_step/{name}", value, self.global_step)
            progress.set_postfix(
                loss=f"{scalars['loss_seg_total']:.4f}",
                coverage=f"{scalars['diffused_coverage']:.2%}",
                lr=f"{model_lr:.2g}",
            )
            if self.config.train.log_interval > 0 and steps % self.config.train.log_interval == 0:
                now = time.perf_counter()
                LOGGER.info(
                    "epoch=%d step=%d/%d iter_s=%.3f seg=%.5f srd=%.5f "
                    "seed=%.4f diffused=%.4f threshold=%.4f lr=%.8g srd_lr=%.8g",
                    epoch + 1,
                    steps,
                    len(self.data_loader),
                    (now - log_started) / (steps - logged_steps),
                    scalars["loss_seg_total"],
                    scalars["loss_srd_total"],
                    scalars["seed_coverage"],
                    scalars["diffused_coverage"],
                    scalars["threshold_mean"],
                    model_lr,
                    strategy_lr,
                )
                log_started, logged_steps = now, steps
        if steps == 0:
            raise RuntimeError("training data loader produced no batches")
        metrics = {name: total / steps for name, total in totals.items()}
        metrics["num_steps"] = float(steps)
        return metrics

    def _state(self, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
        return {
            "format_version": 1,
            "architecture": self.architecture,
            "epoch": epoch,
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "model_state_dict": self.model.state_dict(),
            "diffuser_state_dict": self.diffuser.state_dict(),
            "model_optimizer_state_dict": self.model_optimizer.state_dict(),
            "strategy_optimizer_state_dict": self.strategy_optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "metrics": metrics,
            "config": asdict(self.config),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "loader_rng_state": (
                self.loader_generator.get_state() if self.loader_generator else None
            ),
        }

    def resume(self, path: str | Path) -> None:
        checkpoint = torch.load(
            Path(path).expanduser().resolve(), map_location="cpu", weights_only=False
        )
        if checkpoint.get("architecture") != self.architecture:
            raise ValueError(
                f"checkpoint architecture is {checkpoint.get('architecture')!r}; "
                f"expected {self.architecture!r}"
            )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.diffuser.load_state_dict(checkpoint["diffuser_state_dict"])
        self.model_optimizer.load_state_dict(checkpoint["model_optimizer_state_dict"])
        self.strategy_optimizer.load_state_dict(checkpoint["strategy_optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.global_step = int(checkpoint.get("global_step", 0))
        self.best_loss = float(checkpoint.get("best_loss", float("inf")))
        self.best_epoch = int(checkpoint.get("best_epoch", -1))
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if checkpoint.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
        if self.loader_generator is not None and checkpoint.get("loader_rng_state") is not None:
            self.loader_generator.set_state(checkpoint["loader_rng_state"])
        LOGGER.info(
            "resumed %s at epoch=%d global_step=%d best_loss=%.8f",
            path,
            self.start_epoch + 1,
            self.global_step,
            self.best_loss,
        )

    def fit(self) -> dict[str, float]:
        if self.start_epoch >= self.config.train.epochs:
            raise ValueError("checkpoint already reached configured training epochs")
        final_metrics: dict[str, float] = {}
        try:
            for epoch in range(self.start_epoch, self.config.train.epochs):
                metrics = self._train_epoch(epoch)
                final_metrics = metrics
                for name, value in metrics.items():
                    if self.writer is not None:
                        self.writer.add_scalar(f"train_epoch/{name}", value, epoch + 1)
                LOGGER.info("epoch=%d/%d metrics=%s", epoch + 1, self.config.train.epochs, metrics)
                epoch_loss = float(metrics["loss_seg_total"])
                if epoch >= self.config.srd.warmup_epochs and epoch_loss < self.best_loss:
                    self.best_loss = epoch_loss
                    self.best_epoch = epoch
                    path = self.output_dir / "best.pth"
                    save_checkpoint(path, self._state(epoch, metrics))
                    LOGGER.info("saved best checkpoint %s loss=%.8f", path, epoch_loss)
                if (
                    epoch + 1
                ) % self.config.train.save_interval == 0 or epoch + 1 == self.config.train.epochs:
                    path = self.output_dir / f"epoch_{epoch + 1:04d}.pth"
                    save_checkpoint(path, self._state(epoch, metrics))
                    LOGGER.info("saved checkpoint %s", path)
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None
        return final_metrics
