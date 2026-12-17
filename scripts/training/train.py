#!/usr/bin/env python3
"""Train the independent RP-block + SRD model."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from r2dnet import SemanticRegionDiffusion, build_r2dnet, load_r2dnet_config
from r2dnet.criterion import SRDTrainingCriterion
from r2dnet.data import RasterCSVDataset, RasterLabelCodec, srd_collate
from r2dnet.engine import R2DNetTrainer
from r2dnet.utils import seed_everything, save_training_config_snapshot

LOGGER = logging.getLogger(__name__)


class TqdmLoggingHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            tqdm.write(self.format(record), file=self.stream)
            self.flush()
        except Exception:  # noqa: BLE001 - logging handlers must not leak formatting errors
            self.handleError(record)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/chesapeake/chesapeake_ny_rrg_srd.yaml",
    )
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    config = load_r2dnet_config(args.config)
    csv_path = args.train_csv or config.data.train_csv
    if csv_path is None:
        raise ValueError("provide --train-csv or data.train_csv")
    csv_path = Path(csv_path).expanduser()
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    requested_cuda = args.device.startswith("cuda")
    device = torch.device(args.device if not requested_cuda or torch.cuda.is_available() else "cpu")
    # Keep the frozen proposal model on the same device selected for training.
    config.regions.device = str(device)
    output_dir = Path(args.output_dir or config.train.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_config = asdict(config)
    resolved_config["data"]["train_csv"] = str(csv_path)
    resolved_config["train"]["output_dir"] = str(output_dir)
    resolved_config["runtime"] = {
        "config_path": str(args.config.expanduser().resolve()),
        "device": str(device),
        "resume_checkpoint": (
            str(args.resume.expanduser().resolve()) if args.resume is not None else None
        ),
    }
    source_snapshot, resolved_snapshot = save_training_config_snapshot(
        source_path=args.config,
        output_dir=output_dir,
        resolved_config=resolved_config,
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[TqdmLoggingHandler(), logging.FileHandler(output_dir / "train.log")],
    )
    LOGGER.info(
        "saved training configuration source=%s resolved=%s",
        source_snapshot,
        resolved_snapshot,
    )
    seed_everything(config.seed)
    codec = RasterLabelCodec(
        tuple(config.data.raw_class_codes),
        tuple(config.data.raw_ignore_codes),
        config.data.ignore_index,
        dict(config.data.raw_to_class),
    )
    dataset = RasterCSVDataset(
        csv_path,
        chip_size=config.data.chip_size,
        chips_per_tile=config.data.chips_per_tile,
        input_bands=config.data.input_bands,
        image_mean=config.data.image_mean,
        image_std=config.data.image_std,
        label_codec=codec,
        seed=config.seed,
        random_flip=config.data.random_flip,
        source_band_count=config.data.source_band_count,
        input_band_indices=config.data.input_band_indices,
        image_clip_min=config.data.image_clip_min,
        image_clip_max=config.data.image_clip_max,
        allow_reference_crs_mismatch=config.data.allow_reference_crs_mismatch,
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=srd_collate,
        generator=generator,
        worker_init_fn=seed_worker,
        persistent_workers=False,
    )
    model = build_r2dnet(config.model, config.data).to(device)
    diffuser = SemanticRegionDiffusion(config.model.num_classes, config.srd).to(device)
    criterion = SRDTrainingCriterion(config.srd, config.data.ignore_index).to(device)
    LOGGER.info(
        "architecture=%s backbone=%s dataset=%s label_source=%s "
        "source_bands=%d input_bands=%d "
        "device=%s samples=%d batches=%d model_parameters=%d "
        "strategy_parameters=%d diffusion_steps=%d seed_method=%s region_backend=%s "
        "segment_batch_size=%d region_postprocess_workers=%d",
        config.model.architecture_name,
        config.model.backbone_name,
        config.data.dataset_name,
        config.data.label_source,
        config.data.source_band_count,
        config.data.input_bands,
        device,
        len(dataset),
        len(loader),
        sum(parameter.numel() for parameter in model.parameters()),
        sum(parameter.numel() for parameter in diffuser.parameters()),
        config.srd.diffusion_steps,
        config.srd.seed_method,
        config.regions.backend,
        config.regions.segment_batch_size,
        config.regions.region_postprocess_workers,
    )
    trainer = R2DNetTrainer(
        model=model,
        diffuser=diffuser,
        criterion=criterion,
        data_loader=loader,
        device=device,
        config=config,
        output_dir=output_dir,
        loader_generator=generator,
    )
    if args.resume is not None:
        trainer.resume(args.resume)
    trainer.fit()


if __name__ == "__main__":
    main()
