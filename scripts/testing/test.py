#!/usr/bin/env python3
"""Sliding-window inference for an RP-block + SRD training checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from r2dnet import (
    CCLC_CODE_TO_TARGET4,
    NLCD_CODE_TO_TARGET4,
    TARGET4_NAMES,
    build_r2dnet,
    load_r2dnet_config,
    metrics_from_confusion,
    reclassify_codes,
    target4_confusion,
)
from r2dnet.inference import (
    TileInferenceDataset,
    collect_items,
    save_outputs,
    save_target4_products,
)
from r2dnet.utils import seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/chesapeake/chesapeake_ny_rrg_srd.yaml",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for inference products. Defaults to "
            "<config train.output_dir>/infer."
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="Directory containing *_lc.tif references; defaults to each image directory.",
    )
    parser.add_argument("--overlay-alpha", type=float, default=0.55)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip scenes with a complete per-scene metrics JSON and all output "
            "products. An interrupted/incomplete scene is inferred again."
        ),
    )
    return parser.parse_args()


def predict_tile(model, item, config, args, device: torch.device):
    chip_size = config.data.chip_size
    overlap = chip_size // 2 if args.overlap is None else args.overlap
    if not 0 <= overlap < chip_size:
        raise ValueError("overlap must be in [0, chip_size)")
    dataset = TileInferenceDataset(
        item.image_path,
        chip_size=chip_size,
        stride=chip_size - overlap,
        input_bands=config.data.input_bands,
        image_mean=config.data.image_mean,
        image_std=config.data.image_std,
        source_band_count=config.data.source_band_count,
        input_band_indices=config.data.input_band_indices,
        image_clip_min=config.data.image_clip_min,
        image_clip_max=config.data.image_clip_max,
    )
    options = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        options.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(**options)
    scores = np.zeros((config.model.num_classes, dataset.height, dataset.width), dtype=np.float32)
    kernel = np.ones((chip_size, chip_size), dtype=np.float32)
    border = overlap // 2
    if border > 0 and chip_size > 2 * border:
        kernel[border:-border, border:-border] = 5.0
    with torch.inference_mode():
        for images, coordinates in tqdm(loader, desc=item.image_path.name, leave=False):
            images = images.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                logits = model(images)["logits"]
            batch_scores = logits.float().cpu().numpy()
            for batch_index, coordinate in enumerate(coordinates.numpy()):
                row, col, height, width = map(int, coordinate)
                scores[:, row : row + height, col : col + width] += (
                    batch_scores[batch_index, :, :height, :width] * kernel[:height, :width]
                )
    with rasterio.open(item.image_path) as source:
        profile = source.profile.copy()
    return scores.argmax(axis=0).astype(np.uint8), profile


def reference_path_for_image(
    image_path: Path,
    reference_dir: Path | None,
    csv_reference: Path | None = None,
) -> Path:
    if csv_reference is not None:
        return csv_reference
    stem = image_path.stem
    stem = stem.removesuffix("_naip-new")
    directory = reference_dir if reference_dir is not None else image_path.parent
    return directory / f"{stem}_lc.tif"


def evaluate_target4(
    prediction: np.ndarray,
    reference_path: Path,
    prediction_profile: dict,
    reference_to_target4: dict[int, int],
    allow_reference_crs_mismatch: bool = False,
) -> tuple[np.ndarray, dict]:
    with rasterio.open(reference_path) as reference_source:
        if reference_source.shape != prediction.shape:
            raise ValueError(
                f"reference shape {reference_source.shape} != prediction shape "
                f"{prediction.shape}: {reference_path}"
            )
        prediction_crs = prediction_profile.get("crs")
        prediction_transform = prediction_profile.get("transform")
        crs_mismatch = (
            reference_source.crs != prediction_crs
            and not allow_reference_crs_mismatch
        )
        if crs_mismatch or not reference_source.transform.almost_equals(prediction_transform):
            raise ValueError(f"reference grid is not aligned with prediction: {reference_path}")
        reference_codes = reference_source.read(1)
    reference = reclassify_codes(reference_codes, reference_to_target4)
    confusion = target4_confusion(prediction, reference)
    return confusion, metrics_from_confusion(confusion)


def _report_output_paths(report: dict, output_dir: Path) -> list[Path]:
    values = [
        *report.get("class_prediction", {}).values(),
        *report.get("target4_outputs", {}).values(),
    ]
    paths = []
    for value in values:
        path = Path(value).expanduser()
        paths.append(path if path.is_absolute() else output_dir / path)
    return paths


def load_completed_report(item, output_dir: Path) -> dict | None:
    """Return a prior scene report only when it is a complete resume marker."""

    report_path = output_dir / f"{item.image_path.stem}_target4_metrics.json"
    if not report_path.is_file():
        return None
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        report_image = Path(report["image"]).expanduser().resolve()
    except (KeyError, TypeError):
        return None
    if report_image != item.image_path.expanduser().resolve():
        return None
    output_paths = _report_output_paths(report, output_dir)
    if not output_paths or any(not path.is_file() for path in output_paths):
        return None
    return report


def resume_confusion(
    report: dict,
    reference_mapping: dict[int, int],
    allow_reference_crs_mismatch: bool,
) -> tuple[np.ndarray | None, dict | None]:
    """Recompute confusion cheaply from saved products for exact aggregation."""

    reference_value = report.get("reference")
    target_value = report.get("target4_outputs", {}).get("target4_geotiff")
    if not reference_value or not target_value:
        return None, None
    reference_path = Path(reference_value).expanduser()
    target_path = Path(target_value).expanduser()
    if not reference_path.is_file() or not target_path.is_file():
        return None, None
    with rasterio.open(target_path) as source:
        target4 = source.read(1)
        profile = source.profile.copy()
    return evaluate_target4(
        target4,
        reference_path,
        profile,
        reference_mapping,
        allow_reference_crs_mismatch,
    )


def main() -> None:
    args = parse_args()
    if args.limit < 0 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("limit/loader arguments are invalid")
    if not 0 <= args.overlay_alpha <= 1:
        raise ValueError("--overlay-alpha must be in [0, 1]")
    config = load_r2dnet_config(args.config)
    prediction_mapping = (
        dict(config.data.prediction_code_to_target4)
        if config.data.prediction_code_to_target4
        else dict(NLCD_CODE_TO_TARGET4)
    )
    reference_mapping = (
        dict(config.data.reference_to_target4)
        if config.data.reference_to_target4
        else dict(CCLC_CODE_TO_TARGET4)
    )
    input_path = args.input
    if input_path is None:
        if config.data.val_csv is None:
            raise ValueError("provide --input or configure data.val_csv")
        input_path = Path(config.data.val_csv)
        if not input_path.is_absolute():
            input_path = PROJECT_ROOT / input_path
    requested_cuda = args.device.startswith("cuda")
    device = torch.device(args.device if not requested_cuda or torch.cuda.is_available() else "cpu")
    seed_everything(config.seed)
    checkpoint = torch.load(
        args.checkpoint.expanduser().resolve(), map_location="cpu", weights_only=False
    )
    supported_architectures = {"r2dnet"}
    if checkpoint.get("architecture") not in supported_architectures:
        raise ValueError(
            "checkpoint is not a supported RP-SRD checkpoint: "
            f"{checkpoint.get('architecture')!r}"
        )
    model = build_r2dnet(config.model, config.data)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    items = collect_items(input_path, recursive=False, limit=args.limit)
    if args.output_dir is None:
        training_output_dir = Path(config.train.output_dir).expanduser()
        if not training_output_dir.is_absolute():
            training_output_dir = PROJECT_ROOT / training_output_dir
        output_dir = (training_output_dir / "infer").resolve()
    else:
        output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Inference output directory: {output_dir}")
    reference_dir = (
        args.reference_dir.expanduser().resolve() if args.reference_dir is not None else None
    )
    aggregate_confusion = np.zeros((len(TARGET4_NAMES), len(TARGET4_NAMES) + 1), dtype=np.int64)
    reports = []
    selected_source_bands = config.data.input_band_indices or list(
        range(1, config.data.input_bands + 1)
    )
    source_rgb_bands = tuple(
        selected_source_bands[index] for index in config.data.rgb_channel_indices
    )
    for index, item in enumerate(items, 1):
        print(f"[{index}/{len(items)}] {item.image_path}")
        if args.resume:
            prior_report = load_completed_report(item, output_dir)
            if prior_report is not None:
                confusion, metrics = resume_confusion(
                    prior_report,
                    reference_mapping,
                    config.data.allow_reference_crs_mismatch,
                )
                prior_report["target4_metrics"] = metrics
                if confusion is not None:
                    aggregate_confusion += confusion
                reports.append(prior_report)
                print("  skipped: complete outputs already exist")
                continue
        prediction, profile = predict_tile(model, item, config, args, device)
        tif_path, png_path = save_outputs(
            prediction,
            profile,
            output_dir,
            item.image_path.stem,
            config.data.raw_class_codes,
            prediction_mapping,
            config.data.class_colors,
        )
        print(f"  saved: {tif_path}")
        print(f"  saved: {png_path}")
        target4, target_outputs = save_target4_products(
            prediction,
            profile,
            item.image_path,
            output_dir,
            item.image_path.stem,
            config.data.raw_class_codes,
            prediction_mapping,
            args.overlay_alpha,
            source_rgb_bands,
        )
        for path in target_outputs.values():
            print(f"  saved: {path}")

        reference_path = reference_path_for_image(
            item.image_path, reference_dir, item.reference_path
        )
        metrics = None
        if reference_path.is_file():
            confusion, metrics = evaluate_target4(
                target4,
                reference_path,
                profile,
                reference_mapping,
                config.data.allow_reference_crs_mismatch,
            )
            aggregate_confusion += confusion
            print(
                f"  target4: PA={metrics['pixel_accuracy']:.4f} "
                f"mIoU={metrics['mean_iou']:.4f} mF1={metrics['mean_f1']:.4f} "
                f"Kappa={metrics['kappa']:.4f}"
            )
        else:
            print(f"  target4 metrics skipped; reference not found: {reference_path}")
        report = {
            "image": str(item.image_path),
            "reference": str(reference_path) if reference_path.is_file() else None,
            "class_prediction": {"geotiff": str(tif_path), "color_png": str(png_path)},
            "target4_outputs": target_outputs,
            "target4_metrics": metrics,
        }
        report_path = output_dir / f"{item.image_path.stem}_target4_metrics.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        reports.append(report)

    evaluated_count = sum(report["target4_metrics"] is not None for report in reports)
    aggregate_metrics = metrics_from_confusion(aggregate_confusion) if evaluated_count > 0 else None
    summary = {
        "model": "RP-block + SRD-supervised semantic segmenter",
        "config": str(args.config.expanduser().resolve()),
        "checkpoint": str(args.checkpoint.expanduser().resolve()),
        "target_classes": list(TARGET4_NAMES),
        "prediction_code_to_target4": {
            str(code): TARGET4_NAMES[target] for code, target in prediction_mapping.items()
        },
        "reference_code_to_target4": {
            str(code): TARGET4_NAMES[target] for code, target in reference_mapping.items()
        },
        "image_count": len(reports),
        "evaluated_image_count": evaluated_count,
        "aggregate_target4_metrics": aggregate_metrics,
        "images": reports,
    }
    summary_path = output_dir / "target4_metrics.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if aggregate_metrics is not None:
        print(
            f"Aggregate target4: PA={aggregate_metrics['pixel_accuracy']:.4f} "
            f"mIoU={aggregate_metrics['mean_iou']:.4f} "
            f"mF1={aggregate_metrics['mean_f1']:.4f} "
            f"Kappa={aggregate_metrics['kappa']:.4f}"
        )
    print(f"Saved target4 report: {summary_path}")


if __name__ == "__main__":
    main()
