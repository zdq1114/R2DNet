#!/usr/bin/env python3
"""Build and visualize an offline global single-neighbor RRG seed cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from r2dnet.config import load_r2dnet_config
from r2dnet.data import RasterLabelCodec, read_scene_csv
from r2dnet.regions import build_region_segmenter, canonicalize_region_map
from r2dnet.rrg import global_single_nearest_class
from r2dnet.seed_generation import (
    _region_mean_spectra,
    _region_modes,
    erode_regions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None, help="Defaults to data.train_csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--partition-size",
        type=int,
        default=None,
        help="Deterministic partition block size; defaults to data.chip_size.",
    )
    parser.add_argument(
        "--segment-batch-size",
        type=int,
        default=None,
        help="FastSLIC batch size; defaults to regions.segment_batch_size.",
    )
    parser.add_argument(
        "--region-workers",
        type=int,
        default=0,
        help=(
            "CPU workers inside a region batch. The default 0 automatically "
            "uses up to 8 workers for FastSLIC and preserves the config value "
            "for other backends."
        ),
    )
    parser.add_argument("--query-chunk-size", type=int, default=65_536)
    parser.add_argument(
        "--exclude-same-tile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require the global 1-NN to come from another source tile.",
    )
    parser.add_argument(
        "--max-preview-size",
        type=int,
        default=0,
        help=(
            "Optional longest-side limit for reliable-region PNGs. "
            "The default 0 preserves the source raster resolution."
        ),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--visualize-only",
        action="store_true",
        help="Regenerate PNGs from an existing cache without rerunning region selection.",
    )
    parser.add_argument(
        "--skip-visualization",
        action="store_true",
        help="Build training cache only; by default every tile receives a PNG preview.",
    )
    return parser.parse_args()


def resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def safe_key(path: Path, used: set[str]) -> str:
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("._") or "tile"
    key = base
    if key in used:
        digest = hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:10]
        key = f"{base}_{digest}"
    used.add(key)
    return key


def pad_block(array: np.ndarray, height: int, width: int) -> np.ndarray:
    pad_h = height - array.shape[-2]
    pad_w = width - array.shape[-1]
    if pad_h < 0 or pad_w < 0:
        raise ValueError("target block is smaller than source array")
    if pad_h == 0 and pad_w == 0:
        return array
    mode = "reflect" if min(array.shape[-2:]) > 1 else "edge"
    return np.pad(array, ((0, 0), (0, pad_h), (0, pad_w)), mode=mode)


def write_aligned_raster(
    path: Path,
    array: np.ndarray,
    template_path: Path,
    *,
    dtype: str,
    nodata: int | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(template_path) as template:
        profile = template.profile.copy()
    profile.update(
        count=1,
        dtype=dtype,
        nodata=nodata,
        compress="deflate",
        predictor=1,
        BIGTIFF="IF_SAFER",
    )
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array.astype(dtype, copy=False), 1)


def iter_block_specs(height: int, width: int, size: int):
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield row, col, min(size, height - row), min(size, width - col)


def partition_tile(
    record,
    *,
    tile_index: int,
    key: str,
    config,
    codec: RasterLabelCodec,
    segmenter,
    partition_size: int,
    segment_batch_size: int,
    output_dir: Path,
) -> dict:
    band_indices = tuple(config.data.input_band_indices or range(1, config.data.input_bands + 1))
    rgb_positions = tuple(config.data.rgb_channel_indices)
    with rasterio.open(record.image) as image_source, rasterio.open(record.label) as label_source:
        height, width = image_source.height, image_source.width
        if image_source.shape != label_source.shape:
            raise ValueError(f"image/label shape mismatch: {record.image}")
        region_map = np.empty((height, width), dtype=np.int32)
        specs = list(iter_block_specs(height, width, partition_size))
        next_region = 0
        feature_parts: list[np.ndarray] = []
        class_parts: list[np.ndarray] = []

        for batch_start in tqdm(
            range(0, len(specs), segment_batch_size),
            desc=f"partition {key}",
            unit="batch",
            leave=False,
        ):
            batch_specs = specs[batch_start : batch_start + segment_batch_size]
            spectral_blocks: list[np.ndarray] = []
            label_blocks: list[np.ndarray] = []
            for row, col, block_h, block_w in batch_specs:
                window = Window(col, row, block_w, block_h)
                spectral = image_source.read(band_indices, window=window).astype(np.float32)
                if config.data.image_clip_min is not None:
                    np.clip(
                        spectral,
                        config.data.image_clip_min,
                        config.data.image_clip_max,
                        out=spectral,
                    )
                raw_label = label_source.read(1, window=window)
                encoded_label = codec.encode(raw_label)
                spectral_blocks.append(
                    np.moveaxis(pad_block(spectral, partition_size, partition_size), 0, -1)
                )
                label_blocks.append(encoded_label)

            region_stages = segmenter.segment_stages_batch(
                [spectral[..., rgb_positions] for spectral in spectral_blocks]
            )
            for spectral_padded, coarse, spec, stages in zip(
                spectral_blocks, label_blocks, batch_specs, region_stages, strict=True
            ):
                row, col, block_h, block_w = spec
                spectral = spectral_padded[:block_h, :block_w]
                block_regions = canonicalize_region_map(
                    np.asarray(stages["processed"])[:block_h, :block_w],
                    (block_h, block_w),
                )
                num_regions = int(block_regions.max()) + 1
                region_classes = _region_modes(
                    block_regions,
                    coarse,
                    num_regions=num_regions,
                    num_classes=config.model.num_classes,
                    ignore_index=config.data.ignore_index,
                )
                region_features = _region_mean_spectra(
                    block_regions, spectral, num_regions
                ).astype(np.float32)
                region_map[row : row + block_h, col : col + block_w] = (
                    block_regions + next_region
                ).astype(np.int32)
                feature_parts.append(region_features)
                class_parts.append(region_classes.astype(np.int32))
                next_region += num_regions

    features = np.concatenate(feature_parts, axis=0)
    classes = np.concatenate(class_parts, axis=0)
    if features.shape[0] != next_region or classes.shape[0] != next_region:
        raise RuntimeError("RRG descriptor count does not match region map")

    region_path = output_dir / "regions" / f"{key}.tif"
    descriptor_path = output_dir / "descriptors" / f"{key}.npz"
    write_aligned_raster(region_path, region_map, record.image, dtype="int32", nodata=-1)
    descriptor_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        descriptor_path,
        features=features,
        classes=classes,
        tile_ids=np.full(next_region, tile_index, dtype=np.int32),
    )
    return {
        "key": key,
        "tile_index": tile_index,
        "image_path": str(record.image.resolve()),
        "label_path": str(record.label.resolve()),
        "region_path": str(region_path.relative_to(output_dir)),
        "descriptor_path": str(descriptor_path.relative_to(output_dir)),
        "height": height,
        "width": width,
        "num_regions": next_region,
    }


def class_palette(config) -> np.ndarray:
    fallback = np.asarray(
        [
            [70, 107, 159], [209, 222, 248], [222, 197, 197], [217, 146, 130],
            [235, 0, 0], [171, 0, 0], [179, 172, 159], [104, 171, 95],
            [28, 95, 44], [181, 197, 143], [204, 184, 121], [223, 223, 194],
            [220, 217, 57], [171, 108, 40], [184, 217, 235], [108, 159, 184],
        ],
        dtype=np.uint8,
    )
    colors = config.data.class_colors
    if colors:
        return np.asarray(
            [colors[int(code)] for code in config.data.raw_class_codes], dtype=np.uint8
        )
    if config.model.num_classes <= len(fallback):
        return fallback[: config.model.num_classes]
    return np.asarray(
        plt.get_cmap("tab20", config.model.num_classes)(range(config.model.num_classes))[:, :3]
        * 255,
        dtype=np.uint8,
    )


def labels_rgb(labels: np.ndarray, palette: np.ndarray, ignore_index: int) -> np.ndarray:
    output = np.full((*labels.shape, 3), 32, dtype=np.uint8)
    valid = labels != ignore_index
    output[valid] = palette[labels[valid]]
    return output


def stretch_rgb(array: np.ndarray) -> np.ndarray:
    rgb = np.moveaxis(array.astype(np.float32), 0, -1)
    low = np.nanpercentile(rgb, 2, axis=(0, 1), keepdims=True)
    high = np.nanpercentile(rgb, 98, axis=(0, 1), keepdims=True)
    rgb = np.clip((rgb - low) / np.maximum(high - low, 1e-6), 0, 1)
    return np.rint(rgb * 255).astype(np.uint8)


def preview_arrays(entry: dict, config, output_dir: Path, max_size: int):
    scale = (
        1.0
        if max_size == 0
        else min(1.0, max_size / max(entry["height"], entry["width"]))
    )
    out_h = max(1, int(round(entry["height"] * scale)))
    out_w = max(1, int(round(entry["width"] * scale)))
    band_indices = tuple(config.data.input_band_indices or range(1, config.data.input_bands + 1))
    rgb_bands = tuple(band_indices[index] for index in config.data.rgb_channel_indices)
    with rasterio.open(entry["image_path"]) as source:
        image = source.read(
            rgb_bands,
            out_shape=(3, out_h, out_w),
            resampling=Resampling.bilinear,
        )
    def read_cache(relative: str) -> np.ndarray:
        with rasterio.open(output_dir / relative) as source:
            return source.read(
                1, out_shape=(out_h, out_w), resampling=Resampling.nearest
            )

    return (
        stretch_rgb(image),
        read_cache(entry["region_path"]).astype(np.int64),
        read_cache(entry["reliable_mask_path"]).astype(bool),
    )


def visualize_tile(entry: dict, config, output_dir: Path, max_size: int) -> None:
    rgb, regions, reliable = preview_arrays(entry, config, output_dir, max_size)
    palette = class_palette(config)
    with np.load(output_dir / entry["descriptor_path"]) as archive:
        region_classes = archive["classes"]
    initial_labels = region_classes[regions]
    initial = labels_rgb(initial_labels, palette, config.data.ignore_index)
    reliable_overlay = rgb.copy()
    reliable_overlay[reliable] = np.rint(
        0.35 * rgb[reliable] + 0.65 * initial[reliable]
    ).astype(np.uint8)
    destination = output_dir / "visualizations" / f"{entry['key']}_reliable_regions.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(reliable_overlay).save(destination)


def main() -> None:
    args = parse_args()
    config_path = resolve_project_path(args.config)
    config = load_r2dnet_config(config_path)
    csv_path = resolve_project_path(args.csv or config.data.train_csv)
    output_dir = resolve_project_path(args.output_dir)
    manifest_path = output_dir / "manifest.json"
    if args.visualize_only:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"RRG cache manifest not found: {manifest_path}")
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        entries = manifest.get("tiles", [])
        if not entries:
            raise ValueError(f"RRG cache contains no tiles: {manifest_path}")
        for entry in tqdm(entries, desc="render RRG visualizations", unit="tile"):
            visualize_tile(entry, config, output_dir, args.max_preview_size)
        print(
            f"Rendered {len(entries)} reliable-region visualizations to "
            f"{output_dir / 'visualizations'}"
        )
        return
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"RRG cache already exists; pass --overwrite: {manifest_path}")
    partition_size = args.partition_size or config.data.chip_size
    segment_batch_size = args.segment_batch_size or config.regions.segment_batch_size
    if min(partition_size, segment_batch_size, args.query_chunk_size) < 1:
        raise ValueError("partition, batch, and query chunk sizes must be positive")
    if args.region_workers < 0:
        raise ValueError("--region-workers must be non-negative")
    if args.max_preview_size < 0:
        raise ValueError("--max-preview-size must be non-negative")
    output_dir.mkdir(parents=True, exist_ok=True)

    records = read_scene_csv(csv_path, limit=args.limit)
    config.regions.device = args.device
    if args.region_workers > 0:
        config.regions.region_postprocess_workers = args.region_workers
    elif config.regions.backend.strip().lower() == "fastslic":
        config.regions.region_postprocess_workers = min(8, os.cpu_count() or 1)
    segmenter = build_region_segmenter(config.regions)
    codec = RasterLabelCodec(
        tuple(config.data.raw_class_codes),
        tuple(config.data.raw_ignore_codes),
        config.data.ignore_index,
        dict(config.data.raw_to_class),
    )
    used_keys: set[str] = set()
    entries = []
    for tile_index, record in enumerate(records):
        key = safe_key(record.image, used_keys)
        entries.append(
            partition_tile(
                record,
                tile_index=tile_index,
                key=key,
                config=config,
                codec=codec,
                segmenter=segmenter,
                partition_size=partition_size,
                segment_batch_size=segment_batch_size,
                output_dir=output_dir,
            )
        )

    feature_parts, class_parts, tile_parts = [], [], []
    offsets = [0]
    for entry in entries:
        archive = np.load(output_dir / entry["descriptor_path"])
        feature_parts.append(archive["features"])
        class_parts.append(archive["classes"])
        tile_parts.append(archive["tile_ids"])
        offsets.append(offsets[-1] + archive["classes"].shape[0])
    features = np.concatenate(feature_parts)
    classes = np.concatenate(class_parts)
    tile_ids = np.concatenate(tile_parts)
    print(
        f"Global RRG bank: tiles={len(entries)} regions={len(classes)} "
        f"bands={features.shape[1]} exclude_same_tile={args.exclude_same_tile} "
        f"region_workers={config.regions.region_postprocess_workers}"
    )
    accepted, nearest, distances = global_single_nearest_class(
        features,
        classes,
        tile_ids,
        ignore_index=config.data.ignore_index,
        exclude_same_tile=args.exclude_same_tile,
        query_chunk_size=args.query_chunk_size,
    )
    np.savez_compressed(
        output_dir / "global_regions.npz",
        features=features,
        classes=classes,
        tile_ids=tile_ids,
        accepted=accepted,
        nearest=nearest,
        nearest_distance=distances,
    )

    for index, entry in enumerate(tqdm(entries, desc="write RRG cache", unit="tile")):
        begin, end = offsets[index], offsets[index + 1]
        with rasterio.open(output_dir / entry["region_path"]) as source:
            regions = source.read(1).astype(np.int64)
        tile_classes = classes[begin:end]
        tile_accepted = accepted[begin:end]
        reliable_mask = tile_accepted[regions]
        eroded = erode_regions(regions, tile_accepted, config.regions.erosion_radius)
        seeds = np.full(regions.shape, config.data.ignore_index, dtype=np.int16)
        seeds[eroded] = tile_classes[regions[eroded]].astype(np.int16)
        reliable_path = output_dir / "reliable_masks" / f"{entry['key']}.tif"
        seed_path = output_dir / "seeds" / f"{entry['key']}.tif"
        write_aligned_raster(
            reliable_path,
            reliable_mask.astype(np.uint8),
            Path(entry["image_path"]),
            dtype="uint8",
            nodata=0,
        )
        write_aligned_raster(
            seed_path,
            seeds,
            Path(entry["image_path"]),
            dtype="int16",
            nodata=config.data.ignore_index,
        )
        entry["reliable_mask_path"] = str(reliable_path.relative_to(output_dir))
        entry["seed_path"] = str(seed_path.relative_to(output_dir))
        entry["valid_regions"] = int((tile_classes != config.data.ignore_index).sum())
        entry["reliable_regions"] = int(tile_accepted.sum())
        entry["reliable_region_fraction"] = float(
            tile_accepted.sum() / max((tile_classes != config.data.ignore_index).sum(), 1)
        )
        entry["seed_pixel_fraction"] = float(eroded.mean())
        if not args.skip_visualization:
            visualize_tile(
                entry,
                config,
                output_dir,
                args.max_preview_size,
            )

    manifest = {
        "format": "r2dnet_rrg_v1",
        "method": "global_single_nearest_class",
        "config_path": str(config_path),
        "csv_path": str(csv_path),
        "ignore_index": config.data.ignore_index,
        "num_classes": config.model.num_classes,
        "raw_class_codes": config.data.raw_class_codes,
        "region_backend": config.regions.backend,
        "region_config": asdict(config.regions),
        "partition_size": partition_size,
        "exclude_same_tile": args.exclude_same_tile,
        "erosion_radius": config.regions.erosion_radius,
        "tiles": entries,
    }
    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(f"RRG cache saved to {output_dir}")
    if not args.skip_visualization:
        print(f"Per-tile visualizations saved to {output_dir / 'visualizations'}")


if __name__ == "__main__":
    main()
