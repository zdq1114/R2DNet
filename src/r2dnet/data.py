"""CSV raster loading and deterministic training-chip sampling."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import Dataset

CHESAPEAKE_NLCD_CODES = (11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95)


@dataclass(frozen=True)
class SceneRecord:
    image: Path
    label: Path
    reference: Path | None = None


def _resolve_csv_value(row: dict[str, str], aliases: Sequence[str], csv_path: Path) -> Path:
    value = next((row.get(name, "").strip() for name in aliases if row.get(name, "").strip()), None)
    if value is None:
        raise ValueError(f"{csv_path} requires one of columns {list(aliases)}")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else csv_path.parent / path).resolve()


def read_scene_csv(path: str | Path, limit: int = 0) -> list[SceneRecord]:
    """Read ModuSeg/Paraformer-compatible ``image_fn,label_fn`` CSV files."""

    path = Path(path).expanduser().resolve()
    records: list[SceneRecord] = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            reference_value = next(
                (
                    row.get(name, "").strip()
                    for name in (
                        "reference_fn",
                        "reference",
                        "ground_truth_fn",
                        "ground_truth",
                        "reference_path",
                    )
                    if row.get(name, "").strip()
                ),
                None,
            )
            reference = None
            if reference_value is not None:
                candidate = Path(reference_value).expanduser()
                reference = (
                    candidate if candidate.is_absolute() else path.parent / candidate
                ).resolve()
            records.append(
                SceneRecord(
                    _resolve_csv_value(row, ("image_fn", "image", "naip", "image_path"), path),
                    _resolve_csv_value(row, ("label_fn", "label", "nlcd", "label_path"), path),
                    reference,
                )
            )
            if limit > 0 and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"no scenes found in {path}")
    return records


def validate_records(
    records: Sequence[SceneRecord],
    source_band_count: int | None = None,
    allow_reference_crs_mismatch: bool = False,
) -> None:
    for record in records:
        if not record.image.is_file():
            raise FileNotFoundError(f"image not found: {record.image}")
        if not record.label.is_file():
            raise FileNotFoundError(f"label not found: {record.label}")
        with rasterio.open(record.image) as image, rasterio.open(record.label) as label:
            if source_band_count is not None and image.count != source_band_count:
                raise ValueError(
                    f"{record.image} has {image.count} bands, expected exactly {source_band_count}"
                )
            if image.shape != label.shape:
                raise ValueError(f"raster shape mismatch for {record.image}")
            if image.transform != label.transform or image.crs != label.crs:
                raise ValueError(f"image and label grids are not aligned for {record.image}")
        if record.reference is not None:
            if not record.reference.is_file():
                raise FileNotFoundError(f"reference not found: {record.reference}")
            with rasterio.open(record.image) as image, rasterio.open(record.reference) as reference:
                if image.shape != reference.shape:
                    raise ValueError(f"reference shape mismatch for {record.image}")
                crs_mismatch = (
                    image.crs != reference.crs and not allow_reference_crs_mismatch
                )
                if image.transform != reference.transform or crs_mismatch:
                    raise ValueError(f"image and reference grids are not aligned for {record.image}")


@dataclass(frozen=True)
class ChesapeakeLabelCodec:
    """Encode raw raster labels, optionally with a many-to-one class mapping.

    The historical class name is retained for checkpoint/script compatibility;
    ``RasterLabelCodec`` below is the dataset-neutral public alias.
    """
    class_codes: tuple[int, ...] = CHESAPEAKE_NLCD_CODES
    ignore_codes: tuple[int, ...] = (0,)
    ignore_index: int = -100
    raw_to_class: dict[int, int] | None = None

    def __post_init__(self) -> None:
        if not self.class_codes or len(set(self.class_codes)) != len(self.class_codes):
            raise ValueError("class_codes must be non-empty and unique")
        mapping = self.raw_to_class or {
            code: index for index, code in enumerate(self.class_codes)
        }
        if set(mapping) & set(self.ignore_codes):
            raise ValueError("class_codes and ignore_codes must be disjoint")
        if any(index < 0 or index >= len(self.class_codes) for index in mapping.values()):
            raise ValueError("raw_to_class contains an invalid destination class index")

    def encode(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw)
        encoded = np.full(raw.shape, self.ignore_index, dtype=np.int64)
        mapping = self.raw_to_class or {
            code: index for index, code in enumerate(self.class_codes)
        }
        for code, index in mapping.items():
            encoded[raw == code] = index
        known = np.isin(raw, np.asarray((*mapping.keys(), *self.ignore_codes)))
        if not bool(known.all()):
            raise ValueError(f"label contains unconfigured raw codes: {np.unique(raw[~known])[:20].tolist()}")
        return encoded


class ChesapeakeCSVDataset(Dataset):
    """Deterministic virtual-chip raster dataset with epoch-dependent windows."""

    def __init__(
        self,
        csv_path: str | Path,
        *,
        chip_size: int,
        chips_per_tile: int,
        input_bands: int,
        image_mean: Sequence[float],
        image_std: Sequence[float],
        label_codec: ChesapeakeLabelCodec,
        seed: int = 0,
        random_flip: bool = False,
        validate: bool = True,
        source_band_count: int | None = None,
        input_band_indices: Sequence[int] | None = None,
        image_clip_min: float | None = None,
        image_clip_max: float | None = None,
        allow_reference_crs_mismatch: bool = False,
    ) -> None:
        self.records = read_scene_csv(csv_path)
        if validate:
            validate_records(
                self.records,
                source_band_count,
                allow_reference_crs_mismatch=allow_reference_crs_mismatch,
            )
        self.chip_size = int(chip_size)
        self.chips_per_tile = int(chips_per_tile)
        self.input_bands = int(input_bands)
        self.mean = np.asarray(image_mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(image_std, dtype=np.float32)[:, None, None]
        self.codec = label_codec
        self.seed = int(seed)
        self.epoch = 0
        self.random_flip = bool(random_flip)
        self.source_band_count = source_band_count
        self.band_indices = tuple(
            int(index) for index in (input_band_indices or range(1, self.input_bands + 1))
        )
        if len(self.band_indices) != self.input_bands or len(set(self.band_indices)) != len(
            self.band_indices
        ):
            raise ValueError("input_band_indices must contain input_bands unique entries")
        if min(self.band_indices) < 1:
            raise ValueError("input_band_indices are one-based and must be positive")
        self.image_clip_min = image_clip_min
        self.image_clip_max = image_clip_max
        if (image_clip_min is None) != (image_clip_max is None):
            raise ValueError("image clip bounds must be provided together")
        if self.mean.shape[0] != self.input_bands or self.std.shape[0] != self.input_bands:
            raise ValueError("normalization statistics must match input_bands")
        if np.any(self.std <= 0) or self.chip_size <= 0 or self.chips_per_tile <= 0:
            raise ValueError("standard deviations and chip settings must be positive")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.records) * self.chips_per_tile

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index // self.chips_per_tile]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(index)]))
        with rasterio.open(record.image) as image_source, rasterio.open(record.label) as label_source:
            if self.source_band_count is not None and image_source.count != self.source_band_count:
                raise ValueError(
                    f"{record.image} has {image_source.count} bands, "
                    f"expected exactly {self.source_band_count}"
                )
            if image_source.count < self.input_bands:
                raise ValueError(f"{record.image} has fewer than {self.input_bands} bands")
            if max(self.band_indices) > image_source.count:
                raise ValueError(
                    f"{record.image} has {image_source.count} bands but selection requests "
                    f"band {max(self.band_indices)}"
                )
            if image_source.height < self.chip_size or image_source.width < self.chip_size:
                raise ValueError(f"scene is smaller than chip_size={self.chip_size}: {record.image}")
            row = int(rng.integers(0, image_source.height - self.chip_size + 1))
            col = int(rng.integers(0, image_source.width - self.chip_size + 1))
            window = Window(col, row, self.chip_size, self.chip_size)
            image = image_source.read(self.band_indices, window=window).astype(np.float32)
            label = self.codec.encode(label_source.read(1, window=window))
        if self.image_clip_min is not None:
            np.clip(image, self.image_clip_min, self.image_clip_max, out=image)
        image = (image - self.mean) / self.std
        vertical_flip = self.random_flip and bool(rng.integers(0, 2))
        horizontal_flip = self.random_flip and bool(rng.integers(0, 2))
        if vertical_flip:
            image, label = image[:, ::-1, :], label[::-1, :]
        if horizontal_flip:
            image, label = image[:, :, ::-1], label[:, ::-1]
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "coarse_label": torch.from_numpy(np.ascontiguousarray(label)).long(),
            "metadata": {
                "image_path": str(record.image),
                "label_path": str(record.label),
                "row": row,
                "col": col,
                "height": self.chip_size,
                "width": self.chip_size,
                "vertical_flip": vertical_flip,
                "horizontal_flip": horizontal_flip,
            },
        }


def srd_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    if len({tuple(sample["image"].shape[-2:]) for sample in samples}) != 1:
        raise ValueError("all samples in a batch must have the same spatial shape")
    return {
        "images": torch.stack([sample["image"] for sample in samples]),
        "coarse_labels": torch.stack([sample["coarse_label"] for sample in samples]),
        "metadata": [sample["metadata"] for sample in samples],
    }


# Dataset-neutral names for new integrations. Keep the Chesapeake names above
# as aliases-by-definition so existing imports and experiments remain valid.
RasterLabelCodec = ChesapeakeLabelCodec
RasterCSVDataset = ChesapeakeCSVDataset
