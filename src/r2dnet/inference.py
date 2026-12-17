"""Shared sliding-window inference I/O for RP-SRD."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image
from rasterio.errors import RasterioError, RasterioIOError
from rasterio.windows import Window
from torch.utils.data import Dataset

from .data import read_scene_csv
from .target4 import (
    TARGET4_COLORS_RGB,
    TARGET4_IGNORE,
    prediction_indices_to_target4,
)

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
NLCD_COLORS = {
    0: (0, 0, 0), 11: (70, 107, 159), 12: (209, 222, 248),
    21: (222, 197, 197), 22: (217, 146, 130), 23: (235, 0, 0),
    24: (171, 0, 0), 31: (179, 172, 159), 41: (104, 171, 95),
    42: (28, 95, 44), 43: (181, 197, 143), 52: (204, 184, 121),
    71: (223, 223, 194), 81: (220, 217, 57), 82: (171, 108, 40),
    90: (184, 217, 235), 95: (108, 159, 184),
}


@dataclass(frozen=True)
class InferenceItem:
    image_path: Path
    label_path: Path | None = None
    reference_path: Path | None = None


class TileInferenceDataset(Dataset):
    """Read overlapping chips with one raster handle per worker process."""

    def __init__(self, filename: str | Path, *, chip_size: int, stride: int,
                 input_bands: int, image_mean: list[float], image_std: list[float],
                 source_band_count: int | None = None,
                 input_band_indices: list[int] | None = None,
                 image_clip_min: float | None = None,
                 image_clip_max: float | None = None) -> None:
        self.filename = str(filename)
        self.chip_size = int(chip_size)
        self.input_bands = int(input_bands)
        self.mean = np.asarray(image_mean, dtype=np.float32)[:, None, None]
        self.std = np.asarray(image_std, dtype=np.float32)[:, None, None]
        self.band_indices = tuple(input_band_indices or range(1, self.input_bands + 1))
        self.image_clip_min = image_clip_min
        self.image_clip_max = image_clip_max
        if len(self.band_indices) != self.input_bands:
            raise ValueError("input_band_indices length must equal input_bands")
        self._reader = None
        self._reader_pid = None
        with rasterio.open(self.filename) as source:
            self.height, self.width = source.height, source.width
            self.num_channels, self.dtype = source.count, source.dtypes[0]
        if source_band_count is not None and self.num_channels != source_band_count:
            raise ValueError(
                f"{filename} has {self.num_channels} bands, expected exactly "
                f"{source_band_count}"
            )
        if self.num_channels < self.input_bands:
            raise ValueError(f"{filename} has {self.num_channels} bands, expected {self.input_bands}")
        if max(self.band_indices) > self.num_channels:
            raise ValueError(
                f"{filename} has {self.num_channels} bands but selection requests "
                f"band {max(self.band_indices)}"
            )
        ys = self._positions(self.height, self.chip_size, stride)
        xs = self._positions(self.width, self.chip_size, stride)
        self.chip_coordinates = [(y, x) for y in ys for x in xs]

    @staticmethod
    def _positions(length: int, chip_size: int, stride: int) -> list[int]:
        if stride <= 0:
            raise ValueError("stride must be positive")
        if length <= chip_size:
            return [0]
        positions = list(range(0, length - chip_size, stride))
        positions.append(length - chip_size)
        return list(dict.fromkeys(positions))

    def _get_reader(self):
        process_id = os.getpid()
        if self._reader is None or self._reader_pid != process_id:
            if self._reader is not None:
                self._reader.close()
            self._reader = rasterio.open(self.filename)
            self._reader_pid = process_id
        return self._reader

    def __getitem__(self, index: int) -> tuple[torch.Tensor, np.ndarray]:
        row, col = self.chip_coordinates[index]
        height = min(self.chip_size, self.height - row)
        width = min(self.chip_size, self.width - col)
        try:
            image = self._get_reader().read(
                self.band_indices, window=Window(col, row, width, height)
            )
        except (RasterioError, RasterioIOError):
            image = np.zeros((self.input_bands, height, width), dtype=self.dtype)
        if (height, width) != (self.chip_size, self.chip_size):
            padded = np.zeros((self.input_bands, self.chip_size, self.chip_size), dtype=image.dtype)
            padded[:, :height, :width] = image
            image = padded
        image = image.astype(np.float32)
        if self.image_clip_min is not None:
            np.clip(image, self.image_clip_min, self.image_clip_max, out=image)
        image = (image - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(image)), np.asarray(
            (row, col, height, width), dtype=np.int64
        )

    def __len__(self) -> int:
        return len(self.chip_coordinates)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_reader"] = state["_reader_pid"] = None
        return state

    def __del__(self) -> None:
        reader = getattr(self, "_reader", None)
        if reader is not None:
            reader.close()


def collect_items(path: Path, *, recursive: bool, limit: int) -> list[InferenceItem]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"inference input not found: {path}")
    if path.is_file() and path.suffix.lower() == ".csv":
        return [
            InferenceItem(record.image, record.label, record.reference)
            for record in read_scene_csv(path, limit)
        ]
    if path.is_file():
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"unsupported image type: {path}")
        return [InferenceItem(path)]
    iterator: Iterable[Path] = path.rglob("*") if recursive else path.glob("*")
    images = sorted(item.resolve() for item in iterator if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)
    if limit > 0:
        images = images[:limit]
    if not images:
        raise ValueError(f"no supported images found in {path}")
    return [InferenceItem(image) for image in images]


def save_outputs(
    prediction: np.ndarray,
    profile: dict,
    output_dir: Path,
    stem: str,
    class_codes: list[int],
    code_to_target4: dict[int, int] | None = None,
    class_colors: dict[int, list[int]] | None = None,
) -> tuple[Path, Path]:
    codes = np.asarray(class_codes, dtype=np.uint8)
    raw_prediction = codes[prediction]
    tif_path = output_dir / f"{stem}_prediction.tif"
    png_path = output_dir / f"{stem}_prediction.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_profile = profile.copy()
    output_profile.update(driver="GTiff", dtype="uint8", count=1, nodata=255, compress="deflate")
    colormap = {0: (0, 0, 0)}
    if class_colors:
        colormap.update({int(code): tuple(color) for code, color in class_colors.items()})
    else:
        colormap.update(NLCD_COLORS)
    if code_to_target4 and not class_colors:
        colormap.update(
            {
                int(code): (*TARGET4_COLORS_RGB[target].tolist(),)
                for code, target in code_to_target4.items()
            }
        )
    with rasterio.open(tif_path, "w", **output_profile) as destination:
        destination.write(raw_prediction, 1)
        destination.write_colormap(1, colormap)
    colors = np.zeros((256, 3), dtype=np.uint8)
    for code, color in colormap.items():
        colors[code] = color
    Image.fromarray(colors[raw_prediction]).save(png_path)
    return tif_path, png_path


def read_rgb_preview(
    image_path: Path, source_rgb_bands: tuple[int, int, int]
) -> np.ndarray:
    """Read source bands and convert them to an 8-bit RGB preview."""

    with rasterio.open(image_path) as source:
        rgb = np.moveaxis(source.read(source_rgb_bands), 0, -1)
    if rgb.dtype != np.uint8:
        low, high = np.percentile(rgb, (2.0, 98.0), axis=(0, 1), keepdims=True)
        rgb = np.clip(
            (rgb.astype(np.float32) - low) / np.maximum(high - low, 1e-6),
            0,
            1,
        )
        rgb = np.rint(rgb * 255).astype(np.uint8)
    return rgb


def save_target4_products(
    prediction: np.ndarray,
    profile: dict,
    image_path: Path,
    output_dir: Path,
    stem: str,
    raw_class_codes: list[int],
    prediction_code_to_target4: dict[int, int],
    overlay_alpha: float,
    source_rgb_bands: tuple[int, int, int],
) -> tuple[np.ndarray, dict[str, str]]:
    """Save the common target4 GeoTIFF, color PNG, and RGB overlay products."""

    if not 0.0 <= overlay_alpha <= 1.0:
        raise ValueError("overlay_alpha must be in [0, 1]")
    target = prediction_indices_to_target4(
        prediction, raw_class_codes, prediction_code_to_target4
    )
    target_path = output_dir / f"{stem}_target4.tif"
    color_path = output_dir / f"{stem}_target4.png"
    overlay_path = output_dir / f"{stem}_target4_overlay.jpg"
    output_dir.mkdir(parents=True, exist_ok=True)

    target_profile = profile.copy()
    target_profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=TARGET4_IGNORE,
        compress="deflate",
        photometric="palette",
    )
    with rasterio.open(target_path, "w", **target_profile) as destination:
        destination.write(target, 1)
        destination.write_colormap(
            1,
            {
                index: (*color.tolist(), 255)
                for index, color in enumerate(TARGET4_COLORS_RGB)
            },
        )

    valid = target != TARGET4_IGNORE
    color = np.zeros((*target.shape, 3), dtype=np.uint8)
    color[valid] = TARGET4_COLORS_RGB[target[valid]]
    Image.fromarray(color).save(color_path)

    rgb = read_rgb_preview(image_path, source_rgb_bands)
    if rgb.shape[:2] != target.shape:
        raise ValueError(
            f"source image shape {rgb.shape[:2]} != prediction shape {target.shape}: "
            f"{image_path}"
        )
    overlay = rgb.copy()
    overlay[valid] = np.rint(
        (1.0 - overlay_alpha) * rgb[valid] + overlay_alpha * color[valid]
    ).astype(np.uint8)
    overlay[~valid] = np.rint(0.65 * rgb[~valid]).astype(np.uint8)
    Image.fromarray(overlay).save(overlay_path, quality=92)
    return target, {
        "target4_geotiff": str(target_path),
        "target4_color_png": str(color_path),
        "target4_overlay_jpg": str(overlay_path),
    }
