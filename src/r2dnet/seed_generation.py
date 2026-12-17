"""Backend-neutral initial seeds from image regions and coarse labels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.ndimage import maximum_filter, minimum_filter

from .config import DataConfig, RegionSegmentationConfig
from .regions import RegionSegmenter, build_region_segmenter, canonicalize_region_map


@dataclass
class RegionSeedOutput:
    seeds: torch.Tensor
    original_regions: torch.Tensor
    regions: torch.Tensor
    initial_labels: torch.Tensor
    class_consistent_mask: torch.Tensor
    accepted_mask: torch.Tensor


def _region_modes(
    region_map: np.ndarray,
    coarse_labels: np.ndarray,
    *,
    num_regions: int,
    num_classes: int,
    ignore_index: int,
) -> np.ndarray:
    """Assign each region the majority valid coarse-label class."""

    flat_regions = region_map.reshape(-1)
    flat_labels = coarse_labels.reshape(-1)
    valid = flat_labels != ignore_index
    histogram = np.zeros((num_regions, num_classes), dtype=np.int64)
    if np.any(valid):
        joint = flat_regions[valid] * num_classes + flat_labels[valid]
        histogram = np.bincount(joint, minlength=num_regions * num_classes).reshape(
            num_regions, num_classes
        )
    modes = histogram.argmax(axis=1).astype(np.int64)
    modes[histogram.sum(axis=1) == 0] = ignore_index
    return modes


def _region_mean_spectra(
    region_map: np.ndarray, spectral_image: np.ndarray, num_regions: int
) -> np.ndarray:
    """Compute one mean raw-pixel spectral vector for every region."""

    flat_regions = region_map.reshape(-1)
    flat_pixels = spectral_image.reshape(-1, spectral_image.shape[-1]).astype(np.float64)
    counts = np.bincount(flat_regions, minlength=num_regions).clip(min=1)
    sums = np.stack(
        [
            np.bincount(flat_regions, weights=flat_pixels[:, band], minlength=num_regions)
            for band in range(flat_pixels.shape[1])
        ],
        axis=1,
    )
    return sums / counts[:, None]


def filter_regions_by_nearest_class(
    region_features: np.ndarray, region_classes: np.ndarray, ignore_index: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep a region iff its closest other labeled region has the same class.

    Similarity is the negative squared Euclidean distance between mean spectral
    vectors, so maximizing similarity is equivalent to selecting the minimum
    distance. Self-comparisons and regions without a coarse class are excluded.
    """

    features = np.asarray(region_features, dtype=np.float64)
    classes = np.asarray(region_classes, dtype=np.int64)
    if features.ndim != 2 or classes.shape != (features.shape[0],):
        raise ValueError("region feature/class shapes are inconsistent")
    squared_norm = np.einsum("ij,ij->i", features, features)
    distances = squared_norm[:, None] + squared_norm[None, :] - 2.0 * features @ features.T
    np.maximum(distances, 0.0, out=distances)
    np.fill_diagonal(distances, np.inf)
    valid = classes != ignore_index
    distances[:, ~valid] = np.inf
    nearest = distances.argmin(axis=1)
    nearest_distance = distances[np.arange(len(classes)), nearest]
    has_neighbor = np.isfinite(nearest_distance)
    accepted = valid & has_neighbor & (classes[nearest] == classes)
    nearest = np.where(has_neighbor, nearest, -1)
    return accepted, nearest, nearest_distance


def erode_regions(
    region_map: np.ndarray, accepted_regions: np.ndarray, radius: int
) -> np.ndarray:
    """Erode each accepted region independently with a square kernel."""

    if radius < 0:
        raise ValueError("erosion radius must be non-negative")
    class_consistent = accepted_regions[region_map]
    if radius == 0:
        return class_consistent
    size = 2 * radius + 1
    local_min = minimum_filter(region_map, size=size, mode="constant", cval=-1)
    local_max = maximum_filter(
        region_map, size=size, mode="constant", cval=int(region_map.max()) + 1
    )
    return class_consistent & (local_min == region_map) & (local_max == region_map)


class RegionSeedGenerator:
    """Generate seeds from any dense region partition using common filtering."""

    def __init__(
        self,
        *,
        num_classes: int,
        ignore_index: int,
        data_config: DataConfig,
        region_config: RegionSegmentationConfig,
        segmenter: RegionSegmenter | None = None,
    ) -> None:
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.mean = np.asarray(data_config.image_mean, dtype=np.float32)[None, None, :]
        self.std = np.asarray(data_config.image_std, dtype=np.float32)[None, None, :]
        self.rgb_channel_indices = tuple(int(index) for index in data_config.rgb_channel_indices)
        self.segmenter = segmenter or build_region_segmenter(region_config)
        self.erosion_radius = int(region_config.erosion_radius)

    def _generate(
        self,
        normalized_images: torch.Tensor,
        coarse_labels: torch.Tensor,
        *,
        collect_details: bool,
    ) -> RegionSeedOutput | torch.Tensor:
        if normalized_images.device.type != "cpu" or coarse_labels.device.type != "cpu":
            raise ValueError("region seed generation expects CPU input tensors")
        if normalized_images.ndim != 4 or coarse_labels.ndim != 3:
            raise ValueError("expected images [B,C,H,W] and labels [B,H,W]")
        if normalized_images.shape[0] != coarse_labels.shape[0] or (
            normalized_images.shape[-2:] != coarse_labels.shape[-2:]
        ):
            raise ValueError("image and coarse-label shapes do not align")

        batch_images = normalized_images.detach().float().numpy()
        batch_labels = coarse_labels.detach().long().numpy()
        spectral_batch = [
            np.moveaxis(normalized, 0, -1) * self.std + self.mean
            for normalized in batch_images
        ]
        # Proposal backends receive true RGB even when the network input keeps
        # the sensor's native multispectral band order. Spectral consistency
        # below still uses every selected input channel.
        region_stage_batch = self.segmenter.segment_stages_batch(
            [spectral[..., self.rgb_channel_indices] for spectral in spectral_batch]
        )

        seed_batch: list[np.ndarray] = []
        original_segment_batch: list[np.ndarray] = []
        segment_batch: list[np.ndarray] = []
        initial_batch: list[np.ndarray] = []
        consistent_batch: list[np.ndarray] = []
        accepted_batch: list[np.ndarray] = []
        for spectral, coarse, region_stages in zip(
            spectral_batch, batch_labels, region_stage_batch, strict=True
        ):
            segments = canonicalize_region_map(region_stages["processed"], spectral.shape[:2])
            num_regions = int(segments.max()) + 1
            region_classes = _region_modes(
                segments,
                coarse,
                num_regions=num_regions,
                num_classes=self.num_classes,
                ignore_index=self.ignore_index,
            )
            region_features = _region_mean_spectra(segments, spectral, num_regions)
            accepted_regions, _, _ = filter_regions_by_nearest_class(
                region_features, region_classes, self.ignore_index
            )
            accepted = erode_regions(segments, accepted_regions, self.erosion_radius)
            seeds = np.full(coarse.shape, self.ignore_index, dtype=np.int64)
            seeds[accepted] = region_classes[segments[accepted]]
            seed_batch.append(seeds)
            if collect_details:
                original_segments = canonicalize_region_map(
                    region_stages["original"], spectral.shape[:2]
                )
                original_segment_batch.append(original_segments)
                segment_batch.append(segments)
                initial_batch.append(region_classes[segments])
                consistent_batch.append(accepted_regions[segments])
                accepted_batch.append(accepted)

        seeds_tensor = torch.from_numpy(np.stack(seed_batch))
        if not collect_details:
            return seeds_tensor

        return RegionSeedOutput(
            seeds=seeds_tensor,
            original_regions=torch.from_numpy(np.stack(original_segment_batch)),
            regions=torch.from_numpy(np.stack(segment_batch)),
            initial_labels=torch.from_numpy(np.stack(initial_batch)),
            class_consistent_mask=torch.from_numpy(np.stack(consistent_batch)),
            accepted_mask=torch.from_numpy(np.stack(accepted_batch)),
        )

    def generate_seeds(
        self, normalized_images: torch.Tensor, coarse_labels: torch.Tensor
    ) -> torch.Tensor:
        """Training fast path that avoids materializing unused visualization arrays."""

        result = self._generate(
            normalized_images, coarse_labels, collect_details=False
        )
        if not isinstance(result, torch.Tensor):
            raise RuntimeError("seed-only generation returned an unexpected result")
        return result

    def __call__(
        self, normalized_images: torch.Tensor, coarse_labels: torch.Tensor
    ) -> RegionSeedOutput:
        """Detailed path retained for seed previews and paper visualizations."""

        result = self._generate(
            normalized_images, coarse_labels, collect_details=True
        )
        if not isinstance(result, RegionSeedOutput):
            raise RuntimeError("detailed seed generation returned an unexpected result")
        return result
