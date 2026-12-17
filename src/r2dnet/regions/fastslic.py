"""FastSLIC implementation of the region-segmentation interface."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..config import RegionSegmentationConfig
from .base import RegionSegmenter


class FastSLICRegionSegmenter(RegionSegmenter):
    def __init__(self, config: RegionSegmentationConfig) -> None:
        try:
            if config.fastslic_avx2:
                from fast_slic.avx2 import SlicAvx2 as Slic
            else:
                from fast_slic import Slic
        except ImportError as exc:
            raise ImportError(
                "The fastslic region backend requires fast-slic; install it with "
                "`pip install --no-deps fast-slic`."
            ) from exc
        self.slic_class = Slic
        self.rgb_value_min = float(config.rgb_value_min)
        self.rgb_value_max = float(config.rgb_value_max)
        self.slic_kwargs = {
            "num_components": int(config.fastslic_num_components),
            "compactness": float(config.fastslic_compactness),
            "min_size_factor": float(config.fastslic_min_size_factor),
        }
        self.batch_workers = int(config.region_postprocess_workers)

    def segment(self, spectral_image: np.ndarray) -> np.ndarray:
        if spectral_image.ndim != 3 or spectral_image.shape[-1] < 3:
            raise ValueError("FastSLIC requires an [H,W,C] image with at least three bands")
        scaled = (spectral_image[..., :3].astype(np.float32) - self.rgb_value_min) * (
            255.0 / (self.rgb_value_max - self.rgb_value_min)
        )
        rgb = np.ascontiguousarray(np.rint(scaled).clip(0, 255).astype(np.uint8))
        return np.asarray(self.slic_class(**self.slic_kwargs).iterate(rgb), dtype=np.int64)

    def segment_batch(self, spectral_images: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Segment independent images concurrently without changing their order.

        ``fast-slic`` executes its C++ kernel outside Python's GIL. Each worker
        owns a separate ``Slic`` instance through :meth:`segment`, so no model
        state is shared and the resulting region maps are identical to the
        serial path.
        """

        if self.batch_workers == 1 or len(spectral_images) <= 1:
            return super().segment_batch(spectral_images)
        with ThreadPoolExecutor(
            max_workers=min(self.batch_workers, len(spectral_images))
        ) as executor:
            return list(executor.map(self.segment, spectral_images))

    def segment_stages_batch(
        self, spectral_images: Sequence[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        regions = self.segment_batch(spectral_images)
        return [{"original": region, "processed": region} for region in regions]
