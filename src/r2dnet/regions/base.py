"""Backend-neutral interface for image-region segmentation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def project_root() -> Path:
    """Return the repository root without depending on the process cwd."""

    return Path(__file__).resolve().parents[3]


def resolve_project_path(path: str) -> Path:
    candidate = project_root() / path
    return candidate.resolve() if not Path(path).expanduser().is_absolute() else Path(path).expanduser().resolve()


def image_to_rgb_uint8(
    spectral_image: np.ndarray,
    value_min: float = 0.0,
    value_max: float = 255.0,
) -> np.ndarray:
    """Convert raw RGB/RGB-NIR pixels to the uint8 RGB expected by proposal models."""

    image = np.asarray(spectral_image)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("proposal backends require an [H,W,C] image with at least three bands")
    if value_max <= value_min:
        raise ValueError("RGB value_max must exceed value_min")
    scaled = (image[..., :3].astype(np.float32) - value_min) * (
        255.0 / (value_max - value_min)
    )
    # astype deliberately preserves the historical truncation behavior when
    # value_min/value_max are the default 0/255.
    return np.clip(scaled, 0, 255).astype(np.uint8)


def masks_to_region_map(
    masks: np.ndarray,
    image_shape: tuple[int, int],
    *,
    scores: np.ndarray | None = None,
    min_area: int = 1,
    max_regions: int | None = None,
) -> np.ndarray:
    """Resolve overlapping masks to a dense partition and split disconnected parts.

    High-scoring masks are selected first. During rasterization, larger masks are
    written first so that spatially specific (smaller) proposals remain visible.
    Pixels outside every proposal form one or more background regions.
    """

    height, width = image_shape
    array = np.asarray(masks, dtype=bool)
    if array.size == 0:
        array = np.empty((0, height, width), dtype=bool)
    if array.ndim != 3 or array.shape[1:] != image_shape:
        raise ValueError(f"mask array must have shape [N,{height},{width}], got {array.shape}")
    areas = array.reshape(array.shape[0], height * width).sum(axis=1)
    keep = np.flatnonzero(areas >= min_area)
    if scores is None:
        quality = np.ones(array.shape[0], dtype=np.float64)
    else:
        quality = np.asarray(scores, dtype=np.float64).reshape(-1)
        if quality.shape[0] != array.shape[0]:
            raise ValueError("one quality score is required per mask")
    keep = keep[np.argsort(-quality[keep], kind="stable")]
    if max_regions is not None:
        keep = keep[:max_regions]
    # Large proposals first, small proposals last: the latter preserve fine detail.
    keep = keep[np.argsort(-areas[keep], kind="stable")]
    provisional = np.zeros(image_shape, dtype=np.int64)
    for region_id, mask_index in enumerate(keep, start=1):
        provisional[array[mask_index]] = region_id

    connected = np.empty(image_shape, dtype=np.int64)
    next_id = 0
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    for provisional_id in np.unique(provisional):
        components, count = label(provisional == provisional_id, structure=structure)
        for component_id in range(1, count + 1):
            connected[components == component_id] = next_id
            next_id += 1
    return connected


class RegionSegmenter(ABC):
    """Convert one raw spectral image into a dense, mutually exclusive partition.

    A backend receives an ``[H, W, C]`` image in the original pixel-value
    space and returns one integer region ID per pixel. Proposal models that
    produce overlapping masks (for example SAM variants) must resolve those
    masks into a dense partition inside their adapter.
    """

    @abstractmethod
    def segment(self, spectral_image: np.ndarray) -> np.ndarray:
        """Return an integer ``[H, W]`` region-ID map."""

    def segment_stages(self, spectral_image: np.ndarray) -> dict[str, np.ndarray]:
        """Return raw/final maps; postprocessors override this to expose both."""

        regions = self.segment(spectral_image)
        return {"original": regions, "processed": regions}

    def segment_batch(self, spectral_images: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Segment several images, falling back to the exact single-image path.

        GPU backends can override this method to amortize model-launch overhead.
        The default deliberately preserves the behavior of existing backends.
        """

        return [self.segment(image) for image in spectral_images]

    def segment_stages_batch(
        self, spectral_images: Sequence[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """Batch counterpart of :meth:`segment_stages`."""

        return [self.segment_stages(image) for image in spectral_images]


def canonicalize_region_map(region_map: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Validate a backend result and remap arbitrary IDs to contiguous IDs."""

    regions = np.asarray(region_map)
    if regions.shape != image_shape:
        raise ValueError(f"region map shape {regions.shape} does not match image {image_shape}")
    if not np.issubdtype(regions.dtype, np.integer):
        raise TypeError("region segmenter must return an integer region map")
    if np.any(regions < 0):
        raise ValueError("region IDs must be non-negative")
    _, inverse = np.unique(regions, return_inverse=True)
    return inverse.reshape(image_shape).astype(np.int64, copy=False)
