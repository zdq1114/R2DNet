"""Registry and factory for replaceable region-segmentation backends."""

from __future__ import annotations

from collections.abc import Callable

from ..config import RegionSegmentationConfig
from .base import RegionSegmenter

RegionSegmenterFactory = Callable[[RegionSegmentationConfig], RegionSegmenter]
_REGION_SEGMENTERS: dict[str, RegionSegmenterFactory] = {}


def register_region_segmenter(name: str, factory: RegionSegmenterFactory) -> None:
    """Register a backend factory; intended for built-in and future adapters."""

    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("region backend name cannot be empty")
    if normalized in _REGION_SEGMENTERS:
        raise ValueError(f"region backend is already registered: {normalized}")
    _REGION_SEGMENTERS[normalized] = factory


def available_region_segmenters() -> tuple[str, ...]:
    return tuple(sorted(_REGION_SEGMENTERS))


def build_region_segmenter(config: RegionSegmentationConfig) -> RegionSegmenter:
    name = config.backend.strip().lower()
    try:
        factory = _REGION_SEGMENTERS[name]
    except KeyError as exc:
        available = ", ".join(available_region_segmenters()) or "none"
        raise ValueError(f"unknown region backend '{name}'; available: {available}") from exc
    return factory(config)
