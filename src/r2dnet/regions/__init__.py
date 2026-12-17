"""FastSLIC region partitioning used by R2DNet."""

from .base import RegionSegmenter, canonicalize_region_map, masks_to_region_map
from .fastslic import FastSLICRegionSegmenter
from .registry import (
    available_region_segmenters,
    build_region_segmenter,
    register_region_segmenter,
)

register_region_segmenter("fastslic", FastSLICRegionSegmenter)

__all__ = [
    "FastSLICRegionSegmenter",
    "RegionSegmenter",
    "available_region_segmenters",
    "build_region_segmenter",
    "canonicalize_region_map",
    "masks_to_region_map",
    "register_region_segmenter",
]
