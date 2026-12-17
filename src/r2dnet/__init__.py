"""RP-block segmentation with progressive semantic region diffusion."""

from .config import RegionSegmentationConfig, R2DNetExperimentConfig, load_r2dnet_config
from .modeling import (
    R2DNetSegmenter,
    SemanticRegionDiffusion,
    build_r2dnet,
)
from .regions import (
    RegionSegmenter,
    available_region_segmenters,
    build_region_segmenter,
    register_region_segmenter,
)
from .seed_generation import RegionSeedGenerator, RegionSeedOutput
from .rrg import RRGSeedCache, global_single_nearest_class
from .target4 import (
    CCLC_CODE_TO_TARGET4,
    NLCD_CODE_TO_TARGET4,
    POLAND_REFERENCE_TO_TARGET4,
    TARGET4_COLORS_RGB,
    TARGET4_IGNORE,
    TARGET4_NAMES,
    metrics_from_confusion,
    prediction_indices_to_target4,
    reclassify_codes,
    target4_confusion,
)

__all__ = [
    "CCLC_CODE_TO_TARGET4",
    "NLCD_CODE_TO_TARGET4",
    "POLAND_REFERENCE_TO_TARGET4",
    "TARGET4_COLORS_RGB",
    "TARGET4_IGNORE",
    "TARGET4_NAMES",
    "R2DNetSegmenter",
    "RegionSeedGenerator",
    "RegionSeedOutput",
    "RRGSeedCache",
    "RegionSegmentationConfig",
    "RegionSegmenter",
    "R2DNetExperimentConfig",
    "SemanticRegionDiffusion",
    "build_r2dnet",
    "available_region_segmenters",
    "build_region_segmenter",
    "load_r2dnet_config",
    "global_single_nearest_class",
    "metrics_from_confusion",
    "prediction_indices_to_target4",
    "reclassify_codes",
    "register_region_segmenter",
    "target4_confusion",
]
