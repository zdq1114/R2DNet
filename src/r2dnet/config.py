"""Independent configuration for the RP-block + SRD model family."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    dataset_name: str = "chesapeake"
    label_source: str = "nlcd"
    train_csv: str | None = None
    val_csv: str | None = None
    chip_size: int = 224
    chips_per_tile: int = 50
    num_workers: int = 4
    # Number of bands physically present in every source image.  This is kept
    # separate from input_bands so a dataset can document all source bands
    # while selecting a subset for the network in a future configuration.
    source_band_count: int = 4
    input_bands: int = 4
    # One-based raster band numbers. Empty preserves the historical behavior
    # of reading bands 1..input_bands.
    input_band_indices: list[int] = field(default_factory=list)
    # Zero-based positions inside the selected network input used as R/G/B by
    # class-agnostic region backends and visualization code.
    rgb_channel_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    image_mean: list[float] = field(default_factory=lambda: [117.67, 130.39, 121.52, 162.92])
    image_std: list[float] = field(default_factory=lambda: [39.25, 37.82, 24.24, 60.03])
    image_clip_min: float | None = None
    image_clip_max: float | None = None
    raw_class_codes: list[int] = field(
        default_factory=lambda: [11, 12, 21, 22, 23, 24, 31, 41, 42, 43, 52, 71, 81, 82, 90, 95]
    )
    raw_ignore_codes: list[int] = field(default_factory=lambda: [0])
    # Optional many-to-one mapping from raw label codes to network class
    # indices.  An empty mapping preserves the original one-code-per-class
    # behavior defined by raw_class_codes.
    raw_to_class: dict[int, int] = field(default_factory=dict)
    class_names: list[str] = field(default_factory=list)
    # Optional native output palette keyed by raw_class_codes.
    class_colors: dict[int, list[int]] = field(default_factory=dict)
    # Evaluation-only mappings. prediction_code_to_target4 maps the values in
    # raw_class_codes; reference_to_target4 maps raw reference raster values.
    prediction_code_to_target4: dict[int, int] = field(default_factory=dict)
    reference_to_target4: dict[int, int] = field(default_factory=dict)
    reference_ignore_codes: list[int] = field(default_factory=lambda: [0, 255])
    ignore_index: int = -100
    random_flip: bool = True
    # Some externally produced references carry a malformed/missing CRS string
    # even though their pixel grid and affine transform match the image. Keep
    # strict CRS checking by default and opt out only in such dataset protocols.
    allow_reference_crs_mismatch: bool = False


@dataclass
class R2DNetModelConfig:
    num_classes: int = 16
    # The released R2DNet uses the full-resolution RP network.
    architecture_name: str = "r2dnet"
    backbone_name: str = "rp_blocks"
    backbone_width: int = 64
    backbone_depth: int = 5
    backbone_ratios: list[float] = field(default_factory=lambda: [1.0, 0.5, 0.25])
    backbone_bn_momentum: float = 0.1
    dense_dim: int = 128
    segmentation_head_kernel_size: int = 3


@dataclass
class RegionSegmentationConfig:
    """FastSLIC options used to construct reliable regions."""

    backend: str = "fastslic"
    erosion_radius: int = 2
    device: str = "cuda"
    rgb_value_min: float = 0.0
    rgb_value_max: float = 255.0
    fastslic_num_components: int = 256
    fastslic_compactness: float = 5.0
    fastslic_min_size_factor: float = 0.25
    fastslic_avx2: bool = False
    segment_batch_size: int = 4
    # CPU workers for independent FastSLIC images. A value of one preserves
    # the serial execution path.
    region_postprocess_workers: int = 1


@dataclass
class SemanticRegionDiffusionConfig:
    warmup_epochs: int = 10
    # Warm-up target: dense coarse-label CE or masked CE over reliable regions.
    warmup_supervision: str = "reliable_region_mce"
    diffusion_steps: int = 3
    base_radius: int = 4
    threshold_hidden_dim: int = 16
    threshold_max_scale: float = 2.0
    # Threshold ablations. ``dynamic`` preserves the historical learned
    # mean-plus-scaled-standard-deviation rule; ``fixed`` uses
    # fixed_threshold; ``class_mean`` uses the class-wise response mean.
    threshold_mode: str = "dynamic"
    fixed_threshold: float = 0.5
    # Candidate support for diffusion. ``neighborhood`` preserves the
    # historical morphological adjacency constraint. ``patch`` permits every
    # currently seeded class to compete over the complete image chip.
    diffusion_scope: str = "neighborhood"
    soft_binarization_slope: float = 20.0
    seed_method: str = "region_similarity"
    # Aligned offline seed cache used only by the global reliable-region
    # ablation. Existing seed methods ignore this value.
    rrg_cache_dir: str | None = None
    # Kept for reproducibility of the earlier grid-interior seed method.
    seed_stride: int = 8
    seed_boundary_radius: int = 2
    smoothness_weight: float = 0.1
    # Optional dense coarse-label term in the segmentation objective.  A zero
    # value preserves the original supervision schedule.  When positive, the
    # model is trained jointly with dense coarse-label CE and masked CE over
    # the current reliable labels (initial seeds during warm-up, diffused
    # labels afterwards).
    coarse_ce_weight: float = 0.0
    reliable_mce_weight: float = 1.0
    # Preserve the historical reliable-region warm-up by default. Supervision
    # ablations can enable this to optimize MCE + probability smoothness even
    # when semantic diffusion is disabled.
    reliable_mce_include_smoothness: bool = False
    strategy_seed_weight: float = 1.0
    strategy_consistency_weight: float = 1.0
    class_balance_power: float = 0.5


@dataclass
class R2DNetTrainConfig:
    output_dir: str = "outputs/chesapeake_nlcd16_srd"
    epochs: int = 100
    batch_size: int = 8
    learning_rate: float = 1e-3
    strategy_learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    momentum: float = 0.9
    poly_power: float = 0.9
    amp: bool = True
    grad_clip_norm: float = 1.0
    log_interval: int = 20
    save_interval: int = 20


@dataclass
class R2DNetExperimentConfig:
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    model: R2DNetModelConfig = field(default_factory=R2DNetModelConfig)
    regions: RegionSegmentationConfig = field(default_factory=RegionSegmentationConfig)
    srd: SemanticRegionDiffusionConfig = field(default_factory=SemanticRegionDiffusionConfig)
    train: R2DNetTrainConfig = field(default_factory=R2DNetTrainConfig)

    def validate(self) -> None:
        if self.model.num_classes != len(self.data.raw_class_codes):
            raise ValueError("model.num_classes must equal len(data.raw_class_codes)")
        if len(self.data.image_mean) != self.data.input_bands:
            raise ValueError("data.image_mean length must equal input_bands")
        if len(self.data.image_std) != self.data.input_bands:
            raise ValueError("data.image_std length must equal input_bands")
        if (self.data.image_clip_min is None) != (self.data.image_clip_max is None):
            raise ValueError("data.image_clip_min and image_clip_max must be set together")
        if (
            self.data.image_clip_min is not None
            and self.data.image_clip_max <= self.data.image_clip_min
        ):
            raise ValueError("data.image_clip_max must exceed image_clip_min")
        if self.data.source_band_count < 1 or self.data.input_bands < 1:
            raise ValueError("data source_band_count/input_bands must be positive")
        if self.data.input_bands > self.data.source_band_count:
            raise ValueError("data.input_bands cannot exceed source_band_count")
        if self.data.input_band_indices:
            if len(self.data.input_band_indices) != self.data.input_bands:
                raise ValueError("data.input_band_indices length must equal input_bands")
            if len(set(self.data.input_band_indices)) != len(self.data.input_band_indices):
                raise ValueError("data.input_band_indices must be unique")
            if min(self.data.input_band_indices) < 1 or max(
                self.data.input_band_indices
            ) > self.data.source_band_count:
                raise ValueError("data.input_band_indices contains an invalid source band")
        if len(self.data.rgb_channel_indices) != 3 or len(
            set(self.data.rgb_channel_indices)
        ) != 3:
            raise ValueError("data.rgb_channel_indices must contain three unique positions")
        if min(self.data.rgb_channel_indices) < 0 or max(
            self.data.rgb_channel_indices
        ) >= self.data.input_bands:
            raise ValueError("data.rgb_channel_indices contains an invalid input channel")
        if self.data.class_names and len(self.data.class_names) != self.model.num_classes:
            raise ValueError("data.class_names length must equal model.num_classes")
        if self.data.class_colors:
            unknown_colors = set(self.data.class_colors) - set(self.data.raw_class_codes)
            if unknown_colors:
                raise ValueError(
                    f"data.class_colors contains unknown class codes: {sorted(unknown_colors)}"
                )
            if any(
                len(color) != 3 or any(channel < 0 or channel > 255 for channel in color)
                for color in self.data.class_colors.values()
            ):
                raise ValueError("data.class_colors values must be RGB triplets in [0, 255]")
        if self.data.raw_to_class:
            destinations = set(self.data.raw_to_class.values())
            if min(destinations) < 0 or max(destinations) >= self.model.num_classes:
                raise ValueError("data.raw_to_class values must be valid model class indices")
            overlap = set(self.data.raw_to_class) & set(self.data.raw_ignore_codes)
            if overlap:
                raise ValueError(f"raw_to_class and raw_ignore_codes overlap: {sorted(overlap)}")
        for mapping_name, mapping in (
            ("prediction_code_to_target4", self.data.prediction_code_to_target4),
            ("reference_to_target4", self.data.reference_to_target4),
        ):
            if any(value not in {0, 1, 2, 3} for value in mapping.values()):
                raise ValueError(f"data.{mapping_name} values must be in [0, 3]")
        supported_architectures = {"r2dnet"}
        if self.model.architecture_name.strip().lower() not in supported_architectures:
            raise ValueError(
                f"unsupported model.architecture_name: {self.model.architecture_name}; "
                f"choose one of {sorted(supported_architectures)}"
            )
        supported_model_backbones = {"rp_blocks"}
        if self.model.backbone_name.strip().lower() not in supported_model_backbones:
            raise ValueError(
                f"unsupported model.backbone_name: {self.model.backbone_name}; "
                f"choose one of {sorted(supported_model_backbones)}"
            )
        if self.model.backbone_width < 1 or self.model.backbone_depth < 1:
            raise ValueError("backbone width/depth must be positive")
        if not self.model.backbone_ratios or any(x <= 0 for x in self.model.backbone_ratios):
            raise ValueError("backbone_ratios must contain positive values")
        if not 0 < self.model.backbone_bn_momentum <= 1:
            raise ValueError("backbone_bn_momentum must be in (0, 1]")
        if not 0 <= self.srd.warmup_epochs < self.train.epochs:
            raise ValueError("srd.warmup_epochs must be in [0, train.epochs)")
        if self.srd.diffusion_steps < 0 or self.srd.base_radius < 1:
            raise ValueError(
                "SRD diffusion_steps must be non-negative and base_radius must be positive"
            )
        if self.srd.seed_stride < 1 or self.srd.seed_boundary_radius < 0:
            raise ValueError("SRD seed settings are invalid")
        if min(
            self.srd.smoothness_weight,
            self.srd.coarse_ce_weight,
            self.srd.reliable_mce_weight,
        ) < 0:
            raise ValueError("SRD segmentation loss weights must be non-negative")
        supported_seed_methods = {"region_similarity", "grid_interior", "rrg_cache"}
        if self.srd.seed_method not in supported_seed_methods:
            raise ValueError(
                f"srd.seed_method must be one of {sorted(supported_seed_methods)}"
            )
        if self.srd.seed_method == "rrg_cache" and not self.srd.rrg_cache_dir:
            raise ValueError("srd.rrg_cache_dir is required when seed_method=rrg_cache")
        supported_warmup_supervision = {"coarse_ce", "reliable_region_mce"}
        if self.srd.warmup_supervision not in supported_warmup_supervision:
            raise ValueError(
                "srd.warmup_supervision must be one of "
                f"{sorted(supported_warmup_supervision)}"
            )
        if not self.regions.backend.strip():
            raise ValueError("regions.backend cannot be empty")
        supported_backends = {"fastslic"}
        if self.regions.backend.strip().lower() not in supported_backends:
            raise ValueError(
                f"unsupported regions.backend: {self.regions.backend}; "
                f"choose one of {sorted(supported_backends)}"
            )
        if self.regions.backend == "fastslic":
            if self.regions.fastslic_num_components < 2:
                raise ValueError("regions.fastslic_num_components must be at least 2")
            if self.regions.fastslic_compactness <= 0 or self.regions.fastslic_min_size_factor <= 0:
                raise ValueError("FastSLIC compactness/min_size_factor must be positive")
        if self.regions.erosion_radius < 0:
            raise ValueError("regions.erosion_radius must be non-negative")
        if self.regions.segment_batch_size < 1:
            raise ValueError("regions.segment_batch_size must be positive")
        if self.regions.region_postprocess_workers < 1:
            raise ValueError("regions.region_postprocess_workers must be positive")
        if self.regions.rgb_value_max <= self.regions.rgb_value_min:
            raise ValueError("regions.rgb_value_max must exceed rgb_value_min")
        if self.srd.threshold_hidden_dim < 1 or self.srd.threshold_max_scale <= 0:
            raise ValueError("SRD threshold network settings are invalid")
        supported_threshold_modes = {"dynamic", "fixed", "class_mean"}
        if self.srd.threshold_mode not in supported_threshold_modes:
            raise ValueError(
                "srd.threshold_mode must be one of "
                f"{sorted(supported_threshold_modes)}"
            )
        if not 0 <= self.srd.fixed_threshold <= 1:
            raise ValueError("srd.fixed_threshold must be in [0, 1]")
        supported_diffusion_scopes = {"neighborhood", "patch"}
        if self.srd.diffusion_scope not in supported_diffusion_scopes:
            raise ValueError(
                "srd.diffusion_scope must be one of "
                f"{sorted(supported_diffusion_scopes)}"
            )
        if self.srd.soft_binarization_slope <= 0:
            raise ValueError("SRD soft_binarization_slope must be positive")
        if not 0 <= self.srd.class_balance_power <= 1:
            raise ValueError("class_balance_power must be in [0, 1]")
        if self.train.epochs < 1 or self.train.batch_size < 1:
            raise ValueError("train epochs/batch_size must be positive")
        if self.train.learning_rate <= 0 or self.train.strategy_learning_rate <= 0:
            raise ValueError("learning rates must be positive")
        if not 0 <= self.train.momentum < 1 or self.train.weight_decay < 0:
            raise ValueError("optimizer settings are invalid")
        if self.train.poly_power <= 0 or self.train.grad_clip_norm < 0:
            raise ValueError("poly_power/grad_clip_norm are invalid")
        if self.train.save_interval < 1:
            raise ValueError("save_interval must be positive")


def _construct(cls: type, values: dict[str, Any] | None):
    return cls(**(values or {}))


def _merge_dicts(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_with_base(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"cyclic base_config reference at {path}")
    seen.add(path)
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    base_name = raw.pop("base_config", None)
    if base_name is None:
        return raw
    base_path = Path(base_name).expanduser()
    if not base_path.is_absolute():
        base_path = (path.parent / base_path).resolve()
    return _merge_dicts(_load_yaml_with_base(base_path, seen), raw)


def load_r2dnet_config(path: str | Path) -> R2DNetExperimentConfig:
    path = Path(path).expanduser().resolve()
    raw = _load_yaml_with_base(path)
    srd_values = dict(raw.get("srd") or {})
    region_values = dict(raw.get("regions") or {})
    # Read older FastSLIC-in-SRD configurations without changing their result.
    legacy_region_keys = {
        "fastslic_num_components": "fastslic_num_components",
        "fastslic_compactness": "fastslic_compactness",
        "fastslic_min_size_factor": "fastslic_min_size_factor",
        "fastslic_avx2": "fastslic_avx2",
        "superpixel_erosion_radius": "erosion_radius",
    }
    for old_name, new_name in legacy_region_keys.items():
        if old_name in srd_values and new_name not in region_values:
            region_values[new_name] = srd_values.pop(old_name)
    if srd_values.get("seed_method") == "fastslic_similarity":
        srd_values["seed_method"] = "region_similarity"
        region_values.setdefault("backend", "fastslic")
    config = R2DNetExperimentConfig(
        seed=int(raw.get("seed", 0)),
        data=_construct(DataConfig, raw.get("data")),
        model=_construct(R2DNetModelConfig, raw.get("model")),
        regions=_construct(RegionSegmentationConfig, region_values),
        srd=_construct(SemanticRegionDiffusionConfig, srd_values),
        train=_construct(R2DNetTrainConfig, raw.get("train")),
    )
    config.validate()
    return config
