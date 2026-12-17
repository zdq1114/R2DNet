#!/usr/bin/env python3
"""Print per-scene and pooled-pixel metrics for inference experiments."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from r2dnet.config import load_r2dnet_config
from r2dnet.data import read_scene_csv
from r2dnet.target4 import (
    TARGET4_NAMES,
    reclassify_codes,
    target4_confusion,
)


@dataclass(frozen=True)
class SceneMetrics:
    scene: str
    oa: float
    miou: float
    mf1: float
    kappa: float
    confusion: tuple[tuple[int, ...], ...]
    row_names: tuple[str, ...]
    column_names: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize target4 per-scene OA, mIoU, mF1, and Cohen's Kappa. "
            "Experiment summaries are computed after pooling all scene confusion "
            "matrices, so every evaluated pixel contributes to the result."
        )
    )
    parser.add_argument(
        "experiment_dirs",
        type=Path,
        nargs="+",
        help=(
            "Inference directories containing per-scene *_target4_metrics.json files, "
            "a main-experiment target4_metrics.json, or a baseline metrics.json."
        ),
    )
    parser.add_argument(
        "--names",
        nargs="+",
        default=None,
        help="Optional display names in the same order as experiment_dirs.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=4,
        help="Number of decimal places for Kappa (default: 4).",
    )
    parser.add_argument(
        "--percent-decimals",
        type=int,
        default=2,
        help="Number of decimal places for percentage metrics (default: 2).",
    )
    parser.add_argument(
        "--difference-baseline",
        default=None,
        help=(
            "Experiment display name used as the difference baseline. If omitted, "
            "a name equivalent to 'LR_baseline' is detected automatically."
        ),
    )
    parser.add_argument(
        "--show-scenes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show per-scene tables (default: true; use --no-show-scenes to hide).",
    )
    parser.add_argument(
        "--lr-baseline-config",
        type=Path,
        default=None,
        help=(
            "Optional experiment config used to evaluate the raw LR labels "
            "directly against HR references with the configured target4 mappings."
        ),
    )
    parser.add_argument(
        "--lr-baseline-name",
        default="lr_baseline",
        help="Display name for --lr-baseline-config (default: lr_baseline).",
    )
    parser.add_argument(
        "--lr-baseline-input",
        type=Path,
        default=None,
        help="Optional scene CSV override; defaults to data.val_csv from the config.",
    )
    parser.add_argument(
        "--lr-reference-dir",
        type=Path,
        default=None,
        help=(
            "Optional Chesapeake HR-reference directory. CSV reference paths take "
            "precedence; otherwise *_lc.tif is resolved beside each image."
        ),
    )
    return parser.parse_args()


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _validate_confusion(metrics: dict[str, Any], source: Path) -> tuple[list[list[int]], list[str], list[str]]:
    try:
        matrix = metrics["confusion_matrix"]
        row_names = metrics["confusion_matrix_rows"]
        column_names = metrics["confusion_matrix_columns"]
    except KeyError as exc:
        raise ValueError(f"missing {exc.args[0]!r} in {source}") from exc
    if not isinstance(matrix, list) or not matrix or len(matrix) != len(row_names):
        raise ValueError(f"invalid confusion-matrix rows in {source}")
    if len(set(row_names)) != len(row_names) or len(set(column_names)) != len(column_names):
        raise ValueError(f"duplicate confusion-matrix class names in {source}")
    width = len(column_names)
    if width == 0 or any(not isinstance(row, list) or len(row) != width for row in matrix):
        raise ValueError(f"invalid confusion-matrix columns in {source}")
    integer_matrix: list[list[int]] = []
    for row in matrix:
        integer_row = []
        for value in row:
            if not isinstance(value, int) or value < 0:
                raise ValueError(f"confusion matrix must contain non-negative integers: {source}")
            integer_row.append(value)
        integer_matrix.append(integer_row)
    return integer_matrix, list(row_names), list(column_names)


def _metrics_from_validated_confusion(
    matrix: list[list[int]],
    row_names: list[str],
    column_names: list[str],
    scene: str,
) -> SceneMetrics:
    column_lookup = {name: index for index, name in enumerate(column_names)}
    missing = [name for name in row_names if name not in column_lookup]
    if missing:
        raise ValueError(f"prediction columns missing reference classes {missing}")

    row_totals = [sum(row) for row in matrix]
    column_totals = [sum(row[index] for row in matrix) for index in range(len(column_names))]
    total = sum(row_totals)
    if total <= 0:
        raise ValueError(f"empty confusion matrix for {scene}")

    true_positive: list[int] = []
    ious: list[float] = []
    f1_scores: list[float] = []
    for row_index, class_name in enumerate(row_names):
        column_index = column_lookup[class_name]
        tp = matrix[row_index][column_index]
        fp = column_totals[column_index] - tp
        fn = row_totals[row_index] - tp
        true_positive.append(tp)
        ious.append(_safe_divide(tp, tp + fp + fn))
        f1_scores.append(_safe_divide(2 * tp, 2 * tp + fp + fn))

    observed_agreement = sum(true_positive) / total
    expected_agreement = sum(
        row_totals[row_index] * column_totals[column_lookup[class_name]]
        for row_index, class_name in enumerate(row_names)
    ) / (total * total)
    kappa_denominator = 1.0 - expected_agreement
    kappa = (
        (observed_agreement - expected_agreement) / kappa_denominator
        if not math.isclose(kappa_denominator, 0.0, abs_tol=1e-15)
        else math.nan
    )
    return SceneMetrics(
        scene=scene,
        oa=observed_agreement,
        miou=fmean(ious),
        mf1=fmean(f1_scores),
        kappa=kappa,
        confusion=tuple(tuple(row) for row in matrix),
        row_names=tuple(row_names),
        column_names=tuple(column_names),
    )


def metrics_from_confusion(
    metrics: dict[str, Any], source: Path, scene: str
) -> SceneMetrics:
    matrix, row_names, column_names = _validate_confusion(metrics, source)
    try:
        return _metrics_from_validated_confusion(
            matrix, row_names, column_names, scene
        )
    except ValueError as exc:
        raise ValueError(f"{exc}: {source}") from exc


def _scene_name(report: dict[str, Any], report_path: Path) -> str:
    scene = report.get("scene")
    if isinstance(scene, str) and scene.strip():
        return scene.strip()
    image = report.get("image")
    if isinstance(image, str) and image.strip():
        return Path(image).stem
    suffix = "_target4_metrics"
    return report_path.stem.removesuffix(suffix)


def _append_scene(
    results: list[SceneMetrics],
    seen_scenes: set[str],
    report: dict[str, Any],
    report_path: Path,
    metrics_key: str,
) -> None:
    metrics = report.get(metrics_key)
    if metrics is None:
        print(f"WARNING: skipping report without {metrics_key}: {report_path}")
        return
    if not isinstance(metrics, dict):
        raise ValueError(f"{metrics_key} must be an object or null: {report_path}")
    scene = _scene_name(report, report_path)
    if scene in seen_scenes:
        raise ValueError(f"duplicate scene {scene!r} in {report_path.parent}")
    seen_scenes.add(scene)
    results.append(metrics_from_confusion(metrics, report_path, scene))


def _load_summary_reports(
    summary_path: Path,
    results: list[SceneMetrics],
    seen_scenes: set[str],
) -> bool:
    if not summary_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError(f"summary must be a JSON object: {summary_path}")

    # Baseline inference stores all per-scene reports in metrics.json/scenes
    # with the metric object under "metrics". Main RP-SRD inference stores the
    # equivalent data in target4_metrics.json/images under "target4_metrics".
    if "scenes" in summary:
        reports = summary["scenes"]
        metrics_key = "metrics"
    elif "images" in summary:
        reports = summary["images"]
        metrics_key = "target4_metrics"
    else:
        return False
    if not isinstance(reports, list):
        raise ValueError(f"summary scene collection must be a list: {summary_path}")
    for report in reports:
        if not isinstance(report, dict):
            raise ValueError(f"summary scene entries must be objects: {summary_path}")
        _append_scene(results, seen_scenes, report, summary_path, metrics_key)
    return True


def load_experiment(directory: Path) -> list[SceneMetrics]:
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"experiment directory not found: {directory}")
    report_paths = sorted(
        path
        for path in directory.glob("*_target4_metrics.json")
        if path.name != "target4_metrics.json"
    )
    results: list[SceneMetrics] = []
    seen_scenes: set[str] = set()
    if report_paths:
        for report_path in report_paths:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError(f"per-scene report must be a JSON object: {report_path}")
            _append_scene(
                results, seen_scenes, report, report_path, "target4_metrics"
            )
    else:
        loaded = _load_summary_reports(directory / "metrics.json", results, seen_scenes)
        if not loaded:
            loaded = _load_summary_reports(
                directory / "target4_metrics.json", results, seen_scenes
            )
        if not loaded:
            raise FileNotFoundError(
                "no supported per-scene metric reports in "
                f"{directory}; expected *_target4_metrics.json, metrics.json, "
                "or target4_metrics.json"
            )
    if not results:
        raise ValueError(f"no evaluated per-scene reports in {directory}")
    return sorted(results, key=lambda item: item.scene)


def _resolve_project_path(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def _reference_path_for_record(record, reference_dir: Path | None) -> Path:
    if record.reference is not None:
        return Path(record.reference).expanduser().resolve()
    stem = record.image.stem
    for suffix in ("_naip-new", "_naip-old"):
        if stem.endswith(suffix):
            stem = stem.removesuffix(suffix)
            break
    directory = reference_dir if reference_dir is not None else record.image.parent
    return directory / f"{stem}_lc.tif"


def load_lr_baseline(
    config_path: Path,
    input_path: Path | None,
    reference_dir: Path | None,
) -> list[SceneMetrics]:
    """Evaluate remapped raw LR labels directly against aligned HR references."""

    resolved_config = _resolve_project_path(config_path)
    config = load_r2dnet_config(resolved_config)
    if input_path is None:
        if config.data.val_csv is None:
            raise ValueError(
                f"data.val_csv is required for LR baseline evaluation: {resolved_config}"
            )
        resolved_input = _resolve_project_path(config.data.val_csv)
    else:
        resolved_input = _resolve_project_path(input_path)
    resolved_reference_dir = (
        _resolve_project_path(reference_dir) if reference_dir is not None else None
    )
    prediction_mapping = dict(config.data.prediction_code_to_target4)
    reference_mapping = dict(config.data.reference_to_target4)
    if not prediction_mapping or not reference_mapping:
        raise ValueError(
            "LR baseline config must define both prediction_code_to_target4 "
            f"and reference_to_target4: {resolved_config}"
        )

    row_names = list(TARGET4_NAMES)
    column_names = [*TARGET4_NAMES, "invalid_or_unmapped"]
    results: list[SceneMetrics] = []
    seen_scenes: set[str] = set()
    for record in read_scene_csv(resolved_input):
        scene = record.image.stem
        if scene in seen_scenes:
            raise ValueError(f"duplicate scene {scene!r} in {resolved_input}")
        reference_path = _reference_path_for_record(record, resolved_reference_dir)
        if not reference_path.is_file():
            raise FileNotFoundError(
                f"HR reference is unavailable for LR baseline scene {scene}: "
                f"{reference_path}"
            )
        with rasterio.open(record.label) as label_source, rasterio.open(
            reference_path
        ) as reference_source:
            if label_source.shape != reference_source.shape:
                raise ValueError(
                    f"LR/HR shape mismatch for {scene}: "
                    f"{label_source.shape} != {reference_source.shape}"
                )
            if not label_source.transform.almost_equals(reference_source.transform):
                raise ValueError(f"LR/HR grids are not aligned for {scene}")
            if (
                label_source.crs != reference_source.crs
                and not config.data.allow_reference_crs_mismatch
            ):
                raise ValueError(f"LR/HR CRS mismatch for {scene}")
            lr_codes = label_source.read(1)
            reference_codes = reference_source.read(1)

        lr_target4 = reclassify_codes(lr_codes, prediction_mapping)
        reference_target4 = reclassify_codes(reference_codes, reference_mapping)
        confusion = target4_confusion(lr_target4, reference_target4)
        results.append(
            _metrics_from_validated_confusion(
                confusion.astype(np.int64).tolist(),
                row_names,
                column_names,
                scene,
            )
        )
        seen_scenes.add(scene)
    if not results:
        raise ValueError(f"no LR baseline scenes found in {resolved_input}")
    return sorted(results, key=lambda item: item.scene)


def pooled_metrics(results: list[SceneMetrics]) -> SceneMetrics:
    """Sum scene confusion matrices, then compute one set of global metrics."""

    if not results:
        raise ValueError("cannot pool an empty experiment")
    row_names = results[0].row_names
    column_names = results[0].column_names
    height = len(row_names)
    width = len(column_names)
    pooled = [[0 for _ in range(width)] for _ in range(height)]
    for result in results:
        if result.row_names != row_names or result.column_names != column_names:
            raise ValueError(
                f"confusion-matrix classes differ within experiment at {result.scene}"
            )
        for row_index, row in enumerate(result.confusion):
            for column_index, value in enumerate(row):
                pooled[row_index][column_index] += value
    return _metrics_from_validated_confusion(
        pooled,
        list(row_names),
        list(column_names),
        "POOLED PIXELS",
    )


def _format_value(value: float, decimals: int) -> str:
    return "nan" if math.isnan(value) else f"{value:.{decimals}f}"


def _rank_values(values: list[float], decimals: int) -> tuple[float, float]:
    ranked = sorted(
        {round(value, decimals) for value in values if not math.isnan(value)},
        reverse=True,
    )
    best = ranked[0] if ranked else math.nan
    second = ranked[1] if len(ranked) > 1 else math.nan
    return best, second


def _format_ranked(
    value: float, best: float, second: float, decimals: int, width: int
) -> str:
    formatted = f"{_format_value(value, decimals):>{width}}"
    if not math.isnan(value) and round(value, decimals) == round(best, decimals):
        return f"\033[1m{formatted}\033[0m"
    if not math.isnan(value) and round(value, decimals) == round(second, decimals):
        return f"\033[4m{formatted}\033[0m"
    return formatted


def _normalized_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", "_").split())


def _find_difference_baseline(
    experiments: list[tuple[str, Path, list[SceneMetrics]]], requested: str | None
) -> str | None:
    if requested is not None:
        matches = [name for name, _, _ in experiments if name == requested]
        if len(matches) != 1:
            available = ", ".join(name for name, _, _ in experiments)
            raise ValueError(
                f"--difference-baseline must match exactly one experiment name; "
                f"got {requested!r}. Available names: {available}"
            )
        return matches[0]
    matches = [
        name
        for name, _, _ in experiments
        if _normalized_name(name) == "lr_baseline"
    ]
    if len(matches) > 1:
        raise ValueError(
            "multiple experiments are named like LR_baseline; select one with "
            "--difference-baseline"
        )
    return matches[0] if matches else None


def _metric_cell(
    value: float,
    best: float,
    second: float,
    baseline_value: float | None,
    *,
    percentage: bool,
    decimals: int,
    width: int,
) -> str:
    scale = 100.0 if percentage else 1.0
    scaled_value = value * scale
    if math.isnan(scaled_value):
        content = "nan"
    else:
        content = f"{scaled_value:.{decimals}f}"
        if baseline_value is not None and not math.isnan(baseline_value):
            difference = (value - baseline_value) * scale
            content += f" ({difference:+.{decimals}f})"
    formatted = f"{content:>{width}}"
    if not math.isnan(value) and round(value, decimals + (2 if percentage else 0)) == round(
        best, decimals + (2 if percentage else 0)
    ):
        return f"\033[1m{formatted}\033[0m"
    if not math.isnan(value) and round(value, decimals + (2 if percentage else 0)) == round(
        second, decimals + (2 if percentage else 0)
    ):
        return f"\033[4m{formatted}\033[0m"
    return formatted


def print_per_scene_comparison(
    experiments: list[tuple[str, Path, list[SceneMetrics]]], decimals: int
) -> None:
    print("\n" + "=" * 26 + " PER-SCENE COMPARISON " + "=" * 26)
    indexed = [
        (name, {item.scene: item for item in results}) for name, _, results in experiments
    ]
    scenes = sorted({scene for _, items in indexed for scene in items})
    scene_width = max(20, *(len(scene) for scene in scenes))
    name_width = max(16, *(len(name) for name, _ in indexed))
    metric_width = max(8, decimals + 3)
    header = (
        f"{'Scene':<{scene_width}}  {'Experiment':<{name_width}}  "
        f"{'OA':>{metric_width}}  {'mIoU':>{metric_width}}  "
        f"{'mF1':>{metric_width}}  {'Kappa':>{metric_width}}"
    )
    print(header)
    print("-" * len(header))
    for scene_index, scene in enumerate(scenes):
        available = [items[scene] for _, items in indexed if scene in items]
        best_oa, second_oa = _rank_values([item.oa for item in available], decimals)
        best_miou, second_miou = _rank_values(
            [item.miou for item in available], decimals
        )
        best_mf1, second_mf1 = _rank_values(
            [item.mf1 for item in available], decimals
        )
        valid_kappas = [item.kappa for item in available if not math.isnan(item.kappa)]
        best_kappa, second_kappa = _rank_values(valid_kappas, decimals)
        for model_index, (name, items) in enumerate(indexed):
            scene_label = scene if model_index == 0 else ""
            item = items.get(scene)
            if item is None:
                missing = f"{'--':>{metric_width}}"
                print(
                    f"{scene_label:<{scene_width}}  {name:<{name_width}}  "
                    f"{missing}  {missing}  {missing}  {missing}"
                )
                continue
            print(
                f"{scene_label:<{scene_width}}  {name:<{name_width}}  "
                f"{_format_ranked(item.oa, best_oa, second_oa, decimals, metric_width)}  "
                f"{_format_ranked(item.miou, best_miou, second_miou, decimals, metric_width)}  "
                f"{_format_ranked(item.mf1, best_mf1, second_mf1, decimals, metric_width)}  "
                f"{_format_ranked(item.kappa, best_kappa, second_kappa, decimals, metric_width)}"
            )
        if scene_index + 1 < len(scenes):
            print()


def print_cross_experiment_summary(
    experiments: list[tuple[str, Path, list[SceneMetrics]]],
    kappa_decimals: int,
    percent_decimals: int,
    difference_baseline: str | None,
) -> None:
    print("\n" + "=" * 24 + " CROSS-EXPERIMENT SUMMARY " + "=" * 24)
    name_width = max(20, *(len(name) for name, _, _ in experiments))
    pooled_results = [
        (name, results, pooled_metrics(results)) for name, _, results in experiments
    ]
    baseline_metric = next(
        (
            metric
            for name, _, metric in pooled_results
            if name == difference_baseline
        ),
        None,
    )
    percent_width = max(8, 2 * percent_decimals + 11) if baseline_metric else max(
        8, percent_decimals + 4
    )
    kappa_width = max(8, 2 * kappa_decimals + 9) if baseline_metric else max(
        8, kappa_decimals + 3
    )
    best_oa, second_oa = _rank_values(
        [metric.oa for _, _, metric in pooled_results], percent_decimals + 2
    )
    best_miou, second_miou = _rank_values(
        [metric.miou for _, _, metric in pooled_results], percent_decimals + 2
    )
    best_mf1, second_mf1 = _rank_values(
        [metric.mf1 for _, _, metric in pooled_results], percent_decimals + 2
    )
    valid_kappas = [
        metric.kappa
        for _, _, metric in pooled_results
        if not math.isnan(metric.kappa)
    ]
    best_kappa, second_kappa = _rank_values(valid_kappas, kappa_decimals)
    header = (
        f"{'Experiment':<{name_width}}  {'Scenes':>6}  {'OA (%)':>{percent_width}}  "
        f"{'mIoU (%)':>{percent_width}}  {'mF1 (%)':>{percent_width}}  "
        f"{'Kappa':>{kappa_width}}"
    )
    print(header)
    print("-" * len(header))
    for name, results, metric in pooled_results:
        show_difference = baseline_metric is not None and name != difference_baseline
        print(
            f"{name:<{name_width}}  {len(results):>6d}  "
            f"{_metric_cell(metric.oa, best_oa, second_oa, baseline_metric.oa if show_difference else None, percentage=True, decimals=percent_decimals, width=percent_width)}  "
            f"{_metric_cell(metric.miou, best_miou, second_miou, baseline_metric.miou if show_difference else None, percentage=True, decimals=percent_decimals, width=percent_width)}  "
            f"{_metric_cell(metric.mf1, best_mf1, second_mf1, baseline_metric.mf1 if show_difference else None, percentage=True, decimals=percent_decimals, width=percent_width)}  "
            f"{_metric_cell(metric.kappa, best_kappa, second_kappa, baseline_metric.kappa if show_difference else None, percentage=False, decimals=kappa_decimals, width=kappa_width)}"
        )
    difference_note = (
        f" Values in parentheses are differences from {difference_baseline}; "
        "percentage-metric differences are percentage points."
        if baseline_metric is not None
        else ""
    )
    print(
        "\nBold values mark the best model and underlined values mark the "
        "second-best model for each scene or pooled-pixel metric "
        "at the displayed precision. Summary metrics are computed from the sum of "
        f"all scene confusion matrices.{difference_note}"
    )


def main() -> None:
    args = parse_args()
    if args.decimals < 0:
        raise ValueError("--decimals must be non-negative")
    if args.percent_decimals < 0:
        raise ValueError("--percent-decimals must be non-negative")
    if args.names is not None and len(args.names) != len(args.experiment_dirs):
        raise ValueError("--names must contain exactly one name per experiment directory")

    experiments: list[tuple[str, Path, list[SceneMetrics]]] = []
    for index, directory in enumerate(args.experiment_dirs):
        resolved = directory.expanduser().resolve()
        name = args.names[index] if args.names is not None else str(directory)
        results = load_experiment(resolved)
        experiments.append((name, resolved, results))

    if args.lr_baseline_config is not None:
        if any(name == args.lr_baseline_name for name, _, _ in experiments):
            raise ValueError(
                f"duplicate LR baseline display name: {args.lr_baseline_name!r}"
            )
        config_path = _resolve_project_path(args.lr_baseline_config)
        lr_results = load_lr_baseline(
            config_path,
            args.lr_baseline_input,
            args.lr_reference_dir,
        )
        experiments.append((args.lr_baseline_name, config_path, lr_results))

    if args.show_scenes:
        print_per_scene_comparison(experiments, args.decimals)
    difference_baseline = _find_difference_baseline(
        experiments, args.difference_baseline
    )
    print_cross_experiment_summary(
        experiments,
        args.decimals,
        args.percent_decimals,
        difference_baseline,
    )


if __name__ == "__main__":
    main()
