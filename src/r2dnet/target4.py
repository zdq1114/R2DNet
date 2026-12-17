"""Four-class Chesapeake products and evaluation metrics."""

from __future__ import annotations

from typing import Final

import numpy as np

TARGET4_NAMES: Final = ("built_up", "tree_canopy", "low_vegetation", "water")
TARGET4_COLORS_RGB: Final = np.asarray(
    [
        (235, 0, 0),
        (28, 95, 44),
        (223, 223, 194),
        (70, 107, 159),
    ],
    dtype=np.uint8,
)
NLCD_CODE_TO_TARGET4: Final = {
    21: 0,
    22: 0,
    23: 0,
    24: 0,
    41: 1,
    42: 1,
    43: 1,
    90: 1,
    31: 2,
    52: 2,
    71: 2,
    81: 2,
    82: 2,
    95: 2,
    11: 3,
}
CCLC_CODE_TO_TARGET4: Final = {1: 3, 2: 1, 3: 2, 4: 0, 5: 0, 6: 0}
# OpenEarthMap codes used by the Poland references: bare land, rangeland,
# developed space, road, tree, water, agriculture and building.
POLAND_REFERENCE_TO_TARGET4: Final = {
    1: 2,
    2: 2,
    3: 0,
    4: 0,
    5: 1,
    6: 3,
    7: 2,
    8: 0,
}
TARGET4_IGNORE: Final = 255


def reclassify_codes(values: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    target = np.full(values.shape, TARGET4_IGNORE, dtype=np.uint8)
    for source, destination in mapping.items():
        target[values == source] = destination
    return target


def prediction_indices_to_target4(
    prediction: np.ndarray,
    raw_class_codes: list[int],
    code_to_target4: dict[int, int] | None = None,
) -> np.ndarray:
    code_to_target4 = NLCD_CODE_TO_TARGET4 if code_to_target4 is None else code_to_target4
    lookup = np.full(len(raw_class_codes), TARGET4_IGNORE, dtype=np.uint8)
    for index, code in enumerate(raw_class_codes):
        if code in code_to_target4:
            lookup[index] = code_to_target4[code]
    output = np.full(prediction.shape, TARGET4_IGNORE, dtype=np.uint8)
    valid = prediction < len(lookup)
    output[valid] = lookup[prediction[valid]]
    return output


def target4_confusion(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rows are reference classes; columns are predictions plus invalid."""

    class_count = len(TARGET4_NAMES)
    valid_reference = reference != TARGET4_IGNORE
    evaluated_prediction = prediction.astype(np.int16, copy=True)
    evaluated_prediction[evaluated_prediction == TARGET4_IGNORE] = class_count
    pairs = (
        reference[valid_reference].astype(np.int64) * (class_count + 1)
        + evaluated_prediction[valid_reference]
    )
    return np.bincount(pairs, minlength=class_count * (class_count + 1)).reshape(
        class_count, class_count + 1
    )


def metrics_from_confusion(confusion: np.ndarray) -> dict:
    class_count = len(TARGET4_NAMES)
    intersection = np.diag(confusion[:, :class_count]).astype(np.float64)
    reference_count = confusion.sum(axis=1).astype(np.float64)
    prediction_count = confusion[:, :class_count].sum(axis=0).astype(np.float64)
    union = reference_count + prediction_count - intersection
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
    precision = np.divide(
        intersection,
        prediction_count,
        out=np.zeros_like(intersection),
        where=prediction_count > 0,
    )
    recall = np.divide(
        intersection,
        reference_count,
        out=np.zeros_like(intersection),
        where=reference_count > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(intersection),
        where=(precision + recall) > 0,
    )
    evaluated = int(confusion.sum())
    observed_agreement = float(intersection.sum() / max(evaluated, 1))
    expected_agreement = float(
        np.dot(reference_count, prediction_count) / max(evaluated * evaluated, 1)
    )
    kappa = (
        (observed_agreement - expected_agreement) / (1.0 - expected_agreement)
        if expected_agreement < 1.0
        else 0.0
    )
    return {
        "pixel_accuracy": observed_agreement,
        "overall_accuracy": observed_agreement,
        "mean_iou": float(iou.mean()),
        "mean_f1": float(f1.mean()),
        "kappa": float(kappa),
        "class_names": list(TARGET4_NAMES),
        "per_class_iou": dict(zip(TARGET4_NAMES, iou.tolist())),
        "per_class_precision": dict(zip(TARGET4_NAMES, precision.tolist())),
        "per_class_recall": dict(zip(TARGET4_NAMES, recall.tolist())),
        "per_class_f1": dict(zip(TARGET4_NAMES, f1.tolist())),
        "evaluated_pixel_count": evaluated,
        "invalid_or_unmapped_prediction_count": int(confusion[:, class_count].sum()),
        "confusion_matrix_rows": list(TARGET4_NAMES),
        "confusion_matrix_columns": [*TARGET4_NAMES, "invalid_or_unmapped"],
        "confusion_matrix": confusion.tolist(),
    }
