"""Split-calibrated group-max residual intervals and descriptive training domain."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
import pandas as pd

from physiml.features import RATIO_COLUMNS, RAW_COLUMNS, features


def finite_real(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite real number")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite real number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite real number")
    return result


def residuals_and_groups(y, pred, groups) -> tuple[np.ndarray, list]:
    actual, predicted = np.asarray(y), np.asarray(pred)
    if (
        actual.ndim != 1
        or predicted.ndim != 1
        or actual.shape != predicted.shape
        or not actual.size
    ):
        raise ValueError("Residual vectors must have matching positive length and one dimension")
    if actual.dtype.kind not in "iuf" or predicted.dtype.kind not in "iuf":
        raise ValueError("Residual vectors must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        actual = actual.astype(float)
        predicted = predicted.astype(float)
        errors = np.abs(actual - predicted)
    if not np.isfinite(errors).all():
        raise ValueError("Residuals must be finite")
    if isinstance(groups, (str, bytes)):
        raise ValueError("Invalid group vector")
    try:
        ids = list(groups)
    except TypeError as exc:
        raise ValueError("Invalid group vector") from exc
    if len(ids) != len(errors):
        raise ValueError("Group vector must match residual length")
    for value in ids:
        # Project group keys are nonempty strings. Integer IDs also support
        # synthetic protocol tests without permitting ambiguous float labels.
        if isinstance(value, str) and value.strip():
            continue
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            continue
        raise ValueError("Invalid or missing group identifier")
    return errors, ids


def group_max_quantile(
    y: np.ndarray, pred: np.ndarray, groups: pd.Series, alpha: float = 0.1
) -> tuple[float, int]:
    """Per-group max residual, assuming exchangeable formulation groups."""
    alpha = finite_real(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    errors, ids = residuals_and_groups(y, pred, groups)
    tmp = pd.DataFrame({"group": ids, "error": errors})
    scores = np.sort(tmp.groupby("group", sort=False).error.max().to_numpy())
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if not 1 <= rank <= n:
        raise ValueError("Too few calibration groups for this alpha")
    return float(scores[rank - 1]), n


def train_bounds(frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    if frame.empty:
        raise ValueError("Cannot derive bounds from empty fit data")
    aug = features(frame, augmented=True)
    return {col: (float(aug[col].min()), float(aug[col].max())) for col in aug.columns}


def validate_bounds(bounds: dict) -> None:
    if not isinstance(bounds, dict) or set(bounds) != set((*RAW_COLUMNS, *RATIO_COLUMNS)):
        raise ValueError("Invalid applicability bounds schema")
    for name, pair in bounds.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Invalid applicability bound: {name}")
        low, high = (finite_real(v, name) for v in pair)
        if low > high:
            raise ValueError(f"Reversed applicability bound: {name}")


def applicability(frame: pd.DataFrame, bounds: dict) -> list[dict]:
    validate_bounds(bounds)
    aug = features(frame, augmented=True)
    result = []
    for _, row in aug.iterrows():
        offending = [
            column
            for column, (low, high) in bounds.items()
            if not low <= float(row[column]) <= high
        ]
        result.append(
            {"status": "warning" if offending else "in_range", "outside_training_bounds": offending}
        )
    return result


def interval_metrics(y: np.ndarray, pred: np.ndarray, q: float, groups: pd.Series) -> dict:
    q = finite_real(q, "Calibration half-width")
    if q < 0 or not math.isfinite(2 * q):
        raise ValueError("Invalid calibration half-width")
    errors, ids = residuals_and_groups(y, pred, groups)
    covered = errors <= q
    by_group = (
        pd.DataFrame({"group": ids, "covered": covered}).groupby("group", sort=False).covered.all()
    )
    return {
        "row_coverage": float(covered.mean()),
        "group_all_ages_coverage": float(by_group.mean()),
        "mean_interval_width_mpa": float(2 * q),
        "rows": len(covered),
        "groups": len(by_group),
    }
