"""Split-calibrated group-max residual intervals and descriptive training domain."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from physiml.features import features


def group_max_quantile(y: np.ndarray, pred: np.ndarray, groups: pd.Series, alpha: float = 0.1) -> tuple[float, int]:
    """Per-group max residual -> quantile; conservative for multiple ages per group.

    Assumes exchangeable formulation groups for calibration claims, not covariate shift.
    """
    if not (0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1")
    if len(y) != len(pred) or len(y) != len(groups) or len(y) == 0:
        raise ValueError("Calibration vectors must have matching positive length")
    tmp = pd.DataFrame({"group": list(groups), "error": np.abs(np.asarray(y) - np.asarray(pred))})
    if not np.isfinite(tmp.error).all():
        raise ValueError("Calibration errors must be finite")
    scores = np.sort(tmp.groupby("group").error.max().to_numpy())
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if rank > n:
        raise ValueError("Too few calibration groups for this alpha")
    return float(scores[rank - 1]), n


def train_bounds(frame: pd.DataFrame) -> dict[str, tuple[float, float]]:
    aug = features(frame, augmented=True)
    return {col: (float(aug[col].min()), float(aug[col].max())) for col in aug.columns}


def applicability(frame: pd.DataFrame, bounds: dict) -> list[dict]:
    aug = features(frame, augmented=True)
    result = []
    for _, row in aug.iterrows():
        offending = [column for column, (low, high) in bounds.items()
                     if not low <= float(row[column]) <= high]
        result.append({"status": "warning" if offending else "in_range",
                       "outside_training_bounds": offending})
    return result


def interval_metrics(y: np.ndarray, pred: np.ndarray, q: float, groups: pd.Series) -> dict:
    covered = np.abs(np.asarray(y) - np.asarray(pred)) <= q
    by_group = pd.DataFrame({"group": list(groups), "covered": covered}).groupby("group").covered.all()
    return {"row_coverage": float(covered.mean()), "group_all_ages_coverage": float(by_group.mean()),
            "mean_interval_width_mpa": float(2 * q), "rows": len(covered),
            "groups": len(by_group)}
