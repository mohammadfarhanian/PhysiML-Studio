"""Validated composition features. All ingredient values represent kg/m³ of *mixture*."""

from __future__ import annotations

import numpy as np
import pandas as pd

INGREDIENTS = (
    "cement_kg_m3",
    "slag_kg_m3",
    "fly_ash_kg_m3",
    "water_kg_m3",
    "superplasticizer_kg_m3",
    "coarse_aggregate_kg_m3",
    "fine_aggregate_kg_m3",
)
RAW_COLUMNS = (*INGREDIENTS, "age_days")
TARGET = "strength_mpa"
RATIO_COLUMNS = ("binder_kg_m3", "water_binder_ratio", "aggregate_binder_ratio")


class InputError(ValueError):
    """Invalid composition, never interpreted as an ordinary model prediction."""


def validate_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy and validate named, finite, nonnegative mixture inputs; no unit guessing."""
    if not isinstance(frame, pd.DataFrame):
        raise InputError("Expected a table with explicitly named units")
    if not frame.columns.is_unique:
        raise InputError("Duplicate input columns")
    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise InputError(f"Missing inputs: {', '.join(sorted(missing))}")
    if len(frame) == 0:
        raise InputError("At least one mixture is required")
    try:
        numeric = frame.loc[:, list(RAW_COLUMNS)].apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError("Inputs must be numeric") from exc
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise InputError("Inputs must be finite")
    if (numeric.loc[:, list(INGREDIENTS)] < 0).any().any():
        raise InputError("Ingredient masses cannot be negative")
    if (numeric["age_days"] <= 0).any():
        raise InputError("Curing age must be > 0 days")
    with np.errstate(over="ignore", invalid="ignore"):
        binder = numeric[["cement_kg_m3", "slag_kg_m3", "fly_ash_kg_m3"]].sum(axis=1)
    if not np.isfinite(binder.to_numpy()).all():
        raise InputError("Binder mass must be finite")
    if (binder <= 0).any():
        raise InputError("Binder (cement + slag + fly ash) must be > 0 kg/m³")
    return numeric.astype(float)


def features(frame: pd.DataFrame, *, augmented: bool) -> pd.DataFrame:
    values = validate_inputs(frame)
    if not augmented:
        return values
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        binder = values["cement_kg_m3"] + values["slag_kg_m3"] + values["fly_ash_kg_m3"]
        values["binder_kg_m3"] = binder
        values["water_binder_ratio"] = values["water_kg_m3"] / binder
        values["aggregate_binder_ratio"] = (
            values["coarse_aggregate_kg_m3"] + values["fine_aggregate_kg_m3"]
        ) / binder
    if not np.isfinite(values.to_numpy()).all():
        raise InputError("Engineered ratios are not finite")
    return values
