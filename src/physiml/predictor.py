"""Verified model loading and one validated prediction path."""

from __future__ import annotations

import io
import math
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from physiml.artifacts import ArtifactError, read_verified_bytes, validate_digest
from physiml.contracts import validate_mix
from physiml.features import RATIO_COLUMNS, RAW_COLUMNS, features
from physiml.uncertainty import applicability

RESEARCH_ONLY = (
    "Research estimate only. Not a certified concrete mix design, "
    "structural-safety assessment, or substitute for laboratory testing."
)
CALIBRATION_METHOD = "group maximum absolute residual; finite-sample 90% quantile"
NOMINAL_LEVEL = 0.9


class PredictionError(RuntimeError):
    """The estimator failed or returned an unusable result."""


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ArtifactError(f"Invalid numeric artifact field: {label}")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ArtifactError(f"Invalid numeric artifact field: {label}") from exc
    if not math.isfinite(result):
        raise ArtifactError(f"Nonfinite artifact field: {label}")
    return result


def validate_payload(payload: dict) -> None:
    required = {"model", "augmented", "q_mpa", "bounds", "version", "metadata"}
    if not isinstance(payload, dict) or not required <= payload.keys():
        raise ArtifactError("Incomplete model artifact")
    model = payload["model"]
    if not callable(getattr(model, "predict", None)):
        raise ArtifactError("Model must implement predict")
    augmented = payload["augmented"]
    if type(augmented) is not bool:
        raise ArtifactError("Invalid feature mode")
    if not isinstance(payload["version"], str) or not payload["version"].strip():
        raise ArtifactError("Invalid model version")
    q = finite_number(payload["q_mpa"], "q_mpa")
    if q < 0 or not math.isfinite(2 * q):
        raise ArtifactError("Invalid calibration half-width")
    expected_bounds = set((*RAW_COLUMNS, *RATIO_COLUMNS))
    bounds = payload["bounds"]
    if not isinstance(bounds, dict) or set(bounds) != expected_bounds:
        raise ArtifactError("Invalid applicability bounds schema")
    for key, pair in bounds.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ArtifactError(f"Invalid applicability bound: {key}")
        low, high = (finite_number(value, key) for value in pair)
        if low > high:
            raise ArtifactError(f"Reversed applicability bound: {key}")
    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise ArtifactError("Invalid model metadata")
    if metadata.get("chosen_model") not in ("mean", "ridge", "forest", "catboost"):
        raise ArtifactError("Invalid selected model metadata")
    if metadata.get("chosen_augmented") is not augmented:
        raise ArtifactError("Inconsistent feature mode metadata")
    validate_digest(metadata.get("source_workbook_sha256"))
    for key in ("fit_groups", "calibration_groups"):
        value = metadata.get(key)
        if type(value) is not int or value <= 0:
            raise ArtifactError(f"Invalid metadata: {key}")
    if type(metadata.get("train_seed")) is not int:
        raise ArtifactError("Invalid training seed")
    if metadata.get("unit_spec") != "kg/m^3, days -> MPa":
        raise ArtifactError("Invalid model units")
    if metadata.get("calibration_method") != CALIBRATION_METHOD:
        raise ArtifactError("Incompatible calibration method")
    if "nominal_level" in metadata and metadata["nominal_level"] != NOMINAL_LEVEL:
        raise ArtifactError("Inconsistent nominal coverage")
    n = metadata["calibration_groups"]
    if math.ceil((n + 1) * NOMINAL_LEVEL) > n:
        raise ArtifactError("Insufficient calibration groups")
    if "prepared_csv_sha256" in metadata:
        validate_digest(metadata["prepared_csv_sha256"])
    if "split_manifest_sha256" in metadata:
        validate_digest(metadata["split_manifest_sha256"])

    expected_features = (*RAW_COLUMNS, *RATIO_COLUMNS) if augmented else RAW_COLUMNS
    # sklearn and CatBoost expose different schema attributes. Validate when
    # the estimator exposes a nonempty feature-name list or a feature count.
    for attr in ("feature_names_in_", "feature_names_"):
        names = getattr(model, attr, None)
        if names is not None and len(names) and tuple(names) != expected_features:
            raise ArtifactError("Model feature names or order do not match feature mode")
    count = getattr(model, "n_features_in_", None)
    if isinstance(model, CatBoostRegressor):
        # CatBoost issue #3145: deserialization can reset n_features_in_ to 0.
        # Never accept that sentinel without a fitted model and full named schema.
        if not model.is_fitted():
            raise ArtifactError("CatBoost model must be fitted")
        if tuple(model.feature_names_) != tuple(expected_features):
            raise ArtifactError("CatBoost feature names or order do not match feature mode")
        if count == 0:
            count = len(model.feature_names_)
    if count is not None and count != len(expected_features):
        raise ArtifactError("Model feature count does not match feature mode")


class StrengthPredictor:
    def __init__(self, payload: dict):
        validate_payload(payload)
        self.payload = payload

    @classmethod
    def load(cls, path: Path, *, expected_sha256: str | None = None) -> StrengthPredictor:
        # The expected hash must come from a trusted source, not a download.
        content = read_verified_bytes(path, expected_sha256)
        try:
            payload = joblib.load(io.BytesIO(content))
            return cls(payload)
        except ArtifactError:
            raise
        except Exception as exc:
            raise ArtifactError("Invalid or incompatible model artifact") from exc

    def predict(self, mix: dict) -> dict:
        frame = pd.DataFrame([validate_mix(mix)])
        x = features(frame, augmented=self.payload["augmented"])
        try:
            result = np.asarray(self.payload["model"].predict(x))
            if result.shape != (1,) or result.dtype.kind not in "iuf":
                raise PredictionError("Model returned an invalid prediction shape or type")
            pred = float(result[0])
            q = float(self.payload["q_mpa"])
            if not all(map(math.isfinite, (pred, pred - q, pred + q))):
                raise PredictionError("Model returned a nonfinite prediction or interval")
            flag = applicability(frame, self.payload["bounds"])[0]
        except PredictionError:
            raise
        except Exception as exc:
            raise PredictionError("Model inference failed") from exc
        # Do not clip negative predictions or intervals: historical protocol.
        return {
            "predicted_strength_mpa": round(pred, 3),
            "interval_lower_mpa": round(pred - q, 3),
            "interval_upper_mpa": round(pred + q, 3),
            "interval_nominal_level": NOMINAL_LEVEL,
            "applicability": flag["status"],
            "outside_training_bounds": flag["outside_training_bounds"],
            "model_version": self.payload["version"],
            "disclaimer": RESEARCH_ONLY,
        }
