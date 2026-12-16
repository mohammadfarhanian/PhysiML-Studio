"""One prediction path used by tests, HTTP, CLI, and Streamlit."""
from __future__ import annotations

import io
from pathlib import Path

import joblib
import pandas as pd

from physiml.artifacts import ArtifactError, read_verified_bytes
from physiml.features import RAW_COLUMNS, features
from physiml.uncertainty import applicability

RESEARCH_ONLY = ("Research estimate only. Not a certified concrete mix design, "
                 "structural-safety assessment, or substitute for laboratory testing.")


class StrengthPredictor:
    def __init__(self, payload: dict):
        required = {"model", "augmented", "q_mpa", "bounds", "version", "metadata"}
        if not required <= payload.keys():
            raise ValueError("Incomplete model artifact")
        self.payload = payload

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        expected_sha256: str | None = None,
    ) -> "StrengthPredictor":
        # A checksum is not a sandbox. Only trust artifacts
        # from an approved, operator-controlled source.
        content = read_verified_bytes(path, expected_sha256)
        try:
            payload = joblib.load(io.BytesIO(content))
            return cls(payload)
        except Exception as exc:
            raise ArtifactError("Invalid or incompatible model artifact") from exc

    def predict(self, mix: dict) -> dict:
        frame = pd.DataFrame([{key: mix[key] for key in RAW_COLUMNS}])
        x = features(frame, augmented=bool(self.payload["augmented"]))
        pred = float(self.payload["model"].predict(x)[0])
        q = float(self.payload["q_mpa"])
        flag = applicability(frame, self.payload["bounds"])[0]
        return {
            "predicted_strength_mpa": round(pred, 3),
            "interval_lower_mpa": round(pred - q, 3),
            "interval_upper_mpa": round(pred + q, 3),
            "interval_nominal_level": 0.9,
            "applicability": flag["status"],
            "outside_training_bounds": flag["outside_training_bounds"],
            "model_version": self.payload["version"],
            "disclaimer": RESEARCH_ONLY,
        }
