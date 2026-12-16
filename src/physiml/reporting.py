"""Read scientific evidence only when associated with the loaded artifact."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from physiml.artifacts import (
    HISTORICAL_MANIFEST,
    MODEL_PATH,
    RUN_MANIFEST,
    ArtifactError,
    read_manifest,
    read_verified_bytes,
    run_hashes,
    sha256_bytes,
)
from physiml.uncertainty import finite_real

ABLATION_COLUMNS = (
    "model",
    "raw_cv_mae_mpa",
    "augmented_cv_mae_mpa",
    "augmented_minus_raw_cv_mae_mpa",
)


def evaluation_binding(root: Path, model_sha256: str) -> dict:
    """Identify the training manifest, model and split for a new evaluation."""
    hashes = run_hashes(root)
    if hashes[MODEL_PATH] != model_sha256:
        raise ArtifactError("Evaluation model does not match training provenance")
    path = root / RUN_MANIFEST
    if not path.is_file():
        raise ArtifactError("New evaluations require a local training manifest")
    return {
        "model_sha256": model_sha256,
        "split_manifest_sha256": hashes["reports/split_manifest.json"],
        "training_manifest_sha256": sha256_bytes(path.read_bytes()),
    }


def report_bytes(root: Path, name: str, model_sha256: str) -> bytes:
    if name not in {"ablation.csv", "holdout_metrics.json"}:
        raise ArtifactError("Unsupported scientific report")
    historical = (
        read_manifest(root / HISTORICAL_MANIFEST)
        if (root / HISTORICAL_MANIFEST).is_file()
        else None
    )
    if (
        historical is not None
        and historical.get("private_artifact_sha256", {}).get(MODEL_PATH) == model_sha256
    ):
        if historical.get("experiment_id") != "physiml-uci-historical-2026-11-22":
            raise ArtifactError("Invalid historical experiment identity")
        hashes = historical["historical_report_sha256"]
        return read_verified_bytes(root / "docs/evidence/historical/reports" / name, hashes[name])
    hashes = run_hashes(root)
    if hashes[MODEL_PATH] != model_sha256 or not (root / RUN_MANIFEST).is_file():
        raise ArtifactError("No matching scientific evidence for this model")
    if name == "ablation.csv":
        return read_verified_bytes(root / "reports" / name, hashes[f"reports/{name}"])
    content = (root / "reports" / name).read_bytes()
    data = json.loads(content)
    if data.get("provenance") != evaluation_binding(root, model_sha256):
        raise ArtifactError("Holdout report does not match model and training provenance")
    return content


def development_table(root: Path, model_sha256: str) -> pd.DataFrame:
    table = pd.read_csv(io.BytesIO(report_bytes(root, "ablation.csv", model_sha256)))
    if (
        tuple(table.columns) != ABLATION_COLUMNS
        or len(table) != 3
        or set(table.model) != {"ridge", "forest", "catboost"}
    ):
        raise ValueError("Invalid development table schema")
    numeric = table.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(numeric).all() or (numeric[:, :2] < 0).any():
        raise ValueError("Invalid development metrics")
    if not np.allclose(numeric[:, 1] - numeric[:, 0], numeric[:, 2], rtol=1e-10, atol=1e-10):
        raise ValueError("Inconsistent development differences")
    return table


def holdout_summary(root: Path, model_sha256: str, payload: dict) -> dict:
    data = json.loads(report_bytes(root, "holdout_metrics.json", model_sha256))
    metadata = payload["metadata"]
    if (
        data["source_workbook_sha256"] != metadata["source_workbook_sha256"]
        or data["selected_model"] != metadata["chosen_model"]
        or data["selected_augmented"] is not payload["augmented"]
    ):
        raise ValueError("Holdout metadata does not match model")
    metric = data["group_holdout"]
    interval = metric["interval"]
    for key in ("mae_mpa", "rmse_mpa", "r2"):
        value = finite_real(metric[key], key)
        if key != "r2" and value < 0 or key == "r2" and value > 1:
            raise ValueError("Invalid holdout metric")
    for key in ("row_coverage", "group_all_ages_coverage"):
        if not 0 <= finite_real(interval[key], key) <= 1:
            raise ValueError("Invalid observed coverage")
    for key in ("test_rows", "test_groups", "fit_groups", "calibration_groups"):
        if type(metric[key]) is not int or metric[key] <= 0:
            raise ValueError("Invalid holdout count")
    if (
        metric["test_groups"] > metric["test_rows"]
        or interval["rows"] != metric["test_rows"]
        or interval["groups"] != metric["test_groups"]
        or metric["fit_groups"] != metadata["fit_groups"]
        or metric["calibration_groups"] != metadata["calibration_groups"]
        or not math_isclose(interval["mean_interval_width_mpa"], 2 * payload["q_mpa"])
    ):
        raise ValueError("Inconsistent holdout counts or interval width")
    return metric


def math_isclose(value, expected) -> bool:
    return bool(np.isclose(finite_real(value, "Interval width"), expected, rtol=1e-10, atol=1e-10))
