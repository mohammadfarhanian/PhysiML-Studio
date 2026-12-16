"""Malformed requests, artifacts and estimator outputs must fail safely."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from payload_fixtures import fixture_metadata
from sklearn.linear_model import Ridge
from test_features import VALID

from physiml.api import app, get_predictor, load_predictor
from physiml.artifacts import ArtifactError
from physiml.features import InputError, features
from physiml.predictor import PredictionError, StrengthPredictor
from physiml.uncertainty import train_bounds


@pytest.fixture
def payload():
    frame = pd.DataFrame([VALID, {**VALID, "age_days": 90.0}])
    return {
        "model": Ridge().fit(features(frame, augmented=True), [21.0, 29.0]),
        "augmented": True,
        "q_mpa": 5.0,
        "bounds": train_bounds(frame),
        "version": "test-only",
        "metadata": {**fixture_metadata(True), "chosen_model": "ridge"},
    }


@pytest.mark.parametrize(
    "updates",
    [
        {"age_days": "28"},
        {"age_days": True},
        {"age_days": None},
        {"age_days": float("nan")},
        {"age_days": float("inf")},
        {"age_days": 10**400},
        {"water_kg_m3": -1},
        {"age_days": 0},
        {"unexpected": 1},
        {"cement_kg_m3": 0, "slag_kg_m3": 0, "fly_ash_kg_m3": 0},
        {"cement_kg_m3": 1e308, "slag_kg_m3": 1e308},
        {"coarse_aggregate_kg_m3": 1e308, "fine_aggregate_kg_m3": 1e308},
        {"cement_kg_m3": 1e-300, "slag_kg_m3": 0, "water_kg_m3": 1e300},
    ],
)
def test_invalid_requests_rejected_by_direct_and_http(payload, updates):
    predictor = StrengthPredictor(payload)
    data = {**VALID, **updates}
    with pytest.raises(InputError):
        predictor.predict(data)
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        response = TestClient(app).post(
            "/predict",
            content=json.dumps(data, allow_nan=True),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 422, response.text
    finally:
        app.dependency_overrides.clear()


def test_missing_field_rejected(payload):
    data = dict(VALID)
    del data["water_kg_m3"]
    with pytest.raises(InputError, match="water_kg_m3"):
        StrengthPredictor(payload).predict(data)


@pytest.mark.parametrize(
    "update",
    [
        {"model": None},
        {"augmented": "false"},
        {"version": ""},
        {"q_mpa": -1},
        {"q_mpa": float("nan")},
        {"q_mpa": float("inf")},
        {"q_mpa": True},
        {"q_mpa": 1e308},
        {"bounds": {}},
        {"metadata": None},
        {"metadata": {}},
    ],
)
def test_invalid_payload_refused(payload, update):
    with pytest.raises(ArtifactError):
        StrengthPredictor({**payload, **update})


@pytest.mark.parametrize("bounds", [(2, 1), (0, float("nan")), (0, float("inf")), (0,), (False, 1)])
def test_malformed_bounds_refused(payload, bounds):
    payload["bounds"]["age_days"] = bounds
    with pytest.raises(ArtifactError):
        StrengthPredictor(payload)


@pytest.mark.parametrize(
    "change",
    [
        {"chosen_augmented": False},
        {"source_workbook_sha256": "bad"},
        {"calibration_groups": 1},
        {"fit_groups": True},
        {"train_seed": "42"},
        {"calibration_method": "wrong"},
        {"nominal_level": 0.95},
    ],
)
def test_inconsistent_metadata_refused(payload, change):
    payload["metadata"].update(change)
    with pytest.raises(ArtifactError):
        StrengthPredictor(payload)


def test_estimator_feature_schema_refused(payload):
    payload["augmented"] = False
    payload["metadata"]["chosen_augmented"] = False
    with pytest.raises(ArtifactError, match="feature"):
        StrengthPredictor(payload)


@pytest.mark.parametrize(
    "result", [[], [1, 2], [[1]], [float("nan")], [float("inf")], ["25"], [True]]
)
def test_bad_estimator_outputs_are_serving_errors(payload, monkeypatch, result):
    predictor = StrengthPredictor(payload)
    monkeypatch.setattr(payload["model"], "predict", lambda x: np.asarray(result))
    with pytest.raises(PredictionError):
        predictor.predict(VALID)
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        response = TestClient(app).post("/predict", json=VALID)
        assert response.status_code == 503
        assert response.json()["detail"] == "Model inference unavailable"
    finally:
        app.dependency_overrides.clear()


def test_negative_estimate_not_silently_clipped(payload, monkeypatch):
    predictor = StrengthPredictor(payload)
    monkeypatch.setattr(payload["model"], "predict", lambda x: np.array([-2.0]))
    result = predictor.predict(VALID)
    assert result["predicted_strength_mpa"] == -2.0
    assert result["interval_lower_mpa"] == -7.0
    assert result["interval_upper_mpa"] == 3.0


def test_estimator_exception_not_leaked(payload, monkeypatch):
    predictor = StrengthPredictor(payload)

    def broken(x):
        raise ValueError("internal private path")

    monkeypatch.setattr(payload["model"], "predict", broken)
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        response = TestClient(app).post("/predict", json=VALID)
        assert response.status_code == 503
        assert "private path" not in response.text
    finally:
        app.dependency_overrides.clear()


def test_readiness_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSIML_MODEL_PATH", str(tmp_path / "missing.joblib"))
    monkeypatch.setenv("PHYSIML_MODEL_SHA256", "a" * 64)
    load_predictor.cache_clear()
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["model_ready"] is False
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json=VALID).status_code == 503
