import json
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor
import pandas as pd

from physiml.api import app, get_predictor
from physiml.features import features
from physiml.predictor import StrengthPredictor
from physiml.uncertainty import train_bounds
from test_features import VALID


def predictor():
    # Test-only trained dummy; never represented as real-world empirical model.
    frame = pd.DataFrame([VALID, {**VALID, "age_days": 90.}])
    model = DummyRegressor().fit(features(frame, augmented=False), [21.0, 29.0])
    return StrengthPredictor({"model": model, "augmented": False,
                              "q_mpa": 4., "bounds": train_bounds(frame),
                              "version": "test-only", "metadata": {}})


def test_http_valid_invalid_and_parity():
    pred = predictor()
    app.dependency_overrides[get_predictor] = lambda: pred
    try:
        client = TestClient(app)
        response = client.post("/predict", json=VALID)
        assert response.status_code == 200
        assert response.json() == pred.predict(VALID)
        assert "certified" in response.json()["disclaimer"]
        bad = {**VALID, "cement_kg_m3": 0., "slag_kg_m3": 0., "fly_ash_kg_m3": 0.}
        assert client.post("/predict", json=bad).status_code == 422
        assert client.post("/predict", json={**VALID, "water_kg_m3": -1.}).status_code == 422
        assert client.post("/predict", json={**VALID, "age_days": 0.}).status_code == 422
        assert client.post("/predict", content=json.dumps({**VALID, "age_days": float("inf")}, allow_nan=True), headers={"content-type": "application/json"}).status_code == 422
        assert client.post("/predict", json={**VALID, "cement_kg_m3": "300"}).status_code == 422
        assert client.post("/predict", json={**VALID, "unknown": 100.}).status_code == 422
        assert client.post("/predict", content="bad-json", headers={"content-type": "application/json"}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def test_applicability_warning_not_refusal():
    pred = predictor()
    app.dependency_overrides[get_predictor] = lambda: pred
    try:
        result = TestClient(app).post("/predict", json={**VALID, "age_days": 365.})
        assert result.status_code == 200
        assert result.json()["applicability"] == "warning"
    finally:
        app.dependency_overrides.clear()
