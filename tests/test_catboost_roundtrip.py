"""Synthetic CatBoost persistence regression tests, not scientific evidence."""

import joblib
import pandas as pd
import pytest
from catboost import CatBoostRegressor
from payload_fixtures import fixture_metadata
from sklearn.linear_model import Ridge
from test_features import VALID

from physiml.artifacts import ArtifactError, sha256_bytes
from physiml.features import features
from physiml.predictor import StrengthPredictor
from physiml.uncertainty import train_bounds


@pytest.fixture(params=[False, True], ids=["raw", "augmented"])
def catboost_payload(request):
    augmented = request.param
    frame = pd.DataFrame([{**VALID, "age_days": float(age)} for age in (7, 14, 28, 90)])
    model = CatBoostRegressor(
        iterations=3,
        depth=2,
        random_seed=42,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(features(frame, augmented=augmented), [12.0, 20.0, 25.0, 35.0])
    return {
        "model": model,
        "augmented": augmented,
        "q_mpa": 5.0,
        "bounds": train_bounds(frame),
        "version": "test-only",
        "metadata": {**fixture_metadata(augmented), "chosen_model": "catboost"},
    }


def test_catboost_verified_roundtrip(catboost_payload, tmp_path):
    original = StrengthPredictor(catboost_payload).predict(VALID)
    path = tmp_path / "synthetic-catboost.joblib"
    joblib.dump(catboost_payload, path)
    restored = StrengthPredictor.load(path, expected_sha256=sha256_bytes(path.read_bytes()))
    assert restored.payload["model"].is_fitted()
    assert restored.predict(VALID) == original


def test_catboost_reordered_schema_rejected(catboost_payload):
    model = catboost_payload["model"]
    model.set_feature_names(list(reversed(model.feature_names_)))
    with pytest.raises(ArtifactError, match="feature names or order"):
        StrengthPredictor(catboost_payload)


def test_catboost_incorrect_positive_count_rejected(catboost_payload, monkeypatch):
    monkeypatch.setattr(CatBoostRegressor, "n_features_in_", property(lambda self: 999))
    with pytest.raises(ArtifactError, match="feature count"):
        StrengthPredictor(catboost_payload)


def test_unfitted_catboost_rejected(catboost_payload):
    catboost_payload["model"] = CatBoostRegressor()
    with pytest.raises(ArtifactError, match="fitted"):
        StrengthPredictor(catboost_payload)


def test_sklearn_zero_count_not_exempted(catboost_payload):
    frame = pd.DataFrame([VALID, {**VALID, "age_days": 90.0}])
    model = Ridge().fit(features(frame, augmented=catboost_payload["augmented"]), [21.0, 29.0])
    model.n_features_in_ = 0
    catboost_payload["model"] = model
    catboost_payload["metadata"]["chosen_model"] = "ridge"
    with pytest.raises(ArtifactError, match="feature count"):
        StrengthPredictor(catboost_payload)
