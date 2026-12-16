import hashlib

import joblib
import pandas as pd
from payload_fixtures import fixture_metadata
from sklearn.dummy import DummyRegressor
from test_features import VALID

from physiml.features import features
from physiml.predictor import StrengthPredictor
from physiml.uncertainty import train_bounds


def test_save_reload_predictions_identical(tmp_path):
    row = pd.DataFrame([VALID])
    model = DummyRegressor().fit(features(row, augmented=True), [25.0])
    artifact = {
        "model": model,
        "augmented": True,
        "q_mpa": 5.0,
        "bounds": train_bounds(row),
        "version": "test-only",
        "metadata": fixture_metadata(True),
    }
    path = tmp_path / "test-only.joblib"
    joblib.dump(artifact, path)
    assert StrengthPredictor.load(
        path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    ).predict(VALID) == StrengthPredictor(artifact).predict(VALID)
