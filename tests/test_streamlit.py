"""Permanent no-network Streamlit AppTest scenarios with a TEST-ONLY model."""

import hashlib
from pathlib import Path

import joblib
import pandas as pd
import pytest
from payload_fixtures import fixture_metadata
from sklearn.dummy import DummyRegressor
from test_features import VALID

from physiml.features import features
from physiml.uncertainty import train_bounds

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
AppTest = streamlit_testing.AppTest
APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture()
def launch_app(tmp_path, monkeypatch):
    # No source dataset download and no access to any real trained model in CI.
    models = tmp_path / "models"
    models.mkdir()
    frame = pd.DataFrame([VALID, {**VALID, "age_days": 90.0}])
    fitted = DummyRegressor(strategy="mean").fit(features(frame, augmented=True), [21.0, 29.0])
    joblib.dump(
        {
            "model": fitted,
            "augmented": True,
            "q_mpa": 5.0,
            "bounds": train_bounds(frame),
            "version": "test-only",
            "metadata": fixture_metadata(True),
        },
        models / "strength.joblib",
    )
    monkeypatch.chdir(tmp_path)
    artifact = models / "strength.joblib"
    monkeypatch.setenv("PHYSIML_MODEL_PATH", str(artifact))
    monkeypatch.setenv(
        "PHYSIML_MODEL_SHA256",
        hashlib.sha256(artifact.read_bytes()).hexdigest(),
    )

    def run():
        app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
        assert not app.exception, app.exception
        return app

    return run


def test_dashboard_normal_prediction(launch_app):
    app = launch_app()
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert len(app.metric) > 0
    assert "MPa" in app.metric[0].value


def test_dashboard_ood_warning(launch_app):
    app = launch_app()
    app.number_input(key="age_days").set_value(10000.0)
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert any("Outside observed fit-data ranges" in warning.value for warning in app.warning)


def test_dashboard_rejects_zero_binder(launch_app):
    app = launch_app()
    for name in ("cement_kg_m3", "slag_kg_m3", "fly_ash_kg_m3"):
        app.number_input(key=name).set_value(0.0)
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert any("Invalid mixture" in error.value for error in app.error)


def test_unbound_reports_are_not_displayed(launch_app, tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "holdout_metrics.json").write_text('{"group_holdout":{"mae_mpa":999}}')
    (reports / "ablation.csv").write_text("model,metric\nother,999\n")
    app = launch_app()
    app.form_submit_button[0].click().run()
    assert not app.exception
    assert len(app.metric) > 0
    assert not app.dataframe
    assert any("Holdout results unavailable" in item.value for item in app.warning)
