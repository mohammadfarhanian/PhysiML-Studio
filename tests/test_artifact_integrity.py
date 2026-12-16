"""Test verified loading and rejection of mixed experiment files."""

import io
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from physiml.artifacts import (
    MODEL_PATH,
    RUN_FILES,
    RUN_MANIFEST,
    ArtifactError,
    expected_model_sha256,
    record_training_manifest,
    sha256_bytes,
    verify_experiment_files,
)
from physiml.features import features
from physiml.predictor import StrengthPredictor
from physiml.uncertainty import train_bounds
from test_features import VALID


@pytest.fixture
def artifact(tmp_path):
    frame = pd.DataFrame([VALID])

    model = DummyRegressor().fit(
        features(frame, augmented=True),
        [25.0],
    )

    payload = {
        "model": model,
        "augmented": True,
        "q_mpa": 5.0,
        "bounds": train_bounds(frame),
        "version": "test-only",
        "metadata": {},
    }

    path = tmp_path / "trusted-test.joblib"
    joblib.dump(payload, path)

    return path, sha256_bytes(path.read_bytes())


@pytest.mark.parametrize(
    "expected",
    [None, "", "invalid", "0" * 64, "z" * 64],
)
def test_unverified_artifact_never_deserialized(
    artifact, monkeypatch, expected
):
    path, _ = artifact

    def forbidden(*args, **kwargs):
        pytest.fail("Unverified artifact was deserialized")

    monkeypatch.setattr(joblib, "load", forbidden)

    with pytest.raises(ArtifactError):
        StrengthPredictor.load(
            path,
            expected_sha256=expected,
        )


def test_valid_checksum_preserves_prediction(artifact):
    path, digest = artifact

    predictor = StrengthPredictor.load(
        path, expected_sha256=digest
    )

    result = predictor.predict(VALID)

    assert result["predicted_strength_mpa"] == 25.0
    assert result["interval_lower_mpa"] == 20.0
    assert result["interval_upper_mpa"] == 30.0


def test_deserializes_exact_verified_bytes(
    artifact, monkeypatch
):
    path, digest = artifact
    original = path.read_bytes()
    real_load = joblib.load

    def replace_before_loading(source, *args, **kwargs):
        # Replace the filename after verification.
        path.write_bytes(b"replacement bytes")

        assert isinstance(source, io.BytesIO)
        assert source.getvalue() == original

        return real_load(source, *args, **kwargs)

    monkeypatch.setattr(
        joblib, "load", replace_before_loading
    )

    predictor = StrengthPredictor.load(
        path, expected_sha256=digest
    )

    assert (
        predictor.predict(VALID)["predicted_strength_mpa"]
        == 25.0
    )


def test_missing_artifact_refused(tmp_path):
    with pytest.raises(ArtifactError, match="unavailable"):
        StrengthPredictor.load(
            tmp_path / "missing.joblib",
            expected_sha256="a" * 64,
        )


def test_corrupted_verified_artifact_refused(tmp_path):
    path = tmp_path / "corrupted.joblib"
    content = b"not a serialized model"
    path.write_bytes(content)

    with pytest.raises(ArtifactError, match="Invalid"):
        StrengthPredictor.load(
            path,
            expected_sha256=sha256_bytes(content),
        )


def test_custom_model_requires_explicit_checksum(tmp_path):
    path = tmp_path / "custom.joblib"

    with pytest.raises(ArtifactError, match="Custom model"):
        expected_model_sha256(path, root=tmp_path)

    assert expected_model_sha256(
        path,
        root=tmp_path,
        explicit="a" * 64,
    ) == "a" * 64


@pytest.fixture
def local_run(tmp_path):
    for name in RUN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())

    record_training_manifest(
        tmp_path, {"test_only": True}
    )

    return tmp_path


def test_training_manifest_binds_artifacts(local_run):
    expected = sha256_bytes(
        (local_run / MODEL_PATH).read_bytes()
    )

    assert verify_experiment_files(local_run) == expected

    assert expected_model_sha256(
        local_run / MODEL_PATH,
        root=local_run,
    ) == expected


@pytest.mark.parametrize(
    "name",
    [
        "data/raw/uci_concrete.zip",
        "data/prepared.csv",
        "reports/split_manifest.json",
        "reports/dev_metrics.json",
        "reports/interval_report.json",
        "models/strength.joblib",
    ],
)
def test_mixed_experiment_files_refused(local_run, name):
    (local_run / name).write_bytes(
        b"artifact from a different run"
    )

    with pytest.raises(
        ArtifactError,
        match="Experiment integrity failure",
    ):
        verify_experiment_files(local_run)


def test_manifest_cannot_be_overwritten(local_run):
    manifest = local_run / RUN_MANIFEST
    original = manifest.read_bytes()

    with pytest.raises(FileExistsError):
        record_training_manifest(local_run, {})

    assert manifest.read_bytes() == original


def test_incomplete_manifest_refused(local_run):
    path = local_run / RUN_MANIFEST

    manifest = json.loads(path.read_text())

    del manifest["files_sha256"][MODEL_PATH]

    path.write_text(json.dumps(manifest))

    with pytest.raises(ArtifactError, match="Incomplete"):
        verify_experiment_files(local_run)


def test_missing_manifest_refused(tmp_path):
    with pytest.raises(ArtifactError, match="manifest"):
        expected_model_sha256(
            tmp_path / MODEL_PATH,
            root=tmp_path,
        )
