import json
import shutil
from pathlib import Path

import pytest

from physiml.artifacts import (
    MODEL_PATH,
    RUN_FILES,
    ArtifactError,
    record_training_manifest,
    sha256_bytes,
)
from physiml.reporting import development_table, evaluation_binding, holdout_summary, report_bytes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def historical(tmp_path):
    shutil.copytree(ROOT / "docs/evidence/historical", tmp_path / "docs/evidence/historical")
    manifest = json.loads((tmp_path / "docs/evidence/historical/manifest.json").read_text())
    digest = manifest["private_artifact_sha256"][MODEL_PATH]
    return tmp_path, digest


def test_historical_reports_link_to_exact_model(historical):
    root, digest = historical
    table = development_table(root, digest)
    assert len(table) == 3
    assert (
        json.loads(report_bytes(root, "holdout_metrics.json", digest))["group_holdout"][
            "test_groups"
        ]
        == 86
    )


def test_unrelated_artifact_cannot_display_historical_results(historical):
    root, _ = historical
    with pytest.raises(ArtifactError):
        development_table(root, "0" * 64)


def test_corrupt_historical_report_refused(historical):
    root, digest = historical
    (root / "docs/evidence/historical/reports/ablation.csv").write_bytes(b"corrupt")
    with pytest.raises(ArtifactError, match="checksum"):
        development_table(root, digest)


def test_mutable_local_report_not_used_for_historical_model(historical):
    root, digest = historical
    (root / "reports").mkdir()
    (root / "reports/ablation.csv").write_bytes(b"wrong model")
    assert len(development_table(root, digest)) == 3


@pytest.fixture
def local_run(tmp_path):
    for name in RUN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    record_training_manifest(tmp_path, {})
    return tmp_path, sha256_bytes((tmp_path / MODEL_PATH).read_bytes())


def test_local_holdout_must_bind_training_run(local_run):
    root, digest = local_run
    path = root / "reports/holdout_metrics.json"
    path.write_text(json.dumps({"provenance": evaluation_binding(root, digest)}))
    assert report_bytes(root, "holdout_metrics.json", digest) == path.read_bytes()
    path.write_text(json.dumps({"provenance": {}}))
    with pytest.raises(ArtifactError, match="provenance"):
        report_bytes(root, "holdout_metrics.json", digest)


def test_local_changed_training_manifest_invalidates_holdout(local_run):
    root, digest = local_run
    (root / "reports/holdout_metrics.json").write_text(
        json.dumps({"provenance": evaluation_binding(root, digest)})
    )
    with (root / "reports/model_manifest.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ArtifactError, match="provenance"):
        report_bytes(root, "holdout_metrics.json", digest)


def test_historical_summary_validates_payload(historical):
    root, digest = historical
    payload = {
        "augmented": True,
        "q_mpa": 11.92331017691875,
        "metadata": {
            "chosen_model": "catboost",
            "fit_groups": 256,
            "calibration_groups": 86,
            "source_workbook_sha256": "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4",
        },
    }
    assert holdout_summary(root, digest, payload)["test_groups"] == 86
    payload["q_mpa"] = 1
    with pytest.raises(ValueError, match="interval width"):
        holdout_summary(root, digest, payload)
