"""Evidence binding and write-once behavior, using synthetic bytes only."""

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
from physiml.data import store_json
from physiml.receipts import BOUND_REPORTS, receipt_name, verified_local_report, write_bound_report


@pytest.fixture
def run(tmp_path):
    for name in RUN_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    record_training_manifest(tmp_path, {})
    return tmp_path, sha256_bytes((tmp_path / MODEL_PATH).read_bytes())


@pytest.mark.parametrize("name", sorted(BOUND_REPORTS))
def test_bound_report_roundtrip_and_overwrite_refusal(run, name):
    root, digest = run
    write_bound_report(root, name, {"result": 1}, digest)
    content = verified_local_report(root, name, digest)
    assert json.loads(content)["result"] == 1
    receipt = (root / receipt_name(name)).read_bytes()
    with pytest.raises(FileExistsError):
        write_bound_report(root, name, {"result": 2}, digest)
    assert verified_local_report(root, name, digest) == content
    assert (root / receipt_name(name)).read_bytes() == receipt


@pytest.mark.parametrize("name", sorted(BOUND_REPORTS))
def test_report_mutation_with_original_provenance_refused(run, name):
    root, digest = run
    write_bound_report(root, name, {"result": 1}, digest)
    path = root / "reports" / name
    data = json.loads(path.read_bytes())
    data["result"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(ArtifactError, match="checksum"):
        verified_local_report(root, name, digest)


def test_missing_receipt_refused(run):
    root, digest = run
    write_bound_report(root, "holdout_metrics.json", {}, digest)
    (root / receipt_name("holdout_metrics.json")).unlink()
    with pytest.raises(ArtifactError):
        verified_local_report(root, "holdout_metrics.json", digest)


def test_orphan_receipt_refuses_new_report(run):
    root, digest = run
    name = "holdout_metrics.json"
    (root / receipt_name(name)).write_bytes(b"orphan")
    with pytest.raises(FileExistsError):
        write_bound_report(root, name, {}, digest)
    assert not (root / "reports" / name).exists()


def test_wrong_model_binding_rejected(run):
    root, _ = run
    with pytest.raises(ArtifactError):
        write_bound_report(root, "http_smoke.json", {}, "0" * 64)
    assert not (root / "reports/http_smoke.json").exists()


def test_historical_report_bytes_verified(tmp_path):
    source = Path(__file__).resolve().parents[1] / "docs/evidence/historical"
    target = tmp_path / "docs/evidence/historical"
    shutil.copytree(source, target)
    (tmp_path / "reports").mkdir()
    name = "holdout_metrics.json"
    content = (target / "reports" / name).read_bytes()
    path = tmp_path / "reports" / name
    path.write_bytes(content)
    digest = json.loads((target / "manifest.json").read_text())["private_artifact_sha256"][
        MODEL_PATH
    ]
    assert verified_local_report(tmp_path, name, digest) == content
    path.write_bytes(content + b" ")
    with pytest.raises(ArtifactError, match="checksum"):
        verified_local_report(tmp_path, name, digest)


def test_json_writer_never_overwrites(tmp_path):
    path = tmp_path / "report.json"
    store_json(path, {"value": 1})
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        store_json(path, {"value": 2})
    assert path.read_bytes() == original


def test_invalid_json_does_not_create_file(tmp_path):
    path = tmp_path / "report.json"
    with pytest.raises(ValueError):
        store_json(path, {"value": float("nan")})
    assert not path.exists()
