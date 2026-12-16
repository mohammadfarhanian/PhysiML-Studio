"""Regression tests for accidental experiment overwrites."""

import sys

import pytest

from physiml.data import assert_split_disjoint, make_split
from physiml.experiment import require_fresh_outputs
from scripts import evaluate, prepare, train
from scripts.snapshot_evidence import REQUIRED, snapshot
from test_groups import synthetic


@pytest.mark.parametrize(
    ("command", "existing"),
    [
        (prepare.main, "data/prepared.csv"),
        (prepare.main, "models/strength.joblib"),
        (train.main, "models/strength.joblib"),
        (train.main, "reports/dev_metrics.json"),
        (train.main, "reports/holdout_metrics.json"),
        (evaluate.main, "reports/holdout_metrics.json"),
    ],
)
def test_existing_experiment_refused(
    tmp_path,
    monkeypatch,
    command,
    existing,
):
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys, "argv", ["evaluate.py", "--split", "holdout"]
    )

    artifact = tmp_path / existing
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"preserved experiment")

    with pytest.raises(FileExistsError, match="protected"):
        command()

    assert artifact.read_bytes() == b"preserved experiment"


def test_force_holdout_overwrite_removed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate.py", "--split", "holdout", "--force"],
    )

    with pytest.raises(SystemExit) as exc:
        evaluate.main()

    assert exc.value.code == 2


def test_fresh_output_paths_allowed(tmp_path):
    require_fresh_outputs(
        tmp_path, ("models/strength.joblib",)
    )


def test_dangling_output_symlink_refused(tmp_path):
    link = tmp_path / "artifact"

    link.symlink_to(tmp_path / "missing")

    with pytest.raises(FileExistsError):
        require_fresh_outputs(tmp_path, ("artifact",))


@pytest.mark.parametrize(
    "invalid",
    [
        True,
        1.5,
        "1",
        None,
    ],
)
def test_invalid_split_index_rejected(invalid):
    frame = synthetic()
    split = make_split(frame)

    split["fit"][0] = invalid

    with pytest.raises(ValueError, match="Non-integer"):
        assert_split_disjoint(frame, split)


def test_empty_partition_rejected():
    frame = synthetic()
    split = make_split(frame)

    split["fit"] = []

    with pytest.raises(ValueError, match="empty split"):
        assert_split_disjoint(frame, split)


def test_snapshot_cannot_overwrite_existing_evidence(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()

    historical = (
        tmp_path / "docs/evidence/historical"
    )
    historical.mkdir(parents=True)

    original = historical / "manifest.json"
    original.write_bytes(b"historical evidence")

    for name in REQUIRED:
        (reports / name).write_bytes(name.encode())

    destination = snapshot(tmp_path, "test-run")

    assert destination != historical

    for name in REQUIRED:
        assert (destination / name).read_bytes() == name.encode()

    with pytest.raises(FileExistsError):
        snapshot(tmp_path, "test-run")

    assert original.read_bytes() == b"historical evidence"


def test_snapshot_path_traversal_refused(tmp_path):
    with pytest.raises(ValueError, match="Invalid snapshot"):
        snapshot(tmp_path, "../historical")


def test_missing_reports_do_not_create_snapshot(tmp_path):
    with pytest.raises(FileNotFoundError):
        snapshot(tmp_path, "missing-run")

    assert not (tmp_path / "docs/evidence").exists()
