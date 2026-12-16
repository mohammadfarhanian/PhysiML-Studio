"""The committed reproduction snapshot is verifiable without private artifacts."""

import shutil

import pytest

from scripts.verify_reproduction import LOCATION, ROOT, verify_reproduction


def test_committed_reproduction():
    verify_reproduction()


@pytest.mark.parametrize("mutation", ["changed", "missing", "extra"])
def test_reproduction_snapshot_tampering(tmp_path, mutation):
    destination = tmp_path / LOCATION
    shutil.copytree(ROOT / LOCATION, destination)
    path = destination / "reports/holdout_metrics.json"
    if mutation == "changed":
        path.write_bytes(path.read_bytes() + b"\n")
    elif mutation == "missing":
        path.unlink()
    else:
        (destination / "reports/unexpected.json").write_text("{}")
    with pytest.raises(ValueError):
        verify_reproduction(tmp_path)
