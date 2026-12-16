"""Verify the committed D1 reproduction evidence, without model or dataset files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCATION = Path("docs/evidence/reproduction-d1")
BOUND = ("holdout_metrics.json", "http_smoke.json", "http_live.json")
REPORTS = frozenset(
    {
        "ablation.csv",
        "acceptance.md",
        "applicability.json",
        "data_audit.json",
        "dev_metrics.json",
        "feature_checks.json",
        "feature_importance.csv",
        "group_audit.json",
        "holdout_metrics.json",
        "http_live.json",
        "http_smoke.json",
        "interval_report.json",
        "model_manifest.json",
        "source_ledger.json",
        "source_ledger.md",
        "split_manifest.json",
        *(f"{name}.receipt.json" for name in BOUND),
    }
)
EXPECTED_MODEL = "20e28552097c9e45c14c89089037a2e9ed7c6fbba52db39c5f3082af8d669b35"


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_reproduction(root: Path = ROOT) -> None:
    location = root / LOCATION
    manifest = json.loads((location / "manifest.json").read_bytes())
    require(manifest["schema_version"] == 1, "Unsupported reproduction schema")
    require(manifest["source_revision"].startswith("1506d75"), "Unexpected D1 revision")
    require(set(manifest["reports_sha256"]) == REPORTS, "Unexpected report manifest")
    reports = location / "reports"
    require({p.name for p in reports.iterdir()} == REPORTS, "Unexpected snapshot contents")
    content = {}
    for name in sorted(REPORTS):
        path = reports / name
        require(path.is_file() and not path.is_symlink(), f"Invalid snapshot file: {name}")
        content[name] = path.read_bytes()
        require(
            digest(content[name]) == manifest["reports_sha256"][name],
            f"Report checksum mismatch: {name}",
        )

    training = json.loads(content["model_manifest.json"])
    require(training["kind"] == "local_training_run", "Invalid training manifest")
    hashes = training["files_sha256"]
    require(
        hashes["models/strength.joblib"] == EXPECTED_MODEL, "Unexpected reproduction model hash"
    )
    for name, expected in hashes.items():
        if name.startswith("reports/"):
            require(
                digest(content[Path(name).name]) == expected, f"Training report mismatch: {name}"
            )
    binding = {
        "model_sha256": EXPECTED_MODEL,
        "split_manifest_sha256": digest(content["split_manifest.json"]),
        "training_manifest_sha256": digest(content["model_manifest.json"]),
    }
    for name in BOUND:
        receipt = json.loads(content[f"{name}.receipt.json"])
        report = json.loads(content[name])
        require(receipt["schema_version"] == 1, f"Invalid receipt schema: {name}")
        require(
            receipt["report"] == name and receipt["report_sha256"] == digest(content[name]),
            f"Invalid receipt: {name}",
        )
        require(
            receipt["provenance"] == report["provenance"] == binding, f"Invalid provenance: {name}"
        )

    historical = root / "docs/evidence/historical"
    original_manifest = json.loads((historical / "manifest.json").read_bytes())
    require(
        hashes["data/prepared.csv"]
        == original_manifest["private_artifact_sha256"]["data/prepared.csv"],
        "Prepared dataset hash differs",
    )
    require(
        hashes["data/raw/uci_concrete.zip"]
        == original_manifest["private_artifact_sha256"]["data/raw/uci_concrete.zip"],
        "Source ZIP hash differs",
    )
    require(
        content["split_manifest.json"] == (historical / "reports/split_manifest.json").read_bytes(),
        "Frozen split differs",
    )
    old = json.loads((historical / "reports/holdout_metrics.json").read_bytes())
    new = json.loads(content["holdout_metrics.json"])
    for key in ("group_holdout", "selected_family_holdout_ablation", "random_reference"):
        require(old[key] == new[key], f"Historical metric comparison differs: {key}")
    print(f"D1 reproduction evidence: {len(REPORTS)} reports, receipts and metric parity PASS")


if __name__ == "__main__":
    try:
        verify_reproduction()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Reproduction evidence verification failed: {exc}") from exc
