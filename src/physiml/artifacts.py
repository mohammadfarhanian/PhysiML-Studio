"""Trusted artifact checksums and local experiment provenance."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

MODEL_PATH = "models/strength.joblib"
RUN_MANIFEST = "reports/model_manifest.json"
HISTORICAL_MANIFEST = "docs/evidence/historical/manifest.json"

RUN_FILES = (
    "data/raw/uci_concrete.zip",
    "data/prepared.csv",
    "reports/source_ledger.md",
    "reports/source_ledger.json",
    "reports/data_audit.json",
    "reports/group_audit.json",
    "reports/split_manifest.json",
    "reports/dev_metrics.json",
    "reports/ablation.csv",
    "reports/interval_report.json",
    "reports/applicability.json",
    "reports/feature_importance.csv",
    MODEL_PATH,
)


class ArtifactError(ValueError):
    """Missing, inconsistent or invalid trusted artifact."""


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def validate_digest(expected: str | None) -> str:
    if (
        not isinstance(expected, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected) is None
    ):
        raise ArtifactError(
            "A trusted SHA-256 checksum is required"
        )

    return expected


def read_verified_bytes(
    path: Path,
    expected_sha256: str | None,
) -> bytes:
    expected = validate_digest(expected_sha256)

    try:
        content = path.read_bytes()
    except OSError as exc:
        raise ArtifactError("Artifact is unavailable") from exc

    if sha256_bytes(content) != expected:
        raise ArtifactError("Artifact checksum mismatch")

    return content


def read_manifest(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactError(
            "Trusted manifest is missing or invalid"
        ) from exc

    if not isinstance(data, dict):
        raise ArtifactError("Invalid manifest object")

    if type(data.get("schema_version")) is not int:
        raise ArtifactError("Invalid manifest schema")

    if data["schema_version"] != 1:
        raise ArtifactError("Unsupported manifest schema")

    return data


def run_hashes(root: Path) -> dict[str, str]:
    """Resolve the current experiment's trusted expected checksums."""
    active_path = root / RUN_MANIFEST

    if active_path.exists() or active_path.is_symlink():
        manifest = read_manifest(active_path)

        if manifest.get("kind") != "local_training_run":
            raise ArtifactError("Invalid local experiment manifest")

        hashes = manifest.get("files_sha256")

    else:
        manifest = read_manifest(root / HISTORICAL_MANIFEST)

        if manifest.get("experiment_id") != (
            "physiml-uci-historical-2026-11-22"
        ):
            raise ArtifactError(
                "Invalid historical experiment identity"
            )

        private = manifest.get("private_artifact_sha256")
        reports = manifest.get("historical_report_sha256")

        if not isinstance(private, dict) or not isinstance(reports, dict):
            raise ArtifactError("Incomplete historical manifest")

        available = {
            **private,
            **{
                f"reports/{name}": digest
                for name, digest in reports.items()
            },
        }

        hashes = {
            name: available.get(name)
            for name in RUN_FILES
        }

    if not isinstance(hashes, dict):
        raise ArtifactError("Missing experiment checksum mapping")

    if set(hashes) != set(RUN_FILES):
        raise ArtifactError("Incomplete experiment checksum mapping")

    return {
        name: validate_digest(digest)
        for name, digest in hashes.items()
    }


def expected_model_sha256(
    path: Path,
    *,
    root: Path,
    explicit: str | None = None,
) -> str:
    """Custom model locations require an operator-provided digest."""
    if explicit is not None:
        return validate_digest(explicit)

    if path.resolve() != (root / MODEL_PATH).resolve():
        raise ArtifactError(
            "Custom model paths require a trusted checksum"
        )

    return run_hashes(root)[MODEL_PATH]


def verify_experiment_files(root: Path) -> str:
    """Verify matching dataset, model and training reports."""
    hashes = run_hashes(root)

    for name in RUN_FILES:
        try:
            read_verified_bytes(root / name, hashes[name])
        except ArtifactError as exc:
            raise ArtifactError(
                f"Experiment integrity failure: {name}"
            ) from exc

    return hashes[MODEL_PATH]


def record_training_manifest(
    root: Path,
    metadata: dict,
) -> None:
    """Record provenance for a newly completed, owner-run training."""
    hashes = {
        name: sha256_bytes((root / name).read_bytes())
        for name in RUN_FILES
    }

    manifest = {
        "schema_version": 1,
        "kind": "local_training_run",
        "metadata": metadata,
        "runtime": {
            "python": sys.version.split()[0],
            **{
                name: version(name)
                for name in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "catboost",
                    "joblib",
                )
            },
        },
        "files_sha256": hashes,
    }

    # Never overwrite an existing experiment manifest.
    with (root / RUN_MANIFEST).open(
        "x", encoding="utf-8"
    ) as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
