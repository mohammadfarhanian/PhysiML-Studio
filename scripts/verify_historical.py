"""Verify recovered historical evidence without changing it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPORT_NAMES = frozenset(
    {
        "acceptance.md",
        "ablation.csv",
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
        "source_ledger.json",
        "source_ledger.md",
        "split_manifest.json",
    }
)

PRIVATE_ARTIFACTS = frozenset(
    {
        "data/raw/uci_concrete.zip",
        "data/prepared.csv",
        "models/strength.joblib",
    }
)


def verify_files(
    root: Path,
    hashes: dict,
    expected_names: frozenset[str],
) -> int:
    if not isinstance(hashes, dict):
        raise ValueError("Invalid checksum mapping")

    if set(hashes) != expected_names:
        raise ValueError("Unexpected checksum manifest entries")

    for name in sorted(expected_names):
        expected = hashes[name]

        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
        ):
            raise ValueError(f"Invalid expected SHA-256: {name}")

        path = root / name

        if not path.is_file():
            raise ValueError(f"Missing evidence: {name}")

        actual = hashlib.sha256(path.read_bytes()).hexdigest()

        if actual != expected:
            raise ValueError(f"Evidence checksum mismatch: {name}")

        print(f"PASS: {name}")

    return len(expected_names)


def verify_historical(
    root: Path = ROOT,
    *,
    check_local: bool = False,
) -> None:
    evidence = root / "docs/evidence/historical"
    manifest = json.loads((evidence / "manifest.json").read_text(encoding="utf-8"))

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported historical manifest schema")

    if manifest["experiment_id"] != "physiml-uci-historical-2026-11-22":
        raise ValueError("Unexpected historical experiment identity")

    if manifest["audited_source_revision"] != ("d541bc5c5a3cfff4089f66df6667a6a41434fce7"):
        raise ValueError("Unexpected audited source revision")

    count = verify_files(
        evidence / "reports",
        manifest["historical_report_sha256"],
        REPORT_NAMES,
    )

    print(f"Historical reports verified: {count}")

    if check_local:
        count = verify_files(
            root,
            manifest["private_artifact_sha256"],
            PRIVATE_ARTIFACTS,
        )

        print(f"Private historical artifacts verified: {count}")

    print("HISTORICAL EVIDENCE INTEGRITY: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--check-local",
        action="store_true",
        help="Also verify the ignored local dataset and model files",
    )

    args = parser.parse_args()

    try:
        verify_historical(check_local=args.check_local)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Historical verification failed: {exc}") from exc


if __name__ == "__main__":
    main()
