"""Create a new candidate evidence snapshot without overwriting history."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

REQUIRED = (
    "feature_checks.json",
    "source_ledger.md",
    "source_ledger.json",
    "data_audit.json",
    "group_audit.json",
    "split_manifest.json",
    "dev_metrics.json",
    "ablation.csv",
    "interval_report.json",
    "applicability.json",
    "holdout_metrics.json",
    "feature_importance.csv",
    "http_smoke.json",
    "http_live.json",
    "acceptance.md",
)


def snapshot(root: Path, name: str) -> Path:
    """Copy reports into a new, explicitly named review directory."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid snapshot name")

    evidence = root / "docs/evidence"
    parent = evidence / "local-runs"
    destination = parent / name

    if evidence.is_symlink() or parent.is_symlink():
        raise ValueError("Snapshot directories cannot be symlinks")

    reports = root / "reports"
    required = REQUIRED
    if (reports / "model_manifest.json").exists():
        required += (
            "model_manifest.json",
            "holdout_metrics.json.receipt.json",
            "http_smoke.json.receipt.json",
            "http_live.json.receipt.json",
        )

    missing = [name for name in required if not (reports / name).is_file()]

    if missing:
        raise FileNotFoundError("Cannot snapshot missing evidence: " + ", ".join(missing))

    # Read all source files before creating the destination.
    contents = {name: (reports / name).read_bytes() for name in required}

    destination.mkdir(parents=True, exist_ok=False)

    for name, data in contents.items():
        with (destination / name).open("xb") as stream:
            stream.write(data)

    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    try:
        destination = snapshot(Path.cwd(), args.name)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Candidate evidence copied to {destination}")
    print("Requires integrity and publication review before commit.")


if __name__ == "__main__":
    main()
