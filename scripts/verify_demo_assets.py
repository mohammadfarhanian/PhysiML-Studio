"""Verify original owner-supplied demo PNGs against their recorded checksums."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "01_valid_prediction.png",
    "02_applicability_warning.png",
    "03_model_comparison.png",
}


def main() -> None:
    directory = ROOT / "docs/images"
    manifest = json.loads((directory / "manifest.json").read_bytes())
    historical = json.loads((ROOT / "docs/evidence/historical/manifest.json").read_bytes())
    expected_model = historical["private_artifact_sha256"]["models/strength.joblib"]
    if manifest["schema_version"] != 1 or manifest["historical_model_sha256"] != expected_model:
        raise ValueError("Invalid screenshot provenance")
    if set(manifest["files_sha256"]) != NAMES:
        raise ValueError("Unexpected screenshot manifest entries")
    if {path.name for path in directory.iterdir()} != NAMES | {"manifest.json"}:
        raise ValueError("Unexpected screenshot directory contents")
    for name in sorted(NAMES):
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid screenshot file: {name}")
        content = path.read_bytes()
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG header: {name}")
        if hashlib.sha256(content).hexdigest() != manifest["files_sha256"][name]:
            raise ValueError(f"Screenshot checksum mismatch: {name}")
    print("PASS: three authentic owner-supplied demo screenshots match their manifest")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Demo assets verification failed: {exc}") from exc
