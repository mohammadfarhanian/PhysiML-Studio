"""Bind newly generated reports to the trusted local training manifest.

Checksums detect accidental corruption, not an attacker controlling the manifest.
A report without its receipt is incomplete and is never accepted as evidence.
"""

import json
from pathlib import Path

from physiml.artifacts import (
    HISTORICAL_MANIFEST,
    MODEL_PATH,
    RUN_MANIFEST,
    ArtifactError,
    read_manifest,
    read_verified_bytes,
    run_hashes,
    sha256_bytes,
)
from physiml.experiment import require_fresh_outputs

BOUND_REPORTS = frozenset({"holdout_metrics.json", "http_smoke.json", "http_live.json"})


def receipt_name(name: str) -> str:
    if name not in BOUND_REPORTS:
        raise ArtifactError("Unsupported bound report")
    return f"reports/{name}.receipt.json"


def training_binding(root: Path, model_sha256: str) -> dict:
    hashes = run_hashes(root)
    if hashes[MODEL_PATH] != model_sha256:
        raise ArtifactError("Report model does not match training provenance")
    path = root / RUN_MANIFEST
    if not path.is_file():
        raise ArtifactError("New evaluations require a local training manifest")
    return {
        "model_sha256": model_sha256,
        "split_manifest_sha256": hashes["reports/split_manifest.json"],
        "training_manifest_sha256": sha256_bytes(path.read_bytes()),
    }


def write_bound_report(root: Path, name: str, data: dict, model_sha256: str) -> None:
    receipt_path = root / receipt_name(name)
    path = root / "reports" / name
    require_fresh_outputs(root, (f"reports/{name}", receipt_name(name)))
    binding = training_binding(root, model_sha256)
    if "provenance" in data and data["provenance"] != binding:
        raise ArtifactError("Report provenance mismatch")
    content = (
        json.dumps({**data, "provenance": binding}, indent=2, allow_nan=False) + "\n"
    ).encode()
    receipt = {
        "schema_version": 1,
        "report": name,
        "report_sha256": sha256_bytes(content),
        "provenance": binding,
    }
    receipt_bytes = (json.dumps(receipt, indent=2, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(content)
    with receipt_path.open("xb") as stream:
        stream.write(receipt_bytes)


def verified_local_report(root: Path, name: str, model_sha256: str) -> bytes:
    receipt_path = root / receipt_name(name)
    if (root / RUN_MANIFEST).is_file():
        binding = training_binding(root, model_sha256)
        receipt = read_manifest(receipt_path)
        if receipt.get("report") != name or receipt.get("provenance") != binding:
            raise ArtifactError("Report receipt provenance mismatch")
        content = read_verified_bytes(root / "reports" / name, receipt.get("report_sha256"))
        data = json.loads(content)
        if not isinstance(data, dict) or data.get("provenance") != binding:
            raise ArtifactError("Report provenance mismatch")
        return content
    # Historical active reports must match the retrospectively recorded bytes.
    if (root / RUN_MANIFEST).exists() or (root / RUN_MANIFEST).is_symlink():
        raise ArtifactError("Invalid local training manifest")
    if run_hashes(root)[MODEL_PATH] != model_sha256:
        raise ArtifactError("Historical model checksum mismatch")
    manifest = read_manifest(root / HISTORICAL_MANIFEST)
    return read_verified_bytes(root / "reports" / name, manifest["historical_report_sha256"][name])
