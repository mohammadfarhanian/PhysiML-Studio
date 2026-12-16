"""Verify the real local TCP API, with diagnostic errors for non-JSON responses."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path

from physiml.artifacts import verify_experiment_files
from physiml.experiment import require_fresh_outputs
from physiml.predictor import StrengthPredictor
from physiml.receipts import receipt_name, training_binding, write_bound_report


def server_port() -> int:
    """Use the isolated port set by verify_http.sh; 8767 supports manual runs."""
    port = int(os.environ.get("PHYSIML_HTTP_PORT", "8767"))
    if not 1 <= port <= 65535:
        raise ValueError("PHYSIML_HTTP_PORT must be between 1 and 65535")
    return port


def get_response(path: str, payload: dict | None = None) -> tuple[int, dict]:
    """Use a direct loopback socket, never an HTTP proxy."""
    port = server_port()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST" if data is not None else "GET", path, body=data, headers=headers)
        response = conn.getresponse()
        code = response.status
        content_type = response.getheader("Content-Type", "unknown")
        body = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(
            f"Could not reach local PhysiML HTTP server on port {port} for {path}: {exc}"
        ) from exc
    finally:
        conn.close()

    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeDecodeError) as exc:
        excerpt = body[:250].decode("utf-8", errors="replace")
        raise RuntimeError(
            f"{path}: HTTP {code} returned a non-JSON response "
            f"(Content-Type: {content_type}; body: {excerpt!r}). "
            "Check reports/uvicorn.log and whether another service owns the port."
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{path}: HTTP {code} returned JSON that is not an object")
    return code, parsed


def main() -> None:
    root = Path.cwd()
    require_fresh_outputs(root, ("reports/http_live.json", receipt_name("http_live.json")))
    expected = verify_experiment_files(root)
    training_binding(root, expected)
    predictor = StrengthPredictor.load(root / "models/strength.joblib", expected_sha256=expected)
    fixture = json.loads(Path("tests/fixtures/valid_mix.json").read_text())
    health_code, health = get_response("/health")
    valid_code, valid = get_response("/predict", fixture)
    invalid = dict(fixture)
    invalid.update(cement_kg_m3=0.0, slag_kg_m3=0.0, fly_ash_kg_m3=0.0)
    reject_code, rejected = get_response("/predict", invalid)
    if (health_code, valid_code, reject_code) != (200, 200, 422):
        raise RuntimeError(
            "Unexpected PhysiML HTTP statuses: "
            f"health={health_code} {health!r}; "
            f"valid={valid_code} {valid!r}; "
            f"zero-binder={reject_code} {rejected!r}"
        )
    if health.get("model_ready") is not True or valid.get("predicted_strength_mpa") is None:
        raise RuntimeError(f"Unexpected API response: health={health!r}, valid={valid!r}")
    report = {
        "transport": "Actual localhost TCP HTTP; isolated port",
        "port": server_port(),
        "health_status": health_code,
        "valid_status": valid_code,
        "invalid_binder_status": reject_code,
        "health": health,
        "valid_response": valid,
        "invalid_binder_response": rejected,
    }
    if valid != predictor.predict(fixture):
        raise RuntimeError("TCP response does not match verified experiment model")
    write_bound_report(root, "http_live.json", report, expected)
    print("Actual localhost TCP: /health=200, valid /predict=200, zero binder=422")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
