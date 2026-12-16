"""Genuine in-process HTTP request/response evidence, against a real trained artifact."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from physiml.api import app
from physiml.artifacts import verify_experiment_files
from physiml.experiment import require_fresh_outputs
from physiml.predictor import StrengthPredictor
from physiml.receipts import receipt_name, training_binding, write_bound_report


def main() -> None:
    root = Path.cwd()
    require_fresh_outputs(root, ("reports/http_smoke.json", receipt_name("http_smoke.json")))
    expected = verify_experiment_files(root)
    training_binding(root, expected)
    predictor = StrengthPredictor.load(root / "models/strength.joblib", expected_sha256=expected)
    if not Path("models/strength.joblib").exists():
        raise SystemExit("Train real UCI model before HTTP smoke check")
    client = TestClient(app)
    mix = json.loads(Path("tests/fixtures/valid_mix.json").read_text())
    ok = client.post("/predict", json=mix)
    bad = dict(mix)
    for field in ("cement_kg_m3", "slag_kg_m3", "fly_ash_kg_m3"):
        bad[field] = 0.0
    invalid = client.post("/predict", json=bad)
    health = client.get("/health")
    report = {
        "request_fixture": mix,
        "health_status": health.status_code,
        "health": health.json(),
        "valid_status": ok.status_code,
        "valid_response": ok.json(),
        "binder_zero_status": invalid.status_code,
        "binder_zero_response": invalid.json(),
        "transport": "FastAPI TestClient ASGI HTTP; no actual listening TCP socket",
    }
    assert (health.status_code, ok.status_code, invalid.status_code) == (200, 200, 422)
    assert health.json()["model_ready"] is True
    if ok.json() != predictor.predict(mix):
        raise RuntimeError("HTTP response does not match verified experiment model")
    write_bound_report(root, "http_smoke.json", report, expected)
    print("HTTP in-process /health, valid /predict, invalid binder /predict: PASS")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
