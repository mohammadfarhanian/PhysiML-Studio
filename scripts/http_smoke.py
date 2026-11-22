"""Genuine in-process HTTP request/response evidence, against a real trained artifact."""
from pathlib import Path
import json

from fastapi.testclient import TestClient
from physiml.api import app
from physiml.data import store_json


def main() -> None:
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
    report = {"request_fixture": mix, "health_status": health.status_code,
              "health": health.json(), "valid_status": ok.status_code,
              "valid_response": ok.json(), "binder_zero_status": invalid.status_code,
              "binder_zero_response": invalid.json(),
              "transport": "FastAPI TestClient ASGI HTTP; no actual listening TCP socket"}
    store_json(Path("reports/http_smoke.json"), report)
    assert (health.status_code, ok.status_code, invalid.status_code) == (200, 200, 422)
    assert health.json()["model_ready"] is True
    print("HTTP in-process /health, valid /predict, invalid binder /predict: PASS")


if __name__ == "__main__":
    main()
