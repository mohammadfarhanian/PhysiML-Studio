"""Executed mathematical and refusal fixtures; no physical strength claims."""

from pathlib import Path

import pandas as pd

from physiml.data import store_json
from physiml.features import InputError, features


def main() -> None:
    sample = {
        "cement_kg_m3": 300.0,
        "slag_kg_m3": 100.0,
        "fly_ash_kg_m3": 0.0,
        "water_kg_m3": 200.0,
        "superplasticizer_kg_m3": 5.0,
        "coarse_aggregate_kg_m3": 1000.0,
        "fine_aggregate_kg_m3": 800.0,
        "age_days": 28.0,
    }
    computed = features(pd.DataFrame([sample]), augmented=True).iloc[0]
    expected = {"binder_kg_m3": 400.0, "water_binder_ratio": 0.5, "aggregate_binder_ratio": 4.5}
    for name, value in expected.items():
        assert abs(float(computed[name]) - value) < 1e-12
    refusals = {}
    for key, variant in {
        "zero_binder": {**sample, "cement_kg_m3": 0.0, "slag_kg_m3": 0.0},
        "negative_ingredient": {**sample, "water_kg_m3": -1.0},
        "invalid_age": {**sample, "age_days": 0.0},
        "nonfinite": {**sample, "water_kg_m3": float("inf")},
    }.items():
        try:
            features(pd.DataFrame([variant]), augmented=True)
        except InputError:
            refusals[key] = "REJECTED"
        else:
            raise AssertionError(f"Expected rejection: {key}")
    store_json(
        Path("reports/feature_checks.json"),
        {
            "category": "hand-computed synthetic mathematical fixture, not measured UCI metrics",
            "expected": expected,
            "actual": {k: float(computed[k]) for k in expected},
            "refusals": refusals,
            "status": "PASSED",
        },
    )
    print("Feature checks: manual ratios match, 4 invalid fixtures rejected")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
