import numpy as np
import pandas as pd
import pytest

from physiml.features import InputError, features, validate_inputs

VALID = {"cement_kg_m3": 300.0, "slag_kg_m3": 100.0, "fly_ash_kg_m3": 0.0,
         "water_kg_m3": 200.0, "superplasticizer_kg_m3": 5.0,
         "coarse_aggregate_kg_m3": 1000.0, "fine_aggregate_kg_m3": 800.0,
         "age_days": 28.0}


def test_hand_computed_ratios():
    result = features(pd.DataFrame([VALID]), augmented=True).iloc[0]
    assert result["binder_kg_m3"] == 400.0
    assert result["water_binder_ratio"] == pytest.approx(0.5)
    assert result["aggregate_binder_ratio"] == pytest.approx(4.5)


@pytest.mark.parametrize("field,value", [("age_days", 0.0), ("water_kg_m3", -1),
                                           ("cement_kg_m3", np.inf), ("water_kg_m3", np.nan),
                                           ("age_days", -10)])
def test_invalid_values_rejected(field, value):
    with pytest.raises(InputError):
        validate_inputs(pd.DataFrame([{**VALID, field: value}]))


def test_zero_binder_rejected():
    invalid = {**VALID, "cement_kg_m3": 0, "slag_kg_m3": 0, "fly_ash_kg_m3": 0}
    with pytest.raises(InputError, match="Binder"):
        features(pd.DataFrame([invalid]), augmented=True)


def test_missing_field_rejected():
    with pytest.raises(InputError, match="Missing"):
        validate_inputs(pd.DataFrame([{k: v for k, v in VALID.items() if k != "age_days"}]))
