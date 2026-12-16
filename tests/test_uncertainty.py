import numpy as np
import pandas as pd
import pytest
from test_features import VALID

from physiml.uncertainty import applicability, group_max_quantile, interval_metrics, train_bounds


def test_groupwise_residual_max_and_finite_sample_quantile():
    y = np.array([1.0, 4.0, 3.0, 9.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    pred = np.zeros_like(y)
    # 10 *independent groups*, one group with 2 ages; alpha=.2 => rank ceil(10*.8)=8
    groups = pd.Series(["a", "a", "b", "c", "d", "e", "f", "g", "h", "i"])
    q, n = group_max_quantile(y, pred, groups, alpha=0.2)
    assert n == 9
    assert q == 50.0  # sorted maxima [3,4,9,10,20,30,40,50,60], rank 8


def test_too_few_groups_for_nominal_level_rejected():
    with pytest.raises(ValueError, match="Too few"):
        group_max_quantile(np.array([3.0]), np.array([2.0]), pd.Series(["a"]), alpha=0.1)


def test_applicability_warns_outside_fit_only_limits():
    base = pd.DataFrame([VALID, {**VALID, "age_days": 50.0}])
    bounds = train_bounds(base)
    result = applicability(pd.DataFrame([{**VALID, "age_days": 365.0}]), bounds)[0]
    assert result["status"] == "warning"
    assert "age_days" in result["outside_training_bounds"]
    assert applicability(pd.DataFrame([VALID]), bounds)[0]["status"] == "in_range"


def test_group_coverage_is_all_ages():
    actual = np.array([10, 20, 30])
    pred = np.array([10, 25, 30])
    result = interval_metrics(actual, pred, q=2.0, groups=pd.Series(["a", "a", "b"]))
    assert result["row_coverage"] == pytest.approx(2 / 3)
    assert result["group_all_ages_coverage"] == pytest.approx(1 / 2)
