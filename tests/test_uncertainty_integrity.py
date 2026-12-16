import numpy as np
import pandas as pd
import pytest
from test_features import VALID

from physiml.uncertainty import applicability, group_max_quantile, interval_metrics, train_bounds


@pytest.mark.parametrize(
    "y,p,groups",
    [
        ([], [], []),
        ([1, 2], [1], ["a", "b"]),
        ([[1], [2]], [[1], [2]], ["a", "b"]),
        ([1, 2], [1, 2], ["a"]),
        ([1, 2], [1, 2], ["a", None]),
        ([1, 2], [1, 2], ["a", np.nan]),
        ([1, 2], [1, 2], ["a", pd.NA]),
        ([1, 2], [1, 2], ["a", " "]),
        ([1, 2], [1, 2], ["a", ["b"]]),
        ([1, 2], [1, 2], "ab"),
        ([1, np.inf], [1, 2], ["a", "b"]),
        ([1e308, 1], [-1e308, 1], ["a", "b"]),
        (["1", "2"], [1, 2], ["a", "b"]),
        ([True, False], [1, 2], ["a", "b"]),
    ],
)
def test_invalid_residual_contract(y, p, groups):
    with pytest.raises(ValueError):
        group_max_quantile(y, p, groups, alpha=0.5)
    with pytest.raises(ValueError):
        interval_metrics(y, p, 1.0, groups)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, np.nan, np.inf, True, "0.1"])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        group_max_quantile([1, 2], [1, 2], ["a", "b"], alpha)


@pytest.mark.parametrize("q", [-1, np.nan, np.inf, True, "1", 1e308])
def test_invalid_half_width(q):
    with pytest.raises(ValueError):
        interval_metrics([1, 2], [1, 2], q, ["a", "b"])


def test_integer_residuals_do_not_overflow():
    actual = np.array([np.iinfo(np.int64).max], dtype=np.int64)
    pred = np.array([-1], dtype=np.int64)
    assert interval_metrics(actual, pred, 1, [1])["row_coverage"] == 0


def test_zero_width_and_inclusive_boundary():
    result = interval_metrics([1, 2], [1, 3], 0, ["a", "a"])
    assert result["row_coverage"] == 0.5
    assert result["group_all_ages_coverage"] == 0
    assert interval_metrics([1], [2], 1, ["a"])["row_coverage"] == 1


@pytest.mark.parametrize("change", [None, (2, 1), (0, np.inf), (False, 1)])
def test_invalid_applicability_bounds(change):
    frame = pd.DataFrame([VALID])
    bounds = train_bounds(frame)
    if change is None:
        del bounds["age_days"]
    else:
        bounds["age_days"] = change
    with pytest.raises(ValueError):
        applicability(frame, bounds)


def test_empty_fit_bounds_refused():
    with pytest.raises(ValueError):
        train_bounds(pd.DataFrame(columns=VALID.keys()))
