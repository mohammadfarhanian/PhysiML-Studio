import numpy as np
from test_groups import synthetic

from physiml.data import formulation_keys
from physiml.features import features
from physiml.modeling import folds_for, regression_metrics


def test_group_fold_disjointness():
    df = synthetic()
    groups = formulation_keys(df)
    for fit, val in folds_for(groups):
        assert not (set(groups.iloc[fit]) & set(groups.iloc[val]))


def test_ratio_features_keep_original_columns():
    frame = synthetic().head(2)
    assert list(features(frame, augmented=True).columns[:8]) == list(
        features(frame, augmented=False).columns
    )


def test_metrics_are_zero_for_perfect_fit():
    vals = np.array([2.0, 5.0, 10.0])
    metrics = regression_metrics(vals, vals)
    assert metrics["mae_mpa"] == metrics["rmse_mpa"] == 0
