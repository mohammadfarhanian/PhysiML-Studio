"""Prevent false success when evidence files originate from mismatched runs."""

from copy import deepcopy

import pytest

from scripts.accept import verify_metadata


def evidence():
    digest = "example-source-sha"
    counts = {
        "fit": {"rows": 6, "groups": 2},
        "calibration": {"rows": 3, "groups": 1},
        "holdout": {"rows": 3, "groups": 1},
    }
    payload = {
        "model": None,
        "augmented": True,
        "q_mpa": 5.0,
        "bounds": {"age_days": (7.0, 90.0)},
        "metadata": {
            "source_workbook_sha256": digest,
            "chosen_model": "catboost",
            "chosen_augmented": True,
            "fit_groups": 2,
            "calibration_groups": 1,
        },
    }
    manifest = {"source_workbook_sha256": digest, "counts": counts, "group_overlap": 0}
    source = {"workbook_sha256": digest}
    groups = {"exact_formulation_groups": 4, "split_group_overlap": 0}
    dev = {"best": {"model": "catboost", "augmented": True}, "fit_rows": 6, "fit_groups": 2}
    interval = {"calibration_groups": 1, "quantile_mpa": 5.0}
    applicability = {"training_only_bounds": {"age_days": [7.0, 90.0]}}
    metrics = {"mae_mpa": 4.0, "rmse_mpa": 5.0, "r2": 0.8}
    hold = {
        "source_workbook_sha256": digest,
        "selected_model": "catboost",
        "selected_augmented": True,
        "group_holdout": {
            **metrics,
            "test_groups": 1,
            "test_rows": 3,
            "fit_groups": 2,
            "calibration_groups": 1,
            "interval": {"mean_interval_width_mpa": 10.0, "rows": 3, "groups": 1},
        },
        "selected_family_holdout_ablation": {"augmented": metrics},
    }
    return [manifest, source, groups, dev, interval, applicability, hold, payload, counts]


def test_consistent_evidence_passes():
    verify_metadata(*evidence())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e[6].update(source_workbook_sha256="different-source"),
        lambda e: e[6]["group_holdout"].update(test_groups=99),
        lambda e: e[3]["best"].update(model="ridge"),
        lambda e: e[4].update(quantile_mpa=100.0),
        lambda e: e[6]["group_holdout"].update(mae_mpa=900.0),
    ],
)
def test_mixed_run_evidence_rejected(mutate):
    reports = deepcopy(evidence())
    mutate(reports)
    with pytest.raises(ValueError, match="Evidence mismatch"):
        verify_metadata(*reports)
