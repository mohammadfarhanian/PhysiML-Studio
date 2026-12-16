"""Synthetic metadata for test-only estimators, not measured UCI results."""


def fixture_metadata(augmented: bool) -> dict:
    return {
        "chosen_model": "mean",
        "chosen_augmented": augmented,
        "source_workbook_sha256": "a" * 64,
        "fit_groups": 2,
        "calibration_groups": 10,
        "calibration_method": "group maximum absolute residual; finite-sample 90% quantile",
        "train_seed": 42,
        "unit_spec": "kg/m^3, days -> MPa",
    }
