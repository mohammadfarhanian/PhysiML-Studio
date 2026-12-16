"""One explicitly requested final group-held-out evaluation, plus a separate random reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physiml.artifacts import verify_experiment_files
from physiml.data import (
    assert_split_disjoint,
    formulation_keys,
    load_prepared,
    random_reference_split,
)
from physiml.experiment import (
    EVALUATION_OUTPUTS,
    require_fresh_outputs,
)
from physiml.features import TARGET, features
from physiml.modeling import estimator, regression_metrics
from physiml.predictor import StrengthPredictor
from physiml.receipts import write_bound_report
from physiml.reporting import evaluation_binding
from physiml.uncertainty import applicability, interval_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["holdout"], required=True)
    parser.parse_args()
    output = Path("reports/holdout_metrics.json")
    require_fresh_outputs(Path.cwd(), EVALUATION_OUTPUTS)
    source = load_prepared()
    manifest = json.loads(Path("reports/split_manifest.json").read_text())
    parts = manifest["indices"]
    assert_split_disjoint(source, parts)
    fit = source.iloc[parts["fit"]].reset_index(drop=True)
    test = source.iloc[parts["holdout"]].reset_index(drop=True)
    expected = verify_experiment_files(Path.cwd())
    predictor = StrengthPredictor.load(
        Path("models/strength.joblib"),
        expected_sha256=expected,
    )
    provenance = evaluation_binding(Path.cwd(), expected)
    payload = predictor.payload
    if payload["metadata"]["source_workbook_sha256"] != manifest["source_workbook_sha256"]:
        raise ValueError("Model source hash mismatch; refusing held-out evaluation")
    model_name = payload["metadata"]["chosen_model"]
    augmented = bool(payload["augmented"])
    observed = test[TARGET].to_numpy()
    predicted = payload["model"].predict(features(test, augmented=augmented))
    groups = formulation_keys(test)
    grouped = regression_metrics(observed, predicted)
    interval = interval_metrics(observed, predicted, float(payload["q_mpa"]), groups)
    warnings = applicability(test, payload["bounds"])
    grouped["interval"] = interval
    grouped["applicability_warning_fraction"] = float(
        np.mean([r["status"] == "warning" for r in warnings])
    )
    grouped["test_rows"] = len(test)
    grouped["test_groups"] = int(groups.nunique())
    grouped["fit_groups"] = int(formulation_keys(fit).nunique())
    grouped["calibration_groups"] = payload["metadata"]["calibration_groups"]
    # Evaluate a legal same-family raw/ratio comparison exactly once on locked test.
    ablation = {}
    for flag in (False, True):
        m = payload["model"] if flag == augmented else estimator(model_name)
        if flag != augmented:
            m.fit(features(fit, augmented=flag), fit[TARGET].to_numpy())
        p = m.predict(features(test, augmented=flag))
        ablation["augmented" if flag else "raw"] = regression_metrics(observed, p)
    # Separate reference experiment only; not model selection and NOT the saved deployed model.
    random_fit_idx, random_test_idx = random_reference_split(
        len(source), test_fraction=len(test) / len(source), seed=manifest["seed"]
    )
    ref_model = estimator(model_name)
    ref_model.fit(
        features(source.iloc[random_fit_idx], augmented=augmented),
        source.iloc[random_fit_idx][TARGET].to_numpy(),
    )
    ref_pred = ref_model.predict(features(source.iloc[random_test_idx], augmented=augmented))
    ref_groups_fit = set(formulation_keys(source.iloc[random_fit_idx]))
    ref_groups_test = set(formulation_keys(source.iloc[random_test_idx]))
    reference = {
        **regression_metrics(source.iloc[random_test_idx][TARGET].to_numpy(), ref_pred),
        "rows_test": len(random_test_idx),
        "overlapping_exact_formulation_groups": len(ref_groups_fit & ref_groups_test),
        "note": "Separate random-row reference trained after model selection, not used for selection; "
        "not proof of overall group generalization difference from one split.",
    }
    report = {
        "provenance": provenance,
        "protocol": "Frozen exact formulation-group holdout, no holdout selection/tuning",
        "source_workbook_sha256": manifest["source_workbook_sha256"],
        "selected_model": model_name,
        "selected_augmented": augmented,
        "group_holdout": grouped,
        "selected_family_holdout_ablation": ablation,
        "random_reference": reference,
        "limitations": [
            "Observational 1030-row concrete dataset; formulations outside it may fail",
            "Exact grouping not equivalent to known production batch identity",
            "Group-maximum residual interval requires comparable, exchangeable groups",
            "Training-range flags are descriptive and not a safety standard",
            "Never use predictions for structural certification or mix approval",
        ],
    }
    write_bound_report(Path.cwd(), output.name, report, expected)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
