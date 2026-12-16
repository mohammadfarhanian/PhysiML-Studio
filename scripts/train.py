"""CV model selection on fit groups only; separate untouched calibration groups."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from physiml.artifacts import record_training_manifest
from physiml.data import assert_split_disjoint, formulation_keys, load_prepared, store_json
from physiml.experiment import (
    EVALUATION_OUTPUTS,
    SERVING_OUTPUTS,
    TRAINING_OUTPUTS,
    require_fresh_outputs,
)
from physiml.features import TARGET, features
from physiml.modeling import compare_models, estimator, folds_for
from physiml.uncertainty import applicability, group_max_quantile, interval_metrics, train_bounds


def main() -> None:
    root = Path.cwd()
    require_fresh_outputs(
        root,
        TRAINING_OUTPUTS + EVALUATION_OUTPUTS + SERVING_OUTPUTS,
    )
    frame = load_prepared()
    manifest = json.loads((root / "reports/split_manifest.json").read_text())
    split = manifest["indices"]
    assert_split_disjoint(frame, split)
    fit, calibration = (
        frame.iloc[split[part]].reset_index(drop=True) for part in ("fit", "calibration")
    )
    group = formulation_keys(fit)
    outcome = fit[TARGET].to_numpy(dtype=float)
    rows, chosen = compare_models(fit, outcome, group)
    name, augmented = chosen["model"], chosen["augmented"]
    model = estimator(name)
    model.fit(features(fit, augmented=augmented), outcome)
    cal_pred = model.predict(features(calibration, augmented=augmented))
    cal_groups = formulation_keys(calibration)
    q, n_groups = group_max_quantile(
        calibration[TARGET].to_numpy(), cal_pred, cal_groups, alpha=0.10
    )
    bounds = train_bounds(fit)
    ad = applicability(calibration, bounds)
    payload = {
        "model": model,
        "augmented": augmented,
        "q_mpa": q,
        "bounds": bounds,
        "version": "0.1.0",
        "metadata": {
            "chosen_model": name,
            "chosen_augmented": augmented,
            "source_workbook_sha256": manifest["source_workbook_sha256"],
            "fit_groups": int(group.nunique()),
            "calibration_groups": n_groups,
            "calibration_method": "group maximum absolute residual; finite-sample 90% quantile",
            "train_seed": manifest["seed"],
            "unit_spec": "kg/m^3, days -> MPa",
        },
    }
    (root / "models").mkdir(exist_ok=True)
    joblib.dump(payload, root / "models/strength.joblib")
    store_json(
        root / "reports/dev_metrics.json",
        {
            "selection_metric": "lowest mean five-fold GroupKFold MAE on fit groups",
            "best": {key: val for key, val in chosen.items() if key != "fold_metrics"},
            "candidates": rows,
            "fit_rows": len(fit),
            "fit_groups": int(group.nunique()),
            "holdout_used_for_selection": False,
            "calibration_used_for_selection": False,
        },
    )
    pairs = []
    for model_name in ("ridge", "forest", "catboost"):
        raw = next(r for r in rows if r["model"] == model_name and not r["augmented"])
        aug = next(r for r in rows if r["model"] == model_name and r["augmented"])
        pairs.append(
            {
                "model": model_name,
                "raw_cv_mae_mpa": raw["cv_mean_mae_mpa"],
                "augmented_cv_mae_mpa": aug["cv_mean_mae_mpa"],
                "augmented_minus_raw_cv_mae_mpa": aug["cv_mean_mae_mpa"] - raw["cv_mean_mae_mpa"],
            }
        )
    pd.DataFrame(pairs).to_csv(root / "reports/ablation.csv", index=False)
    store_json(
        root / "reports/interval_report.json",
        {
            "alpha": 0.1,
            "nominal_level": 0.9,
            "calibration_method": payload["metadata"]["calibration_method"],
            "quantile_mpa": q,
            "calibration_groups": n_groups,
            "calibration_apparent_coverage_not_an_independent_evaluation": interval_metrics(
                calibration[TARGET].to_numpy(), cal_pred, q, cal_groups
            ),
            "limitation": "Requires exchangeable formulation groups; not guaranteed under mixture or age shift.",
        },
    )
    store_json(
        root / "reports/applicability.json",
        {
            "policy": "Warning when any input or computed ratio is outside fit-only min/max; invalid inputs refused",
            "training_only_bounds": bounds,
            "calibration_warning_fraction": float(
                np.mean([item["status"] == "warning" for item in ad])
            ),
            "not_a_structural_safety_rule": True,
        },
    )
    # Interpretation on a grouped development validation fold, never calibration/test.
    tr, val = folds_for(group)[0]
    x = features(fit, augmented=augmented)
    debug_model = estimator(name)
    debug_model.fit(x.iloc[tr], outcome[tr])
    importance = permutation_importance(
        debug_model,
        x.iloc[val],
        outcome[val],
        n_repeats=3,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    chart = pd.DataFrame({"feature": x.columns, "mae_increase_mpa": importance.importances_mean})
    chart = chart.sort_values("mae_increase_mpa", ascending=False)
    chart.to_csv(root / "reports/feature_importance.csv", index=False)
    try:
        import plotly.express as px

        fig = px.bar(
            chart.head(12).sort_values("mae_increase_mpa"),
            x="mae_increase_mpa",
            y="feature",
            orientation="h",
            title="One development fold: permutation MAE change (correlated features)",
        )
        fig.write_html(root / "reports/feature_importance.html", include_plotlyjs="cdn")
    except ImportError:
        pass
    record_training_manifest(root, payload["metadata"])
    print("Local training provenance manifest created")
    print(f"Selected {name} (augmented={augmented}), fit groups={group.nunique()}; ")
    print(
        f"Calibration groups={n_groups}, interval half-width={q:.3f} MPa (empirical, research only)"
    )
    print("Holdout untouched; next: uv run python scripts/evaluate.py --split holdout")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError as exc:
        raise SystemExit(str(exc)) from exc
