"""Read-only historical model replay; generate descriptive research figures."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from physiml.artifacts import read_verified_bytes, verify_experiment_files
from physiml.data import formulation_keys, load_prepared, make_split
from physiml.features import TARGET, features
from physiml.modeling import regression_metrics
from physiml.predictor import StrengthPredictor
from physiml.uncertainty import applicability, group_max_quantile, interval_metrics
from scripts.verify_historical import verify_historical

ROOT = Path(__file__).resolve().parents[1]
FIGURES = (
    "01_observed_predicted.png",
    "02_residuals.png",
    "03_grouped_development.png",
    "04_prediction_intervals.png",
    "05_feature_importance.png",
)
BLUE = "#176c8b"
TEAL = "#19836c"
GRAY = "#7b8795"
RED = "#b44b40"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_figures(output: Path) -> None:
    manifest = json.loads((output / "manifest.json").read_bytes())
    historical = json.loads((ROOT / "docs/evidence/historical/manifest.json").read_bytes())
    require(
        manifest["experiment_id"] == historical["experiment_id"], "Experiment identity mismatch"
    )
    require(
        manifest["model_sha256"] == historical["private_artifact_sha256"]["models/strength.joblib"],
        "Model identity mismatch",
    )
    require(
        manifest["source_workbook_sha256"] == historical["dataset"]["workbook_sha256"],
        "Workbook identity mismatch",
    )
    require(
        manifest["report_sha256"] == historical["historical_report_sha256"],
        "Source report identity mismatch",
    )
    require(manifest["generator_sha256"] == digest(Path(__file__)), "Figure generator changed")
    names = set(FIGURES) | {"diagnostics.json"}
    require(set(manifest["files_sha256"]) == names, "Unexpected figure manifest")
    require(
        {p.name for p in output.iterdir()} == names | {"manifest.json"}, "Unexpected figure files"
    )
    for name in sorted(names):
        path = output / name
        require(path.is_file() and not path.is_symlink(), f"Invalid figure file: {name}")
        require(digest(path) == manifest["files_sha256"][name], f"Figure checksum mismatch: {name}")
    print("PASS: five scientific figures and diagnostic summary bound to historical evidence")


def generate(output: Path) -> None:
    verify_historical(ROOT, check_local=True)
    source = ROOT / "docs/evidence/historical"
    manifest = json.loads((source / "manifest.json").read_bytes())
    hashes = manifest["historical_report_sha256"]

    def report(name: str) -> bytes:
        return read_verified_bytes(source / "reports" / name, hashes[name])

    model_hash = verify_experiment_files(ROOT)
    require(
        model_hash == manifest["private_artifact_sha256"]["models/strength.joblib"],
        "Historical model required",
    )
    predictor = StrengthPredictor.load(ROOT / "models/strength.joblib", expected_sha256=model_hash)
    payload = predictor.payload
    frame = load_prepared()
    split = json.loads(report("split_manifest.json"))
    require(make_split(frame, seed=split["seed"]) == split["indices"], "Frozen split differs")
    hold = frame.iloc[split["indices"]["holdout"]].reset_index(drop=True)
    cal = frame.iloc[split["indices"]["calibration"]].reset_index(drop=True)
    model = payload["model"]
    y = hold[TARGET].to_numpy(dtype=float)
    p = np.asarray(model.predict(features(hold, augmented=payload["augmented"])), dtype=float)
    q, n_cal = group_max_quantile(
        cal[TARGET].to_numpy(),
        model.predict(features(cal, augmented=payload["augmented"])),
        formulation_keys(cal),
    )
    np.testing.assert_allclose(q, payload["q_mpa"], rtol=1e-10, atol=1e-10)
    require(n_cal == 86, "Calibration count mismatch")
    expected = json.loads(report("holdout_metrics.json"))["group_holdout"]
    metrics = regression_metrics(y, p)
    coverage = interval_metrics(y, p, q, formulation_keys(hold))
    for k, v in metrics.items():
        np.testing.assert_allclose(v, expected[k], rtol=1e-10, atol=1e-10)
    for k, v in coverage.items():
        np.testing.assert_allclose(v, expected["interval"][k], rtol=1e-10, atol=1e-10)
    flags = applicability(hold, payload["bounds"])
    np.testing.assert_allclose(
        np.mean([f["status"] == "warning" for f in flags]),
        expected["applicability_warning_fraction"],
        rtol=1e-10,
        atol=1e-10,
    )
    dev = json.loads(report("dev_metrics.json"))
    candidates = dev["candidates"]
    mean = next(c["cv_mean_mae_mpa"] for c in candidates if c["model"] == "mean")
    best = dev["best"]["cv_mean_mae_mpa"]
    importance = pd.read_csv(io.BytesIO(report("feature_importance.csv")))
    residual = p - y
    covered = np.abs(residual) <= q
    age = hold["age_days"].to_numpy(dtype=float)

    def summarize(mask: np.ndarray) -> dict:
        return {
            "rows": int(mask.sum()),
            "mean_signed_error_mpa": float(residual[mask].mean()) if mask.any() else None,
            "mae_mpa": float(np.abs(residual[mask]).mean()) if mask.any() else None,
        }

    diagnostics = {
        "scope": "Descriptive replay of already-viewed historical holdout; no fitting or tuning",
        "signed_error_definition": "prediction minus observation (positive = overprediction)",
        "overall": summarize(np.ones(len(y), dtype=bool)),
        "age_bins_days": {
            "1_to_7": summarize(age <= 7),
            "over_7_to_28": summarize((age > 7) & (age <= 28)),
            "over_28": summarize(age > 28),
        },
        "observed_strength_bins_mpa": {
            "below_20": summarize(y < 20),
            "20_to_below_40": summarize((y >= 20) & (y < 40)),
            "40_and_above": summarize(y >= 40),
        },
        "mean_baseline_cv_mae_mpa": mean,
        "selected_cv_mae_mpa": best,
        "selected_beats_mean": best < mean,
        "holdout": expected,
        "uncovered_rows": int((~covered).sum()),
        "interval_order": "All holdout rows sorted by predicted strength, stable sort ties in frozen split order",
    }
    output.mkdir(parents=True, exist_ok=False)
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    def save(fig, name: str, note: str) -> None:
        fig.text(0.06, 0.025, note, fontsize=9, color="#43505a", wrap=True)
        fig.tight_layout(rect=(0.03, 0.09, 0.98, 0.97))
        fig.savefig(output / name, dpi=170, metadata={"Software": "PhysiML Studio / Matplotlib"})
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 6.5))
    ax.scatter(y, p, s=27, color=BLUE, alpha=0.72, edgecolors="none")
    low, high = min(y.min(), p.min()), max(y.max(), p.max())
    ax.plot([low, high], [low, high], "--", color=GRAY, label="Identity (perfect prediction)")
    ax.set(
        xlabel="Observed compressive strength (MPa)",
        ylabel="Predicted compressive strength (MPa)",
        title="Historical group-held-out predictions",
    )
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    ax.text(
        0.04,
        0.96,
        f"MAE {metrics['mae_mpa']:.3f} MPa\nRMSE {metrics['rmse_mpa']:.3f} MPa\nR² {metrics['r2']:.3f}",
        transform=ax.transAxes,
        va="top",
        bbox={"facecolor": "white", "edgecolor": "#ccd6dd"},
    )
    save(
        fig,
        FIGURES[0],
        "183 observed rows / 86 exact formulation groups. Read-only replay of the saved historical CatBoost model.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, x, xlabel in zip(
        axes, (p, age), ("Predicted strength (MPa)", "Curing age (days)"), strict=True
    ):
        ax.scatter(x, residual, color=BLUE, s=23, alpha=0.65, edgecolors="none")
        ax.axhline(0, color=GRAY, linestyle="--")
        ax.set(xlabel=xlabel, ylabel="Prediction − observation (MPa)")
    axes[1].set_xscale("log")
    axes[0].set_title("Residuals versus prediction")
    axes[1].set_title("Residuals versus age (log scale)")
    save(
        fig,
        FIGURES[1],
        f"All 183 holdout rows; mean signed error {residual.mean():+.2f} MPa. Descriptive only; not used for tuning.",
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    families = ["ridge", "forest", "catboost"]
    positions = np.arange(len(families))
    for mode, offset, color, label in (
        (False, -0.18, GRAY, "Raw"),
        (True, 0.18, TEAL, "Augmented"),
    ):
        values = [
            next(
                c["cv_mean_mae_mpa"]
                for c in candidates
                if c["model"] == family and c["augmented"] is mode
            )
            for family in families
        ]
        bars = ax.bar(positions + offset, values, width=0.32, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    ax.axhline(mean, color=RED, linestyle="--", label=f"Mean baseline ({mean:.2f} MPa)")
    ax.set_xticks(positions, ["Ridge", "Random forest", "CatBoost"])
    ax.set_ylim(0, max(mean, max(c["cv_mean_mae_mpa"] for c in candidates)) * 1.24)
    ax.set(ylabel="Mean CV MAE (MPa; lower is better)", title="Same-fold development comparison")
    ax.legend(ncol=3, loc="upper center")
    save(
        fig,
        FIGURES[2],
        "Five GroupKFold folds on fit groups only. Mean is a diagnostic baseline, excluded from historical selection.",
    )

    fig, ax = plt.subplots(figsize=(11, 5.6))
    order = np.argsort(p, kind="stable")
    x = np.arange(1, len(p) + 1)
    ax.fill_between(
        x, p[order] - q, p[order] + q, color=BLUE, alpha=0.15, label="Nominal 90% interval"
    )
    ax.plot(x, p[order], color=BLUE, linewidth=1.6, label="Prediction")
    for mask, color, label in (
        (covered[order], TEAL, "Observed: covered"),
        (~covered[order], RED, "Observed: missed"),
    ):
        ax.scatter(
            x[mask],
            y[order][mask],
            color=color,
            s=18 if color == TEAL else 32,
            label=label,
            zorder=3,
        )
    ax.set(
        xlabel="All holdout rows, ordered by predicted strength",
        ylabel="Compressive strength (MPa)",
        title="Group-calibrated intervals on frozen holdout",
    )
    ax.legend(loc="upper left", ncol=2)
    save(
        fig,
        FIGURES[3],
        f"Row coverage {coverage['row_coverage']:.2%}; group-all-ages {coverage['group_all_ages_coverage']:.2%}; width {2 * q:.2f} MPa. Unclipped; exchangeability required.",
    )

    fig, ax = plt.subplots(figsize=(9, 6.5))
    imp = importance.sort_values("mae_increase_mpa")
    ax.barh(
        imp["feature"].str.replace("_", " "),
        imp["mae_increase_mpa"],
        color=[TEAL if v >= 0 else GRAY for v in imp["mae_increase_mpa"]],
    )
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set(
        xlabel="Mean increase in MAE after permutation (MPa)",
        title="Development-fold permutation importance",
    )
    save(
        fig,
        FIGURES[4],
        "Original one-fold development importance, three permutation repeats. Correlated inputs limit interpretation; not causal.",
    )
    (output / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, allow_nan=False) + "\n"
    )
    provenance = {
        "schema_version": 1,
        "experiment_id": manifest["experiment_id"],
        "source_workbook_sha256": manifest["dataset"]["workbook_sha256"],
        "model_sha256": model_hash,
        "split_manifest_sha256": hashes["split_manifest.json"],
        "report_sha256": hashes,
        "generator": "scripts/generate_figures.py",
        "generator_sha256": digest(Path(__file__)),
        "base_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
        ).strip(),
        "runtime": {
            "python": sys.version.split()[0],
            **{
                name: version(name)
                for name in ("numpy", "pandas", "scikit-learn", "catboost", "matplotlib", "joblib")
            },
        },
        "method": "Read-only predictions from checksum-verified original model; development plots from original reports; no fitting",
        "files_sha256": {name: digest(output / name) for name in (*FIGURES, "diagnostics.json")},
    }
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    verify_figures(output)
    print(json.dumps(diagnostics, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/figures/historical")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify_figures(args.output)
    else:
        generate(args.output)
