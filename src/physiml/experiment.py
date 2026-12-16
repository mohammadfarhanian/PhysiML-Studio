"""Protect completed and partially completed experiment outputs."""

from pathlib import Path

PREPARATION_OUTPUTS = (
    "data/prepared.csv",
    "reports/source_ledger.md",
    "reports/source_ledger.json",
    "reports/data_audit.json",
    "reports/group_audit.json",
    "reports/split_manifest.json",
)

TRAINING_OUTPUTS = (
    "models/strength.joblib",
    "reports/model_manifest.json",
    "reports/dev_metrics.json",
    "reports/ablation.csv",
    "reports/interval_report.json",
    "reports/applicability.json",
    "reports/feature_importance.csv",
    "reports/feature_importance.html",
)

EVALUATION_OUTPUTS = (
    "reports/holdout_metrics.json",
    "reports/holdout_metrics.json.receipt.json",
    "reports/acceptance.md",
)

SERVING_OUTPUTS = (
    "reports/http_smoke.json",
    "reports/http_live.json",
    "reports/http_smoke.json.receipt.json",
    "reports/http_live.json.receipt.json",
)


def require_fresh_outputs(
    root: Path,
    paths: tuple[str, ...],
) -> None:
    """Refuse existing outputs before starting a mutating operation."""
    existing = [name for name in paths if (root / name).exists() or (root / name).is_symlink()]

    if existing:
        raise FileExistsError(
            "Existing experiment outputs are protected: "
            + ", ".join(existing)
            + ". Use a separate clean experiment workspace."
        )
