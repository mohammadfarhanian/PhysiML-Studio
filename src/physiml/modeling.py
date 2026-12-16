"""Small same-fold regression study: leakage-safe fit-group cross validation."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from physiml.features import features

CANDIDATES = (
    ("mean", False),
    ("ridge", False),
    ("ridge", True),
    ("forest", False),
    ("forest", True),
    ("catboost", False),
    ("catboost", True),
)


def estimator(name: str):
    if name == "mean":
        return DummyRegressor(strategy="mean")
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    if name == "forest":
        return RandomForestRegressor(
            n_estimators=220, min_samples_leaf=2, max_features=1.0, n_jobs=2, random_state=42
        )
    if name == "catboost":
        return CatBoostRegressor(
            iterations=350,
            depth=5,
            learning_rate=0.05,
            l2_leaf_reg=5.0,
            loss_function="RMSE",
            thread_count=2,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown model: {name}")


def regression_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_mpa": float(mean_absolute_error(y, pred)),
        "rmse_mpa": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }


def folds_for(groups: pd.Series, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    if groups.nunique() < n_splits:
        raise ValueError("Not enough independent formulation groups for grouped CV")
    folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))
    for train, val in folds:
        if set(groups.iloc[train]) & set(groups.iloc[val]):
            raise AssertionError("CV group leakage detected")
    return folds


def compare_models(frame: pd.DataFrame, y: np.ndarray, groups: pd.Series):
    """Same precomputed group folds for *all* model+feature variants."""
    fold_list = folds_for(groups)
    prepared = {False: features(frame, augmented=False), True: features(frame, augmented=True)}
    results = []
    for model_name, augmented in CANDIDATES:
        x = prepared[augmented]
        fold_results = []
        for fit_idx, val_idx in fold_list:
            model = estimator(model_name)
            model.fit(x.iloc[fit_idx], y[fit_idx])
            pred = model.predict(x.iloc[val_idx])
            fold_results.append(regression_metrics(y[val_idx], pred))
        summary = {
            "model": model_name,
            "augmented": augmented,
            "n_cv_folds": len(fold_list),
            "fold_metrics": fold_results,
        }
        for metric in ("mae_mpa", "rmse_mpa", "r2"):
            summary[f"cv_mean_{metric}"] = float(np.mean([res[metric] for res in fold_results]))
            summary[f"cv_std_{metric}"] = float(np.std([res[metric] for res in fold_results]))
        results.append(summary)
    viable = [r for r in results if r["model"] != "mean"]
    best = min(viable, key=lambda r: (r["cv_mean_mae_mpa"], r["cv_mean_rmse_mpa"]))
    baseline = next(r for r in results if r["model"] == "mean")
    if best["cv_mean_mae_mpa"] > baseline["cv_mean_mae_mpa"]:
        warnings.warn(
            "Selected non-mean candidate has worse development MAE than the mean baseline; review before deployment.",
            RuntimeWarning,
            stacklevel=2,
        )
    return results, best
