"""Build and fit regressors with bounded computational resources."""

from __future__ import annotations

from typing import Any

import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def make_model(name: str, params: dict[str, Any], threads: int, device: str = "cpu") -> Any:
    """Construct a supported regressor with reproducible settings."""
    p = dict(params)
    if name == "catboost":
        if device == "gpu":
            p.setdefault("gpu_ram_part", 0.25)
            p.setdefault("devices", "0")
        return CatBoostRegressor(
            **p,
            random_seed=42,
            thread_count=threads,
            verbose=False,
            allow_writing_files=False,
            task_type=device.upper(),
        )
    if name == "xgboost":
        return XGBRegressor(
            **p,
            random_state=42,
            n_jobs=threads,
            tree_method="hist",
            device="cuda" if device == "gpu" else "cpu",
        )
    if name == "elastic":
        return make_pipeline(StandardScaler(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000))
    if name == "extra":
        return ExtraTreesRegressor(
            n_estimators=150, min_samples_leaf=3, n_jobs=threads, random_state=42
        )
    if name == "forest":
        return RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, n_jobs=threads, random_state=42
        )
    if name == "hist":
        return HistGradientBoostingRegressor(max_iter=150, random_state=42)
    raise ValueError(name)


def early_stop_fit(
    name: str,
    params: dict[str, Any],
    threads: int,
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    sample_weight: np.ndarray,
) -> Any:
    """Use a disjoint training-only cell split to select boosting length, then refit."""
    train, stop = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, y, cells)
    )
    assert not set(cells[train]) & set(cells[stop])
    model = make_model(name, params, threads)
    if name == "catboost":
        model.fit(
            x[train],
            y[train],
            sample_weight=sample_weight[train],
            eval_set=(x[stop], y[stop]),
            early_stopping_rounds=20,
            verbose=False,
        )
        fitted = max(1, model.get_best_iteration() + 1)
        key = "iterations"
    else:
        model.set_params(early_stopping_rounds=20, eval_metric="mae")
        model.fit(
            x[train],
            y[train],
            sample_weight=sample_weight[train],
            eval_set=[(x[stop], y[stop])],
            verbose=False,
        )
        fitted = model.best_iteration + 1
        key = "n_estimators"
    final = make_model(name, dict(params, **{key: fitted}), threads)
    final.fit(x, y, sample_weight=sample_weight)
    return final
