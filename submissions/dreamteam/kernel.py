"""Optuna для ядерной модели и огибающей без бустинга."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from curves import SEED, SOURCES, groups, local_features, relative_features
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent


def prepare(train: pl.DataFrame, other: pl.DataFrame, rel: np.ndarray) -> tuple:
    """Сохранить общую для испытаний часть вычислений."""
    x = local_features(train)
    scaler = StandardScaler().fit(x)
    a = scaler.transform(x)
    b = scaler.transform(local_features(other))
    dist = NearestNeighbors(n_neighbors=5).fit(a).kneighbors(b)[0]
    return a, b, train["soh"].to_numpy(), np.mean(dist**2, axis=1), rel[:, :2], groups(other)


def components(data: tuple, p: dict[str, Any]) -> tuple:
    """Гибрид без бустинга."""
    a, b, y, d2, rel, cluster = data
    center = np.median(y)
    model = KernelRidge(kernel="rbf", gamma=p["gamma"], alpha=p["alpha"]).fit(a, y - center)
    local = center + model.predict(b)
    ratio, level = rel.T
    est = np.clip(1 - (1 - ratio) / p["scale"], 0.5, 1.02)
    mid = np.full(len(est), 0.90)
    for c in np.unique(cluster):
        ok = (cluster == c) & (level > 0)
        if ok.any():
            mid[cluster == c] = np.median(est[ok])
    physical = mid + (est - mid) * level / (level + p["smooth"])
    w = np.exp(-p["decay"] * d2)
    return physical, local, w


def predict(data: tuple, p: dict[str, Any]) -> np.ndarray:
    """Исходный гибрид для подбора параметров ядра."""
    physical, local, w = components(data, p)
    return np.clip(physical + w * (local - physical), 0.5, 1.05)


def optimize(tr: pl.DataFrame) -> dict[str, Any]:
    """При подборе дать 75% веса переносу, 25% проверке на новых ячейках."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    source = np.array([c.split("_")[0] for c in tr["cell_id"]])
    folds = {}
    for s in SOURCES:
        held = source == s
        test = tr.filter(held)
        folds[s] = (
            prepare(tr.filter(~held), test, relative_features(test)),
            test["soh"].to_numpy(),
        )
    for i, (a, b) in enumerate(GroupKFold(3).split(tr, groups=tr["cell_id"].to_numpy())):
        test = tr[b]
        folds[f"cell{i}"] = (prepare(tr[a], test, relative_features(test)), test["soh"].to_numpy())

    def objective(trial: optuna.Trial) -> float:
        p = dict(
            scale=trial.suggest_float("scale", 1.5, 6.0),
            smooth=trial.suggest_float("smooth", 0.005, 0.6, log=True),
            decay=trial.suggest_float("decay", 0.02, 1.0, log=True),
            gamma=trial.suggest_float("gamma", 0.003, 0.15, log=True),
            alpha=trial.suggest_float("alpha", 0.0005, 0.3, log=True),
        )
        for s, (data, y) in folds.items():
            trial.set_user_attr(s, float(np.mean(abs(predict(data, p) - y)) * 100))
        v = [trial.user_attrs[s] for s in folds]
        return float(0.75 * np.mean(v[:3]) + 0.25 * np.mean(v[3:]))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(dict(scale=4.0, smooth=0.24, decay=0.1, gamma=0.03, alpha=0.01))
    for i in range(50):
        study.optimize(objective, n_trials=1)
        if i % 10 == 0 or i == 49:
            pl.DataFrame(
                [
                    dict(trial=r.number, mae=r.value, **r.user_attrs, **r.params)
                    for r in study.trials
                ]
            ).write_csv(HERE / "kernel_trials.csv")
            print(i, study.best_value, study.best_params, study.best_trial.user_attrs, flush=True)
    (HERE / "kernel.json").write_text(
        json.dumps(study.best_params, indent=2) + "\n", encoding="utf-8"
    )
    return study.best_params
