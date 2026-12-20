"""Комбинация ядерной регрессии с оценкой для незнакомого протокола."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.kernel_ridge import KernelRidge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def kernel(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Прогноз и среднеквадратичное расстояние до пяти соседей."""
    scaler = StandardScaler().fit(x)
    a, b = scaler.transform(x), scaler.transform(z)
    center = np.median(y)
    model = KernelRidge(kernel="rbf", gamma=0.03, alpha=0.01).fit(a, y - center)
    dist = NearestNeighbors(n_neighbors=5).fit(a).kneighbors(b)[0]
    return center + model.predict(b), np.mean(dist**2, axis=1)


def mix(data: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Уменьшить вес ядерного прогноза при смене протокола."""
    base, local, d2, ratio, level, cluster = data.T
    # В слабых окнах стабилизировать оценку по медиане своей группы тока.
    est = np.clip(1 - (1 - ratio) / p["scale"], 0.5, 1.02)
    mid = np.full(len(est), 0.90)
    for c in np.unique(cluster):
        ok = (cluster == c) & (level > 0)
        if ok.any():
            mid[cluster == c] = np.median(est[ok])
    physical = mid + (est - mid) * level / (level + p["smooth"])
    remote = base + p["relative"] * (physical - base)
    w = np.exp(-p["decay"] * d2)
    return np.clip(remote + w * (local - remote), 0.5, 1.05)


def optimize(
    folds: dict[str, tuple[np.ndarray, np.ndarray]], seed: int, output: Path
) -> dict[str, Any]:
    """Подобрать параметры смешивания по прогнозам вне обучающих источников."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        p = dict(
            scale=trial.suggest_float("scale", 1.5, 4.0),
            smooth=trial.suggest_float("smooth", 0.005, 0.3, log=True),
            relative=trial.suggest_float("relative", 0.0, 1.0),
            decay=trial.suggest_float("decay", 0.03, 1.0, log=True),
        )
        for s, (data, y) in folds.items():
            trial.set_user_attr(s, float(np.mean(abs(mix(data, p) - y)) * 100))
        return float(np.mean(list(trial.user_attrs.values())))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(dict(scale=2.8, smooth=0.07, relative=0.0, decay=0.15))
    study.optimize(objective, n_trials=100)
    pl.DataFrame(
        [dict(trial=r.number, mae=r.value, **r.user_attrs, **r.params) for r in study.trials]
    ).write_csv(output)
    print("Optuna", study.best_value, study.best_params, study.best_trial.user_attrs)
    return study.best_params
