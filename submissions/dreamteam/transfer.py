"""Проверка веса ядра при незнакомом токе и слабом сигнале заряда."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import polars as pl
from curves import HERE, SOURCES, relative_features
from kernel import components, prepare


def batch(train: pl.DataFrame, other: pl.DataFrame, p: dict[str, Any]) -> tuple:
    """Оценить доступность похожего режима по минимальному разрыву тока."""
    rel = relative_features(other)
    ref, local, w = components(prepare(train, other, rel), p)
    a = train["current"].list.mean().to_numpy()
    b = other["current"].list.mean().to_numpy()
    gap = np.min(abs(a[:, None] - b), axis=0)
    return ref, local, w, gap, rel[:, 1]


def combine(data: tuple, threshold: float) -> np.ndarray:
    """Плавно ослабить ядро в окнах с низким уровнем эталона."""
    ref, local, w, gap, level = data
    if threshold > 0:
        w = w * np.where(gap > 0.30, np.minimum(level / threshold, 1.0), 1.0)
    return np.clip(ref + w * (local - ref), 0.5, 1.05)


def tune_gate(train: pl.DataFrame, p: dict[str, Any]) -> None:
    """Проверить сетку порогов с равным весом источников на train."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    src = np.array([i.split("_")[0] for i in train["cell_id"]])
    folds = {}
    for s in SOURCES:
        held = train.filter(src == s)
        folds[s] = (batch(train.filter(src != s), held, p), held["soh"].to_numpy())

    def objective(trial: optuna.Trial) -> float:
        threshold = trial.suggest_float("threshold", 0.0, 0.30, step=0.01)
        scores = []
        for s, (data, y) in folds.items():
            error = 100 * abs(combine(data, threshold) - y)
            mae = float(error.mean())
            tail = float(np.percentile(error, 95))
            trial.set_user_attr(s + "_mae", mae)
            trial.set_user_attr(s + "_p95", tail)
            scores.append(mae + 0.2 * tail)
        return float(np.mean(scores))

    study = optuna.create_study(
        sampler=optuna.samplers.GridSampler({"threshold": [i / 100 for i in range(31)]}, seed=42)
    )
    study.optimize(objective, n_trials=31)
    pl.DataFrame([dict(**r.params, objective=r.value, **r.user_attrs) for r in study.trials]).sort(
        "threshold"
    ).write_csv(HERE / "gate_trials.csv")
    (HERE / "gate.json").write_text(
        json.dumps(study.best_params, indent=2) + "\n", encoding="utf-8"
    )
    print("Gate", study.best_params, study.best_trial.user_attrs)
