"""Dreamteam. Подбор Optuna на train, отдельная проверка val и сборка CSV."""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import polars as pl
from curves import CFG, HERE, SEED, SOURCES, groups, load, local_features, relative_features
from ensemble import kernel, mix, optimize
from features_norm import extra_features
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

PARAMS = HERE / "best.json"


def features(d: pl.DataFrame) -> np.ndarray:
    """Признаки эксперимента с градиентным бустингом."""
    q = np.stack(d["q_norm"].to_numpy())
    ratio, level = relative_features(d).T
    delta = np.diff(q[:, np.rint(np.linspace(0, q.shape[1] - 1, 9)).astype(int)], axis=1)
    shares = delta / np.maximum(delta.sum(axis=1, keepdims=True), 1e-8)
    shape = extra_features(d, CFG).drop("fragment_id").to_numpy()
    return np.column_stack([ratio, level, shares, shape])


def predict(x: np.ndarray, y: np.ndarray, z: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Смешать оценку по огибающей с прогнозом градиентного бустинга."""
    model = HistGradientBoostingRegressor(
        random_state=SEED,
        early_stopping=False,
        max_iter=p["iterations"],
        learning_rate=p["rate"],
        max_leaf_nodes=p["leaves"],
        min_samples_leaf=p["min_samples"],
        l2_regularization=p["l2"],
        loss=p["loss"],
        max_bins=64,
    )
    model.fit(x, y, sample_weight=np.where(y < 0.90, p["aged_weight"], 1.0))
    ratio, level = z[:, 0], z[:, 1]
    confidence = level / (level + p["shrink"])
    estimate = 1 - (1 - ratio) / p["k"]
    prior = 0.90 + confidence * (np.clip(estimate, 0.5, 1.02) - 0.90)
    return np.clip(prior + p["ml"] * (model.predict(z) - prior), 0.5, 1.05)


def tune(tr: pl.DataFrame, x: np.ndarray, trials: int) -> dict[str, Any]:
    """Оптимизировать среднюю MAE трёх исключённых источников только на train."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y = tr["soh"].to_numpy()
    source = np.array([c.split("_")[0] for c in tr["cell_id"]])
    folds = {s: source == s for s in SOURCES}
    if not np.all(np.isin(source, SOURCES)) or any(not m.any() for m in folds.values()):
        raise ValueError("Unexpected training sources")
    # Партии для огибающих не должны пересекать границы фолдов.
    g = groups(tr)
    for m in folds.values():
        if np.intersect1d(g[m], g[~m]).size:
            raise ValueError("Current clusters overlap sources")

    def objective(trial: optuna.Trial) -> float:
        p = dict(
            iterations=trial.suggest_int("iterations", 40, 200, step=20),
            rate=trial.suggest_float("rate", 0.025, 0.16, log=True),
            leaves=trial.suggest_int("leaves", 5, 31),
            min_samples=trial.suggest_int("min_samples", 8, 64),
            l2=trial.suggest_float("l2", 0.05, 15.0, log=True),
            loss=trial.suggest_categorical("loss", ["absolute_error", "squared_error"]),
            aged_weight=trial.suggest_float("aged_weight", 0.5, 2.0),
            k=trial.suggest_float("k", 1.5, 4.0),
            shrink=trial.suggest_float("shrink", 0.005, 0.15, log=True),
            ml=trial.suggest_float("ml", 0.0, 1.0),
        )
        for s, m in folds.items():
            pred = predict(x[~m], y[~m], x[m], p)
            trial.set_user_attr(s, float(np.mean(abs(pred - y[m])) * 100))
        return float(np.mean(list(trial.user_attrs.values())))

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial(
        dict(
            iterations=100,
            rate=0.05,
            leaves=15,
            min_samples=20,
            l2=1.0,
            loss="squared_error",
            aged_weight=1.5,
            k=2.8,
            shrink=0.07,
            ml=1.0,
        )
    )
    study.enqueue_trial(
        dict(
            iterations=100,
            rate=0.05,
            leaves=15,
            min_samples=20,
            l2=1.0,
            loss="squared_error",
            aged_weight=1.5,
            k=2.8,
            shrink=0.07,
            ml=0.0,
        )
    )
    for i in range(trials):
        study.optimize(objective, n_trials=1)
        if i % 10 == 0 or i == trials - 1:
            print(i + 1, study.best_value, study.best_params, flush=True)
            pl.DataFrame(
                [
                    dict(trial=r.number, mae=r.value, **r.user_attrs, **r.params)
                    for r in study.trials
                    if r.value is not None
                ]
            ).write_csv(HERE / "trials.csv")
    PARAMS.write_text(json.dumps(study.best_params, indent=2) + "\n", encoding="utf-8")
    return study.best_params


def components(
    tr: pl.DataFrame, x: np.ndarray, other: pl.DataFrame, z: np.ndarray, p: dict[str, Any]
) -> np.ndarray:
    """Собрать прогнозы двух моделей для отложенной партии."""
    y = tr["soh"].to_numpy()
    base = predict(x, y, z, p)
    local, d2 = kernel(local_features(tr), y, local_features(other))
    return np.column_stack([base, local, d2, z[:, :2], groups(other)])


def main() -> None:
    """Загрузить настройки или повторить подбор, проверить val и записать прогноз."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=0)
    parser.add_argument("--tune-mix", action="store_true")
    args = parser.parse_args()
    if args.trials < 0 or args.trials == 1:
        parser.error("Use --trials N with N >= 2")
    tr = load("train")
    x = features(tr)
    p = tune(tr, x, args.trials) if args.trials else json.loads(PARAMS.read_text())
    mix_path = HERE / "mix.json"
    if args.trials or args.tune_mix:
        domains = np.array([c.split("_")[0] for c in tr["cell_id"]])
        folds = {}
        for name in SOURCES:
            m = domains == name
            data = components(tr.filter(~m), x[~m], tr.filter(m), x[m], p)
            folds[name] = (data, tr["soh"].to_numpy()[m])
        weights = optimize(folds, SEED, HERE / "mix_trials.csv")
        mix_path.write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    weights = json.loads(mix_path.read_text())
    va = load("val")
    if set(tr["cell_id"]) & set(va["cell_id"]):
        raise ValueError("Overlapping cells")
    valid = components(tr, x, va, features(va), p)
    err = 100 * abs(mix(valid, weights) - va["soh"].to_numpy())
    print("val MAE, P95", err.mean(), np.percentile(err, 95))
    full = pl.concat([tr, va])
    te = load("test")
    data = components(full, features(full), te, features(te), p)
    pred = mix(data, weights)
    # Отдельная бонусная группа неизменна относительно dev.
    lfp = te["current"].list.mean().to_numpy() < 1.0
    pred[lfp] = 0.90
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    print(
        "LFP count",
        lfp.sum(),
        "main mean",
        pred[~lfp].mean(),
        "percentiles",
        np.percentile(pred[~lfp], [0, 10, 50, 90, 100]),
    )
    (HERE.parents[1] / "reports").mkdir(exist_ok=True)
    te.select("fragment_id").with_columns(pl.Series("soh_pred", pred)).write_csv(
        HERE.parents[1] / "reports" / "boost.csv", float_precision=8
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
