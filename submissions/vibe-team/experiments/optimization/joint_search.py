"""Joint optimization of balance, augmentation weight/noise and feature space."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from augmentation.curves import augment
from run import (
    HERE,
    ROOT,
    StandardScaler,
    argparse,
    dump,
    extended_metrics,
    feature_matrix,
    groups,
    make_model,
    np,
    objective_score,
    optuna,
    pl,
    splits,
    weights,
)
from sklearn.decomposition import PCA

from experiments.features.curve_features import extra_features


def main() -> None:
    """Optimize balance, features, augmentation and model parameters jointly."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    out = HERE / "reports/joint"
    out.mkdir(parents=True, exist_ok=True)
    t = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(t)
    extra = extra_features(t)
    y = t["soh"].to_numpy()
    cells, source, chem = groups(t)
    folds = [
        f
        for f in splits(t, grouped=True)
        if f[0] in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "cells/1")
    ]
    study = optuna.create_study(
        study_name="joint_xgboost",
        storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=2),
    )

    def objective(trial: optuna.Trial) -> float:
        method = trial.suggest_categorical(
            "balance", ["none", "cell", "chemistry", "source", "density", "combined"]
        )
        power = trial.suggest_float("power", 0.25, 1.0)
        count = trial.suggest_categorical("synthetic_count", [0, 1000, 5000])
        sw = trial.suggest_float("synthetic_weight", 0.1, 0.7)
        noise = trial.suggest_float("noise", 0.005, 0.05)
        feature = trial.suggest_categorical("features", ["original67", "extended", "pca15"])
        depth = trial.suggest_int("depth", 3, 5)
        scores = {}
        for i, (name, tr, te) in enumerate(folds):
            a, b = x[tr], x[te]
            target = y[tr]
            w = weights(target, cells[tr], chem[tr], source[tr], method, power)
            if feature == "extended":
                a, b = np.column_stack([a, extra[tr]]), np.column_stack([b, extra[te]])
            if count:
                synthetic = augment(t[tr], count, 42, noise)
                assert not set(synthetic.parents) & set(cells[te])
                sx, _ = feature_matrix(synthetic.frame)
                if feature == "extended":
                    sx = np.column_stack([sx, extra_features(synthetic.frame)])
                a, target, w = (
                    np.vstack([a, sx]),
                    np.r_[target, synthetic.frame["soh"].to_numpy()],
                    np.r_[w, np.full(count, sw)],
                )
            if feature == "pca15":
                scale = StandardScaler().fit(a, sample_weight=w)
                pca = PCA(n_components=15, random_state=42).fit(scale.transform(a))
                a, b = pca.transform(scale.transform(a)), pca.transform(scale.transform(b))
            model = make_model(
                "xgboost",
                dict(n_estimators=120, max_depth=depth, learning_rate=0.06, reg_lambda=3),
                2,
            ).fit(a, target, sample_weight=w)
            scores[name] = extended_metrics(y[te], model.predict(b), cells[te])
            trial.report(objective_score(scores), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("metrics", scores)
        return objective_score(scores)

    remaining = max(0, args.trials - len([t for t in study.trials if t.state.is_finished()]))
    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=args.seconds, n_jobs=1)
    best = study.best_trial
    dump(
        out / "best_params.json",
        {
            "value": best.value,
            "params": best.params,
            "metrics": best.user_attrs["metrics"],
        },
    )
    print(best.value, best.params, flush=True)


if __name__ == "__main__":
    main()
