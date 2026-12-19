"""Define the Optuna search space for boosting models."""

from __future__ import annotations

from typing import Any

import optuna


def parameters(trial: optuna.Trial, name: str, extended: bool = False) -> dict[str, Any]:
    """Sample model-specific hyperparameters from a trial."""
    common = dict(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True))
    depth = trial.suggest_int("depth", 3, 7)
    iterations = trial.suggest_int("iterations", 100, 450)
    reg = trial.suggest_float("reg", 0.1, 20, log=True)
    if name == "catboost":
        return dict(
            **common,
            depth=depth,
            iterations=iterations,
            l2_leaf_reg=reg,
            loss_function=(
                trial.suggest_categorical("loss", ["RMSE", "MAE", "Huber:delta=0.03"])
                if extended
                else "RMSE"
            ),
            rsm=trial.suggest_float("columns", 0.6, 1),
            bootstrap_type="Bernoulli",
            subsample=trial.suggest_float("subsample", 0.65, 1),
        )
    return dict(
        **common,
        max_depth=depth,
        n_estimators=iterations,
        reg_lambda=reg,
        reg_alpha=trial.suggest_float("alpha", 1e-4, 1, log=True),
        subsample=trial.suggest_float("subsample", 0.65, 1),
        colsample_bytree=trial.suggest_float("columns", 0.6, 1),
        min_child_weight=trial.suggest_float("min_child_weight", 1, 15),
        objective=(
            trial.suggest_categorical(
                "loss",
                ["reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"],
            )
            if extended
            else "reg:squarederror"
        ),
    )
