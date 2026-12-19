"""Visual reports shared by experimental runners."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import polars as pl

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_figures(root: Path, mode: str) -> None:
    """Generate standard diagnostic figures from saved experimental results."""
    out = root / mode
    ranking = pl.read_csv(out / "leaderboard.csv")
    model = ranking["model"].to_list()
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    axes[0].barh(model[::-1], ranking["window_mae"].to_numpy()[::-1])
    axes[0].set_xlabel("Official validation MAE (pp)")
    axes[1].barh(model[::-1], ranking["screen_score"].to_numpy()[::-1])
    axes[1].set_xlabel("Train OOF score")
    fig.tight_layout()
    fig.savefig(out / "leaderboard.png", dpi=150)
    plt.close(fig)
    bench = json.loads((root / "benchmark.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [r["model"] + " " + r["device"] for r in bench]
    secs = [r.get("seconds", np.nan) for r in bench]
    ax.bar(labels, secs)
    ax.set(yscale="log", ylabel="Fit + predict seconds")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(root / "benchmark.png", dpi=150)
    plt.close(fig)
    dist = (
        pl.read_csv(root / "data/distribution.csv")
        .group_by("chemistry")
        .agg(pl.col("windows").sum(), pl.col("aged_windows").sum())
        .sort("chemistry")
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(dist["chemistry"], dist["windows"], label="All")
    ax.bar(dist["chemistry"], dist["aged_windows"], label="SOH < 0.9")
    ax.set_yscale("symlog", linthresh=1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / "data/imbalance.png", dpi=150)
    plt.close(fig)
    corr = np.loadtxt(root / "data/feature_correlation.csv", delimiter=",")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im)
    ax.set(xlabel="Feature index", ylabel="Feature index")
    fig.tight_layout()
    fig.savefig(root / "data/feature_correlation.png", dpi=150)
    plt.close(fig)
    pairs = np.argwhere(np.triu(abs(corr) > 0.98, k=1))
    pl.DataFrame(
        {
            "feature_a": pairs[:, 0],
            "feature_b": pairs[:, 1],
            "correlation": corr[pairs[:, 0], pairs[:, 1]],
        }
    ).write_csv(root / "data/redundant_features.csv")
    aug = pl.read_csv(root / "augmentation/screen.csv").filter(
        (pl.col("method") == "augment") & (pl.col("synthetic_weight") == 0.25)
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    for fold in aug["fold"].unique():
        part = aug.filter(pl.col("fold") == fold).sort("count")
        ax.plot(part["count"], part["cell_mae"], marker="o", label=fold)
    ax.set(xscale="log", xlabel="Synthetic windows", ylabel="Cell MAE (pp)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "augmentation/volume.png", dpi=150)
    plt.close(fig)
    for name in ("catboost", "xgboost"):
        study = optuna.load_study(
            study_name=f"{mode.split('_')[0].upper()}_{name}",
            storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
        )
        try:
            importance = optuna.importance.get_param_importances(study)
        except (ValueError, RuntimeError):
            continue
        keys = list(importance)
        v = list(importance.values())
        pl.DataFrame({"parameter": keys, "importance": v}).write_csv(
            out / f"{name}_hyperparam_importance.csv"
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(keys[::-1], v[::-1])
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(out / f"{name}_hyperparam_importance.png", dpi=150)
        plt.close(fig)
