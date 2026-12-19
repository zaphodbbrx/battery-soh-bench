"""Postprocessing measured validation predictions and training OOF artifacts."""

from __future__ import annotations

import matplotlib
from run import (
    BOUNDS,
    HERE,
    ROOT,
    StandardScaler,
    argparse,
    dump,
    feature_matrix,
    joblib,
    np,
    optuna,
    pl,
    predict_original,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from catboost import Pool
from features import _HYBRID_NAMES
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors


def main() -> None:
    """Generate plots and diagnostics for the selected mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    args = parser.parse_args()
    out = HERE / "reports" / args.mode
    bundle = joblib.load(out / "models.joblib")
    rank = pl.read_csv(out / "leaderboard.csv")
    best = rank["model"][0]
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(val)
    xt, _ = feature_matrix(train)
    y = val["soh"].to_numpy()
    cells = np.asarray(val["cell_id"].to_list())
    preds = {
        "original": predict_original(bundle["original"], x),
        **{n: m.predict(x) for n, m in bundle["models"].items()},
    }
    for name, p in bundle["params"].items():
        if "components" in p:
            preds[name] = sum(
                w * preds[n] for n, w in zip(p["components"], p["weights"], strict=False)
            )
    preds = {n: np.clip(v, *BOUNDS) for n, v in preds.items()}
    pl.DataFrame(
        {"fragment_id": val["fragment_id"], "cell_id": cells, "actual": y, **preds}
    ).write_parquet(out / "official_predictions.parquet")
    rows = []
    rng = np.random.default_rng(42)
    unique = np.unique(cells)
    boot = [
        np.concatenate(
            [np.flatnonzero(cells == c) for c in rng.choice(unique, len(unique), replace=True)]
        )
        for i in range(2000)
    ]
    for name, pred in preds.items():
        delta = np.array(
            [
                100 * (abs(y[i] - pred[i]).mean() - abs(y[i] - preds["original"][i]).mean())
                for i in boot
            ]
        )
        rows.append(
            {
                "model": name,
                "r2": r2_score(y, pred),
                "mae_difference_pp": 100
                * (abs(y - pred).mean() - abs(y - preds["original"]).mean()),
                "bootstrap_low_pp": np.quantile(delta, 0.025),
                "bootstrap_high_pp": np.quantile(delta, 0.975),
            }
        )
    pl.DataFrame(rows).write_csv(out / "bootstrap.csv")
    error = {n: (v - y) * 100 for n, v in preds.items()}
    names = list(preds)
    corr = np.corrcoef(list(error.values()))
    pl.DataFrame({"model": names, **{n: corr[:, i] for i, n in enumerate(names)}}).write_csv(
        out / "error_correlations.csv"
    )
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(names)), names, rotation=70, ha="right")
    ax.set_yticks(range(len(names)), names)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out / "error_correlations.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for n in ("original", best):
        axes[0].scatter(y, preds[n], s=7, alpha=0.3, label=n)
        axes[1].scatter(y, error[n], s=7, alpha=0.3, label=n)
    axes[0].plot([0.4, 1.1], [0.4, 1.1], "k--")
    axes[0].set(xlabel="Actual SOH", ylabel="Predicted SOH")
    axes[1].axhline(0, color="k")
    axes[1].set(xlabel="Actual SOH", ylabel="Residual (pp)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "predicted_residuals.png", dpi=150)
    plt.close(fig)
    oof = pl.read_parquet(out / "oof_predictions.parquet")
    calibration = oof.filter((pl.col("model") == best) & pl.col("fold").str.starts_with("cells/"))
    residual = np.abs(calibration["actual"].to_numpy() - calibration["prediction"].to_numpy())
    if len(residual):
        radius = float(
            np.quantile(
                residual,
                min(1, np.ceil((len(residual) + 1) * 0.9) / len(residual)),
                method="higher",
            )
        )
        lo = np.maximum(BOUNDS[0], preds[best] - radius)
        hi = np.minimum(BOUNDS[1], preds[best] + radius)
        scaler = StandardScaler().fit(xt)
        nn = NearestNeighbors(n_neighbors=5).fit(scaler.transform(xt))
        dist = nn.kneighbors(scaler.transform(x))[0].mean(axis=1)
        spread = np.std(np.vstack([preds[n] for n in ["original", "catboost", "xgboost"]]), axis=0)
        dump(
            out / "uncertainty.json",
            {
                "model": best,
                "calibration": (
                    "training grouped OOF; hyperparameters selected on these folds, "
                    "empirical coverage only"
                ),
                "radius_pp": radius * 100,
                "coverage": float(np.mean((lo <= y) & (y <= hi))),
                "width_pp": float(100 * np.mean(hi - lo)),
                "ood_error_rank_correlation": float(np.corrcoef(dist, abs(error[best]))[0, 1]),
                "ensemble_spread_error_correlation": float(
                    np.corrcoef(spread, abs(error[best]))[0, 1]
                ),
            },
        )
    feature_names = list(_HYBRID_NAMES) + [f"shape_{i}" for i in range(15)]
    for n in ("catboost", "xgboost"):
        m = bundle["models"][n]
        if n == "catboost":
            shap = m.get_feature_importance(Pool(x[:200]), type="ShapValues")[:, :-1]
        else:
            shap = m.get_booster().predict(xgb.DMatrix(x[:200]), pred_contribs=True)[:, :-1]
        imp = np.abs(shap).mean(axis=0)
        pl.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": imp,
                "importance": m.feature_importances_,
            }
        ).sort("mean_abs_shap", descending=True).write_csv(out / f"{n}_importance.csv")
        idx = np.argsort(imp)[-15:]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh([feature_names[i] for i in idx], imp[idx])
        ax.set_xlabel("Mean absolute SHAP")
        fig.tight_layout()
        fig.savefig(out / f"{n}_shap.png", dpi=150)
        plt.close(fig)
        study = optuna.load_study(
            study_name=f"{args.mode.upper()}_{n}",
            storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
        )
        trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if trials:
            vals = [t.value for t in trials]
            fig, ax = plt.subplots()
            ax.scatter([t.number for t in trials], vals, label="trial")
            ax.plot([t.number for t in trials], np.minimum.accumulate(vals), label="best")
            ax.legend()
            ax.set(xlabel="Trial", ylabel="Screening score")
            fig.tight_layout()
            fig.savefig(out / f"{n}_optuna.png", dpi=150)
            plt.close(fig)
    print(pl.DataFrame(rows).write_csv(), flush=True)


if __name__ == "__main__":
    main()
