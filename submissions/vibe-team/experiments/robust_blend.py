"""Conservative blend selection using train-only OOF chemistry and age constraints."""

from __future__ import annotations

from typing import Any

from run import (
    BOUNDS,
    HERE,
    ROOT,
    argparse,
    dump,
    extended_metrics,
    feature_matrix,
    groups,
    joblib,
    np,
    pl,
    predict_original,
    save_submission,
    splits,
)
from scipy.optimize import minimize


def main() -> None:
    """Select nonnegative blend weights under domain constraints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    args = parser.parse_args()
    root = HERE / "reports" / args.mode
    out = root / "robust"
    out.mkdir(parents=True, exist_ok=True)
    models = ["original", "catboost", "xgboost", "extra", "hist"]
    oof = pl.read_parquet(root / "oof_predictions.parquet")
    train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    cells, _, _ = groups(train)
    target = train["soh"].to_numpy()
    folds = {f: te for f, _, te in splits(train, grouped=True)}
    matrix = {
        f: np.column_stack(
            [
                oof.filter((pl.col("model") == n) & (pl.col("fold") == f))
                .sort("row")["prediction"]
                .to_numpy()
                for n in models
            ]
        )
        for f in folds
    }
    folds = {f: np.sort(te) for f, te in folds.items()}

    def measures(w: np.ndarray) -> dict[str, dict[str, Any]]:
        return {
            f: extended_metrics(target[te], matrix[f] @ w, cells[te]) for f, te in folds.items()
        }

    base = np.array([1.0, 0, 0, 0, 0])
    reference = measures(base)
    constraints = [
        ("chem/NCA", "cell_mae"),
        ("chem/NMC", "cell_mae"),
        ("chem/NCA", "aged_cell_mae"),
        ("source/sandia", "aged_cell_mae"),
    ]

    def score(w: np.ndarray) -> float:
        m = measures(w)
        return (
            0.25 * m["chem/NCA"]["cell_mae"]
            + 0.25 * m["chem/NMC"]["cell_mae"]
            + 0.2 * m["chem/NCA"]["aged_cell_mae"]
            + 0.1 * m["chem/LFP"]["cell_mae"]
            + 0.1 * m["source/sandia"]["cell_mae"]
            + 0.1 * np.mean([m[f]["cell_mae"] for f in folds if f.startswith("cells/")])
        )

    def constraint(w: np.ndarray) -> np.ndarray:
        m = measures(w)
        return np.array([reference[f][k] - m[f][k] for f, k in constraints])

    result = minimize(
        score,
        base,
        method="SLSQP",
        bounds=[(0, 1)] * len(base),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "ineq", "fun": constraint},
        ],
        options={"maxiter": 100, "ftol": 1e-8},
    )
    w = np.clip(result.x, 0, 1)
    w /= w.sum()
    if np.min(constraint(w)) < -1e-5 or score(w) > score(base):
        w = base
    report = {
        "components": models,
        "weights": w.tolist(),
        "score": score(w),
        "baseline_score": score(base),
        "constraints": {
            f"{f}/{k}": float(v) for (f, k), v in zip(constraints, constraint(w), strict=False)
        },
        "train_folds": measures(w),
    }
    model_bundle = joblib.load(root / "models.joblib")
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    xv, _ = feature_matrix(val)
    yv = val["soh"].to_numpy()
    vcells = np.asarray(val["cell_id"].to_list())

    def predict(x: np.ndarray) -> np.ndarray:
        m = np.column_stack(
            [predict_original(model_bundle["original"], x)]
            + [model_bundle["models"][n].predict(x) for n in models[1:]]
        )
        return np.clip(m @ w, *BOUNDS)

    report["official_val"] = extended_metrics(yv, predict(xv), vcells)
    test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
    xt, _ = feature_matrix(test)
    save_submission(
        pl.DataFrame({"fragment_id": test["fragment_id"], "soh_pred": predict(xt)}),
        out / "submission.csv",
    )
    dump(out / "metrics.json", report)
    print(report["weights"], report["official_val"], flush=True)


if __name__ == "__main__":
    main()
