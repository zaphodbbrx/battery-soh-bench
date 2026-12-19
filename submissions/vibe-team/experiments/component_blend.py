"""Constrained reweighting of original five components and tree models."""

from __future__ import annotations

from typing import Any

from components import components
from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    argparse,
    dump,
    extended_metrics,
    feature_matrix,
    groups,
    joblib,
    json,
    minimize,
    np,
    objective_score,
    pl,
    save_submission,
    splits,
)


def main() -> None:
    """Optimize convex weights of original and boosting components."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    parser.add_argument("--strict-p95", action="store_true")
    args = parser.parse_args()
    root = HERE / "reports" / args.mode
    out = root / ("component_blend_strict" if args.strict_p95 else "component_blend")
    out.mkdir(parents=True, exist_ok=True)
    train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    _x, _shape = feature_matrix(train)
    y = train["soh"].to_numpy()
    cells, _, _ = groups(train)
    comp = pl.read_parquet(HERE / "reports/components/component_predictions.parquet")
    trees = pl.read_parquet(root / "oof_predictions.parquet")
    sel = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))
    weights = sel["extended"]["weights"]
    names = [*weights, "catboost", "xgboost", "extra"]
    ref = np.array([*weights.values(), 0, 0, 0], dtype=float)
    ref /= ref.sum()
    folds = {}
    matrices = {}
    for f, _, te in splits(train, grouped=True):
        folds[f] = te
        cols = []
        for n in names:
            if n in weights:
                part = comp.filter((pl.col("model") == n) & (pl.col("fold") == f))
                assert np.allclose(part["actual"].to_numpy(), y[te])
                cols.append(part["prediction"].to_numpy())
            else:
                part = trees.filter((pl.col("model") == n) & (pl.col("fold") == f)).sort("row")
                assert np.array_equal(part["row"].to_numpy(), te)
                cols.append(part["prediction"].to_numpy())
        matrices[f] = np.column_stack(cols)

    def evaluate(w: np.ndarray) -> dict[str, dict[str, Any]]:
        """Evaluate the candidate on ordered train-only validation folds."""
        return {f: extended_metrics(y[te], matrices[f] @ w, cells[te]) for f, te in folds.items()}

    baseline = evaluate(ref)
    constraints = [
        ("chem/NCA", "cell_mae"),
        ("chem/NMC", "cell_mae"),
        ("chem/NCA", "aged_cell_mae"),
        ("source/sandia", "aged_cell_mae"),
    ]

    if args.strict_p95:
        constraints += [
            ("chem/NCA", "p95"),
            ("chem/NMC", "p95"),
            ("source/sandia", "p95"),
        ]

    def con(w: np.ndarray) -> np.ndarray:
        m = evaluate(w)
        return np.array([baseline[f][k] - m[f][k] for f, k in constraints])

    def risk(w: np.ndarray) -> float:
        return objective_score(evaluate(w)) + 0.3 * np.sum((w - ref) ** 2)

    result = minimize(
        risk,
        ref,
        method="SLSQP",
        bounds=[(0, 1)] * len(ref),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "ineq", "fun": con},
        ],
        options={"maxiter": 150, "ftol": 1e-8},
    )
    w = np.clip(result.x, 0, 1)
    w /= w.sum()
    if np.min(con(w)) < -1e-5 or risk(w) > risk(ref):
        w = ref
    saved = joblib.load(root / "models.joblib")
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    xv, _ = feature_matrix(val)
    yv = val["soh"].to_numpy()
    vc = np.asarray(val["cell_id"].to_list())

    def matrix(a: np.ndarray) -> np.ndarray:
        p = components(saved["original"], a)
        p.update({n: saved["models"][n].predict(a) for n in names if n not in weights})
        return np.column_stack([p[n] for n in names])

    val_matrix = matrix(xv)
    pred = np.clip(val_matrix @ w, *BOUNDS)
    original = val_matrix @ ref
    unique = np.unique(vc)
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(2000):
        idx = np.concatenate(
            [np.flatnonzero(vc == c) for c in rng.choice(unique, len(unique), replace=True)]
        )
        boot.append(100 * np.mean(abs(pred[idx] - yv[idx]) - abs(original[idx] - yv[idx])))
    report = {
        "weights": dict(zip(names, w.tolist(), strict=False)),
        "original_weights": dict(zip(names, ref.tolist(), strict=False)),
        "score": objective_score(evaluate(w)),
        "original_score": objective_score(baseline),
        "train_folds": evaluate(w),
        "official_val": extended_metrics(yv, pred, vc),
        "mae_difference_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "constraints": {
            f"{f}/{k}": float(v) for (f, k), v in zip(constraints, con(w), strict=False)
        },
    }
    test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
    xt, _ = feature_matrix(test)
    save_submission(
        pl.DataFrame(
            {
                "fragment_id": test["fragment_id"],
                "soh_pred": np.clip(matrix(xt) @ w, *BOUNDS),
            }
        ),
        out / "submission.csv",
    )
    dump(out / "metrics.json", report)
    print(report["weights"], report["official_val"], flush=True)


if __name__ == "__main__":
    main()
