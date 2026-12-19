"""Nested group calibration of convex and OOD-gated blends with preset base learners."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    StandardScaler,
    dump,
    extended_metrics,
    feature_matrix,
    fit_original,
    groups,
    json,
    make_model,
    minimize,
    np,
    pl,
    predict_original,
    splits,
    time,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors


def main() -> None:
    """Evaluate ensemble calibration in nested grouped folds."""
    out = HERE / "reports/nested_balanced"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, shape = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    domains = np.char.add(np.char.add(source, "/"), chem)
    selection = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))

    def fit_predict(tr: np.ndarray, te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bundle = fit_original(x[tr], y[tr], cells[tr], domains[tr], shape, selection)
        models = [
            make_model(
                "catboost",
                dict(iterations=100, depth=4, learning_rate=0.07, loss_function="RMSE"),
                2,
            ),
            make_model(
                "xgboost",
                dict(n_estimators=120, max_depth=4, learning_rate=0.06, reg_lambda=3),
                2,
            ),
            make_model("extra", {}, 2),
        ]
        preds = [predict_original(bundle, x[te])]
        for model in models:
            model.fit(x[tr], y[tr])
            preds.append(model.predict(x[te]))
        scaler = StandardScaler().fit(x[tr])
        a, b = scaler.transform(x[tr]), scaler.transform(x[te])
        nn = NearestNeighbors(n_neighbors=5).fit(a)
        distance = nn.kneighbors(b)[0].mean(axis=1) / np.sqrt(a.shape[1])
        return np.clip(np.column_stack(preds), *BOUNDS), distance

    def calibrate(tr: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, Any]:
        matrix = np.empty((len(tr), 4))
        distance = np.empty(len(tr))
        for a, b in GroupKFold(3, shuffle=True, random_state=42).split(x[tr], y[tr], cells[tr]):
            assert not set(cells[tr[a]]) & set(cells[tr[b]])
            matrix[b], distance[b] = fit_predict(tr[a], tr[b])

        def loss(pred: np.ndarray) -> float:
            m = extended_metrics(y[tr], pred, cells[tr])
            return m["cell_mae"] + 0.4 * m["aged_cell_mae"] + 0.15 * m["p95"]

        def optimize(fn: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
            r = minimize(
                lambda w: loss(fn(w)),
                np.ones(n) / n,
                method="SLSQP",
                bounds=[(0, 1)] * n,
                constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
            )
            w = np.clip(r.x, 0, 1)
            return w / w.sum()

        w = optimize(lambda w: matrix @ w, 4)
        gated = []
        for tau in (0.2, 0.5, 1.0, 2.0, 5.0):
            gate = np.exp(-distance / tau)
            gw = optimize(lambda w, gate=gate: matrix[:, 0] + gate * (matrix @ w - matrix[:, 0]), 4)
            gated.append((loss(matrix[:, 0] + gate * (matrix @ gw - matrix[:, 0])), tau, gw))
        _, tau, gw = min(gated, key=lambda a: a[0])
        stack = Ridge(alpha=1).fit(matrix, y[tr])
        return w, tau, gw, stack

    rows = []
    oof = []
    for f, tr, te in splits(frame, grouped=True):
        if f.startswith("source/") and f != "source/sandia":
            continue
        start = time.perf_counter()
        w, tau, gw, stack = calibrate(tr)
        matrix, distance = fit_predict(tr, te)
        blend = {
            "original": matrix[:, 0],
            "simple": matrix.mean(axis=1),
            "convex": matrix @ w,
            "adaptive": matrix[:, 0] + np.exp(-distance / tau) * (matrix @ gw - matrix[:, 0]),
            "stacking": stack.predict(matrix),
        }
        for name, pred in blend.items():
            rows.append(
                dict(
                    fold=f,
                    model=name,
                    seconds=time.perf_counter() - start,
                    **extended_metrics(y[te], pred, cells[te]),
                )
            )
            oof.append(
                pl.DataFrame(
                    {
                        "fold": [f] * len(te),
                        "model": [name] * len(te),
                        "cell_id": cells[te],
                        "actual": y[te],
                        "prediction": np.clip(pred, *BOUNDS),
                    }
                )
            )
        dump(
            out / f"{f.replace('/', '_')}_weights.json",
            {
                "convex": w.tolist(),
                "adaptive": gw.tolist(),
                "tau": tau,
                "stack_coefficients": stack.coef_.tolist(),
            },
        )
        pl.DataFrame(rows).write_csv(out / "metrics.csv")
        pl.concat(oof).write_parquet(out / "oof_predictions.parquet")
        print(
            f,
            [
                (n, round(extended_metrics(y[te], p, cells[te])["cell_mae"], 3))
                for n, p in blend.items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
