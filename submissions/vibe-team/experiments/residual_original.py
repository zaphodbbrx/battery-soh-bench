"""Learn correction to cross-fitted original SVR residuals; outer cells untouched."""

from __future__ import annotations

from typing import Any

from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    GroupKFold,
    StandardScaler,
    dump,
    extended_metrics,
    feature_matrix,
    fit_original,
    groups,
    joblib,
    json,
    make_model,
    np,
    objective_score,
    pl,
    predict_original,
    splits,
)
from sklearn.neighbors import NearestNeighbors


def main() -> None:
    """Evaluate cross-fitted residual corrections to the original ensemble."""
    out = HERE / "reports/residual_original"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, shape = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    domains = np.char.add(np.char.add(source, "/"), chem)
    selection = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))

    def fit_base(tr: np.ndarray) -> dict[str, Any]:
        return fit_original(x[tr], y[tr], cells[tr], domains[tr], shape, selection)

    def learn(tr: np.ndarray) -> tuple[Any, dict[str, Any], Any, Any]:
        base_oof = np.empty(len(tr))
        for a, b in GroupKFold(3, shuffle=True, random_state=42).split(x[tr], y[tr], cells[tr]):
            base_oof[b] = predict_original(fit_base(tr[a]), x[tr[b]])
        residual = y[tr] - base_oof
        features = np.column_stack([x[tr], base_oof])
        models = {}
        for name, p in [
            (
                "catboost",
                dict(iterations=100, depth=3, learning_rate=0.04, l2_leaf_reg=10),
            ),
            (
                "xgboost",
                dict(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.04,
                    reg_lambda=10,
                    min_child_weight=5,
                ),
            ),
        ]:
            models[name] = make_model(name, p, 2).fit(features, residual)
        scaler = StandardScaler().fit(x[tr])
        nn = NearestNeighbors(n_neighbors=5).fit(scaler.transform(x[tr]))
        return fit_base(tr), models, scaler, nn

    def variants(
        bundle: tuple[Any, dict[str, Any], Any, Any], xt: np.ndarray
    ) -> dict[str, np.ndarray]:
        base, models, scaler, nn = bundle
        pred = predict_original(base, xt)
        d = nn.kneighbors(scaler.transform(xt))[0].mean(axis=1) / np.sqrt(xt.shape[1])
        f = np.column_stack([xt, pred])
        result = {"original": pred}
        for name, m in models.items():
            correction = np.clip(m.predict(f), -0.04, 0.04)
            for k in (0.25, 0.5, 1.0):
                result[f"{name}_{k}"] = np.clip(pred + k * correction, *BOUNDS)
                result[f"{name}_{k}_ood"] = np.clip(
                    pred + k * np.exp(-d / 0.5) * correction, *BOUNDS
                )
        return result

    rows = []
    fs = {}
    for name, tr, te in splits(frame, grouped=True):
        p = variants(learn(tr), x[te])
        fs[name] = p
        for m, pred in p.items():
            rows.append(dict(fold=name, model=m, **extended_metrics(y[te], pred, cells[te])))
        pl.DataFrame(rows).write_csv(out / "metrics.csv")
        print(name, flush=True)
    metric_map = {
        m: {r["fold"]: r for r in rows if r["model"] == m} for m in next(iter(fs.values()))
    }
    base = metric_map["original"]
    ranked = sorted(metric_map, key=lambda m: objective_score(metric_map[m]))
    safe = [
        m
        for m in ranked
        if all(
            metric_map[m][f][k] <= base[f][k] + 1e-8
            for f, k in [
                ("chem/NCA", "cell_mae"),
                ("chem/NMC", "cell_mae"),
                ("chem/NCA", "aged_cell_mae"),
                ("source/sandia", "aged_cell_mae"),
            ]
        )
    ]
    selected = safe[0] if safe else "original"
    bundle = learn(np.arange(len(y)))
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    xv, _ = feature_matrix(val)
    yv = val["soh"].to_numpy()
    vcells = np.asarray(val["cell_id"].to_list())
    pred = variants(bundle, xv)
    report = {
        "selected_by_constraints": selected,
        "ranking": ranked,
        "official_val": {n: extended_metrics(yv, p, vcells) for n, p in pred.items()},
    }
    dump(out / "official.json", report)
    joblib.dump(bundle, out / "models.joblib", compress=3)
    print(selected, report["official_val"][selected], flush=True)


if __name__ == "__main__":
    main()
