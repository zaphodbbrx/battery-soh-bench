"""Original five blocks and leave-one-component-out metrics."""

from __future__ import annotations

from typing import Any

from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    extended_metrics,
    feature_matrix,
    fit_original,
    groups,
    json,
    np,
    pl,
    splits,
    threadpool_limits,
)


def components(bundle: dict[str, Any], x: np.ndarray) -> dict[str, np.ndarray]:
    """Return clipped predictions of the five original ensemble blocks."""
    extended = bundle["extended"]

    def clip(p: np.ndarray) -> np.ndarray:
        return np.clip(p, *BOUNDS)

    return {
        "v1": clip(bundle["v1"].predict(x[:, : bundle["shape_start"]])),
        "svr": np.mean([clip(m.predict(x)) for m in bundle["models"]], axis=0),
        "gain": np.mean([clip(m.predict(x)) for m in extended.gain], axis=0),
        "residual": clip(extended.residual.predict(x)),
        "balanced": clip(extended.balanced.predict(x)),
    }


def main() -> None:
    """Evaluate each original ensemble component and ablations."""
    out = HERE / "reports/components"
    out.mkdir(parents=True, exist_ok=True)
    train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    x, shape = feature_matrix(train)
    xv, _ = feature_matrix(val)
    y = train["soh"].to_numpy()
    yv = val["soh"].to_numpy()
    cells, source, chem = groups(train)
    domains = np.char.add(np.char.add(source, "/"), chem)
    vc = np.asarray(val["cell_id"].to_list())
    sel = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))
    weights = sel["extended"]["weights"]
    rows = []
    records = []

    def evaluate(
        f: str, bundle: dict[str, Any], a: np.ndarray, b: np.ndarray, c: np.ndarray
    ) -> None:
        """Evaluate the candidate on ordered train-only validation folds."""
        p = components(bundle, a)
        p["original"] = sum(weights[k] * p[k] for k in weights)
        for k, w in weights.items():
            p[f"without_{k}"] = (p["original"] - w * p[k]) / (1 - w)
        for name, pred in p.items():
            rows.append(dict(fold=f, model=name, **extended_metrics(b, pred, c)))
        for name in weights:
            records.append(
                pl.DataFrame(
                    {
                        "fold": [f] * len(b),
                        "model": [name] * len(b),
                        "cell_id": c,
                        "actual": b,
                        "prediction": p[name],
                    }
                )
            )

    with threadpool_limits(limits=2):
        for f, tr, te in splits(train, grouped=True):
            evaluate(
                f,
                fit_original(x[tr], y[tr], cells[tr], domains[tr], shape, sel),
                x[te],
                y[te],
                cells[te],
            )
        evaluate("official_val", fit_original(x, y, cells, domains, shape, sel), xv, yv, vc)
    pl.DataFrame(rows).write_csv(out / "metrics.csv")
    pred = pl.concat(records)
    pred.write_parquet(out / "component_predictions.parquet")
    valpred = pred.filter(pl.col("fold") == "official_val")
    errors = np.stack(
        [valpred.filter(pl.col("model") == name)["prediction"].to_numpy() - yv for name in weights]
    )
    corr = np.corrcoef(errors)
    pl.DataFrame(
        {"model": list(weights), **{n: corr[:, i] for i, n in enumerate(weights)}}
    ).write_csv(out / "component_error_correlations.csv")
    print(
        pl.DataFrame(rows)
        .filter(pl.col("fold") == "official_val")
        .select("model", "window_mae", "p95")
        .write_csv(),
        flush=True,
    )


if __name__ == "__main__":
    main()
