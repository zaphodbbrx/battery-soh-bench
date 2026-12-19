"""Paired cell-cluster bootstrap for MAE, P95, Cell MAE and Aged Cell MAE."""

from __future__ import annotations

from run import (
    HERE,
    json,
    np,
    pl,
)


def main() -> None:
    """Compare selected and STANDARD predictions using paired cell bootstrap."""
    root = HERE / "reports"
    out = root / "final"
    selected = json.loads((out / "selection.json").read_text())["selected_by_train_oof"]
    mode = selected["mode"]
    data = pl.read_parquet(root / mode / "official_predictions.parquet")
    comp = pl.read_parquet(root / "components/component_predictions.parquet").filter(
        pl.col("fold") == "official_val"
    )
    y = data["actual"].to_numpy()
    cells = data["cell_id"].to_numpy()
    baseline = data["original"].to_numpy()
    error0 = abs(baseline - y) * 100
    cfg = json.loads((out / "metadata.json").read_text())
    weights = cfg["weights"]
    pred = np.zeros(len(y))
    for name, w in weights.items():
        if w < 1e-10:
            continue
        if name in ("v1", "svr", "gain", "residual", "balanced"):
            part = comp.filter(pl.col("model") == name)
            assert np.allclose(part["actual"].to_numpy(), y)
            p = part["prediction"].to_numpy()
        else:
            p = data[name].to_numpy()
        pred += w * p
    targets = {
        "selected": pred,
        "standard_screen": pl.read_parquet(root / "standard/official_predictions.parquet")[
            "catboost+xgboost+original"
        ].to_numpy(),
    }
    unique = np.unique(cells)
    groups = [np.flatnonzero(cells == c) for c in unique]
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(unique), (2000, len(unique)))

    def delta(error: np.ndarray, idxs: np.ndarray) -> list[float]:
        indices = np.concatenate([groups[i] for i in idxs])
        d = error - error0
        aged = [groups[i][y[groups[i]] < 0.9] for i in idxs]
        aged = [x for x in aged if len(x)]
        return [
            float(d[indices].mean()),
            float(np.quantile(error[indices], 0.95) - np.quantile(error0[indices], 0.95)),
            float(np.mean([d[groups[i]].mean() for i in idxs])),
            float(np.mean([d[i].mean() for i in aged])) if aged else np.nan,
        ]

    rows = []
    for name, p in targets.items():
        e = abs(p - y) * 100
        point = delta(e, np.arange(len(unique)))
        b = np.array([delta(e, s) for s in samples])
        lo, hi = np.nanquantile(b, [0.025, 0.975], axis=0)
        for k, m in enumerate(["MAE", "P95", "Cell MAE", "Aged Cell MAE"]):
            rows.append(
                dict(
                    model=name,
                    metric=m,
                    difference_pp=point[k],
                    ci_low_pp=lo[k],
                    ci_high_pp=hi[k],
                )
            )
    pl.DataFrame(rows).write_csv(out / "bootstrap.csv")
    print(pl.DataFrame(rows).write_csv(), flush=True)


if __name__ == "__main__":
    main()
