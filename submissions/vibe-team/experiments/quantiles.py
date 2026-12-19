"""Quantile regression and group-disjoint calibration, with measured coverage."""

from __future__ import annotations

from run import (
    BOUNDS,
    HERE,
    ROOT,
    GroupShuffleSplit,
    dump,
    feature_matrix,
    groups,
    make_model,
    np,
    pl,
)


def main() -> None:
    """Fit quantile regressors and evaluate interval coverage."""
    out = HERE / "reports/uncertainty"
    out.mkdir(parents=True, exist_ok=True)
    t = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    v = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    x, _ = feature_matrix(t)
    xv, _ = feature_matrix(v)
    y = t["soh"].to_numpy()
    yv = v["soh"].to_numpy()
    cells, _, _ = groups(t)
    vc = np.asarray(v["cell_id"].to_list())
    tr, ca = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(x, y, cells))
    assert not set(cells[tr]) & set(cells[ca])
    models = []
    for quantile in (0.05, 0.5, 0.95):
        model = make_model(
            "catboost",
            dict(
                iterations=200,
                depth=4,
                learning_rate=0.06,
                loss_function=f"Quantile:alpha={quantile}",
            ),
            2,
        )
        model.fit(x[tr], y[tr])
        models.append(model)

    def bounds(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.sort(np.column_stack([m.predict(a) for m in models]), axis=1)
        return p[:, 0], p[:, 1], p[:, 2]

    lo, _, hi = bounds(x[ca])
    scores = np.maximum.reduce([lo - y[ca], y[ca] - hi, np.zeros(len(ca))])
    groupmax = np.array([scores[cells[ca] == c].max() for c in np.unique(cells[ca])])

    def q(s: np.ndarray) -> float:
        return float(np.quantile(s, min(1, np.ceil((len(s) + 1) * 0.9) / len(s)), method="higher"))

    lo, _mid, hi = bounds(xv)
    result = {}
    for label, r in [
        ("raw_quantiles", 0),
        ("window_calibrated", q(scores)),
        ("cell_max_calibrated", q(groupmax)),
    ]:
        a = np.clip(lo - r, *BOUNDS)
        b = np.clip(hi + r, *BOUNDS)
        hit = (a <= yv) & (yv <= b)
        result[label] = {
            "coverage": float(hit.mean()),
            "mean_width_pp": float(100 * (b - a).mean()),
            "cell_all_windows_coverage": float(
                np.mean([hit[vc == c].all() for c in np.unique(vc)])
            ),
            "calibration_margin_pp": 100 * r,
            "coverage_by_cell": {c: float(hit[vc == c].mean()) for c in np.unique(vc)},
        }
    dump(out / "metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
