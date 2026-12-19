"""Screen continuous resampling and weighted SVR preprocessing."""

from __future__ import annotations

from augmentation.resampling import resample
from run import (
    HERE,
    ROOT,
    StandardScaler,
    extended_metrics,
    feature_matrix,
    groups,
    make_model,
    np,
    pl,
    splits,
    time,
    weights,
)
from sklearn.svm import SVR


def whitened(
    xtr: np.ndarray, xte: np.ndarray, w: np.ndarray, whiten: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Apply fold-local weighted scaling and optional whitening."""
    scaler = StandardScaler().fit(xtr, sample_weight=w)
    a, b = scaler.transform(xtr), scaler.transform(xte)
    if whiten:
        cov = (a.T * w) @ a / w.sum()
        values, vectors = np.linalg.eigh(cov)
        transform = vectors / np.sqrt(np.maximum(values, 0.05))
        a, b = a @ transform, b @ transform
    return a, b


def main() -> None:
    """Compare resampling and weighted SVR preprocessing."""
    out = HERE / "reports/resampling"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    domains = np.char.add(np.char.add(source, "/"), chem)
    specs = [
        "oversample",
        "undersample",
        "smoter",
        "smogn",
        "svr_unweighted",
        "svr_weighted",
        "svr_whitened",
    ]
    rows = []
    for method in specs:
        for f, tr, te in splits(frame, grouped=True):
            start = time.perf_counter()
            a, b = x[tr], x[te]
            yt = y[tr]
            if method.startswith("svr"):
                w = weights(
                    yt,
                    cells[tr],
                    chem[tr],
                    source[tr],
                    "combined" if method != "svr_unweighted" else "none",
                    0.5,
                )
                a, b = whitened(a, b, w, method == "svr_whitened")
                model = SVR(C=1, epsilon=0.015, gamma="scale").fit(a, yt, sample_weight=w)
            else:
                sx, sy, p1, p2 = resample(a, yt, cells[tr], domains[tr], method, 42)
                assert not (set(cells[tr[p1]]) | set(cells[tr[p2]])) & set(cells[te])
                pl.DataFrame(
                    {
                        "parent_a": frame["fragment_id"][tr[p1]],
                        "parent_b": frame["fragment_id"][tr[p2]],
                        "soh": sy,
                    }
                ).write_parquet(out / f"{method}_{f.replace('/', '_')}_provenance.parquet")
                if method == "undersample":
                    a, yt = sx, sy
                else:
                    a, yt = np.vstack([a, sx]), np.r_[yt, sy]
                model = make_model(
                    "xgboost",
                    dict(n_estimators=120, max_depth=4, learning_rate=0.06, reg_lambda=3),
                    2,
                ).fit(a, yt)
            result = dict(
                method=method,
                fold=f,
                seconds=time.perf_counter() - start,
                **extended_metrics(y[te], model.predict(b), cells[te]),
            )
            rows.append(result)
            pl.DataFrame(rows).write_csv(out / "metrics.csv")
            print(method, f, round(result["cell_mae"], 3), flush=True)


if __name__ == "__main__":
    main()
