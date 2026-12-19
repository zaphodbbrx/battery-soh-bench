"""Budgeted Gaussian-process regression on fold-local PCA coordinates."""

from __future__ import annotations

from run import (
    HERE,
    ROOT,
    StandardScaler,
    extended_metrics,
    feature_matrix,
    groups,
    np,
    pl,
    splits,
    threadpool_limits,
    time,
)
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel


def main() -> None:
    """Evaluate Gaussian process regression with a fixed kernel."""
    out = HERE / "reports/gpr"
    out.mkdir(parents=True, exist_ok=True)
    t = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(t)
    y = t["soh"].to_numpy()
    cells, _, _ = groups(t)
    rows = []
    with threadpool_limits(limits=2):
        for name, tr, te in splits(t, grouped=True):
            start = time.perf_counter()
            scale = StandardScaler().fit(x[tr])
            a, b = scale.transform(x[tr]), scale.transform(x[te])
            pca = PCA(n_components=15, random_state=42).fit(a)
            a, b = pca.transform(a), pca.transform(b)
            # Fixed kernel to avoid repeated O(n^3) optimization.
            model = GaussianProcessRegressor(
                kernel=ConstantKernel(0.02) * RBF(3.0) + WhiteKernel(0.001),
                optimizer=None,
                normalize_y=True,
                random_state=42,
            ).fit(a, y[tr])
            pred, sigma = model.predict(b, return_std=True)
            rows.append(
                dict(
                    fold=name,
                    seconds=time.perf_counter() - start,
                    coverage=float(np.mean(abs(pred - y[te]) <= 1.645 * sigma)),
                    width_pp=float(329 * sigma.mean()),
                    **extended_metrics(y[te], pred, cells[te]),
                )
            )
            print(name, round(rows[-1]["cell_mae"], 3), flush=True)
            pl.DataFrame(rows).write_csv(out / "metrics.csv")


if __name__ == "__main__":
    main()
