"""Evaluate fold-local interpolation of compatible charge windows."""

from __future__ import annotations

from augmentation.curves import interpolate
from run import (
    HERE,
    ROOT,
    extended_metrics,
    feature_matrix,
    groups,
    make_model,
    np,
    pl,
    splits,
)


def main() -> None:
    """Evaluate interpolation-based augmentation on held-out groups."""
    out = HERE / "reports/interpolation"
    out.mkdir(parents=True, exist_ok=True)
    f = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(f)
    y = f["soh"].to_numpy()
    cells, _, _ = groups(f)
    rows = []
    for name, tr, te in splits(f, grouped=True):
        if name not in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "cells/1"):
            continue
        for n in (1000, 5000):
            batch = interpolate(f[tr], n, 42)
            assert not set(batch.parents) & set(cells[te])
            sx, _ = feature_matrix(batch.frame)
            batch.frame.select(
                "fragment_id",
                "parent_cell_id",
                "parent_fragment_id",
                "second_parent_fragment_id",
                "soh",
            ).write_parquet(out / f"{name.replace('/', '_')}_{n}.parquet")
            model = make_model(
                "xgboost",
                dict(n_estimators=120, max_depth=4, learning_rate=0.06, reg_lambda=3),
                2,
            ).fit(
                np.vstack([x[tr], sx]),
                np.r_[y[tr], batch.frame["soh"].to_numpy()],
                sample_weight=np.r_[np.ones(len(tr)), np.full(n, 0.25)],
            )
            row = dict(
                fold=name,
                count=n,
                distinct_parents=float(
                    (
                        batch.frame["parent_fragment_id"]
                        != batch.frame["second_parent_fragment_id"]
                    ).mean()
                ),
                **extended_metrics(y[te], model.predict(x[te]), cells[te]),
            )
            rows.append(row)
            print(name, n, round(row["cell_mae"], 3), flush=True)
    pl.DataFrame(rows).write_csv(out / "metrics.csv")


if __name__ == "__main__":
    main()
