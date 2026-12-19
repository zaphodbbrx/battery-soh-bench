"""Limited-budget screening of balance, curve noise and physical synthesis."""

from __future__ import annotations

from augmentation.curves import augment
from augmentation.physical import physical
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
    time,
    weights,
)


def main() -> None:
    """Evaluate balance and curve augmentation in training-only folds."""
    out = HERE / "reports/augmentation"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    folds = [
        f
        for f in splits(frame, grouped=True)
        if f[0] in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "cells/1")
    ]
    params = {
        "n_estimators": 120,
        "max_depth": 4,
        "learning_rate": 0.06,
        "reg_lambda": 3,
    }
    specs = [
        (m, 0, 1.0) for m in ["none", "cell", "chemistry", "source", "soh", "density", "combined"]
    ]
    specs += [("augment", n, 0.25) for n in (1000, 5000, 10000, 20000, 50000)]
    specs += [("augment", 5000, w) for w in (0.1, 0.5, 1.0)]
    specs += [
        ("physical", 1000, 0.25),
        ("physical", 5000, 0.25),
        ("physical_only", 5000, 1.0),
    ]
    path = out / "screen.csv"
    rows = pl.read_csv(path).to_dicts() if path.exists() else []
    completed = {(r["method"], r["count"], r["synthetic_weight"], r["fold"]) for r in rows}
    for method, n, sw in specs:
        for f, tr, te in folds:
            if (method, n, sw, f) in completed:
                continue
            start = time.perf_counter()
            xt, yt = x[tr], y[tr]
            w = weights(yt, cells[tr], chem[tr], source[tr], method if n == 0 else "none")
            if n:
                batches = []
                targets = []
                provenance = []
                for i in range(0, n, 2000):
                    gen = augment if method == "augment" else physical
                    batch = gen(frame[tr], min(n - i, 2000), 42 + i)
                    assert not set(batch.parents) & set(cells[te])
                    bx, _ = feature_matrix(batch.frame)
                    batches.append(bx)
                    targets.append(batch.frame["soh"].to_numpy())
                    provenance.append(
                        batch.frame.select(
                            "fragment_id",
                            "parent_cell_id",
                            "parent_fragment_id",
                            "generator",
                            "soh",
                        )
                    )
                pl.concat(provenance).write_parquet(
                    out / f"{method}_{n}_{sw}_{f.replace('/', '_')}_provenance.parquet"
                )
                sx, sy = np.vstack(batches), np.concatenate(targets)
                if method == "physical_only":
                    xt, yt, w = sx, sy, np.ones(n)
                else:
                    xt, yt, w = (
                        np.vstack([xt, sx]),
                        np.r_[yt, sy],
                        np.r_[w, np.full(n, sw)],
                    )
            model = make_model("xgboost", params, 2).fit(xt, yt, sample_weight=w)
            row = dict(
                method=method,
                count=n,
                synthetic_weight=sw,
                fold=f,
                seconds=time.perf_counter() - start,
                **extended_metrics(y[te], model.predict(x[te]), cells[te]),
            )
            rows.append(row)
            pl.DataFrame(rows).write_csv(path)
            print(method, n, sw, f, round(row["cell_mae"], 3), flush=True)


if __name__ == "__main__":
    main()
