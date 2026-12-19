"""Independent synthetic stress tests and physical pretraining transfer."""

from __future__ import annotations

from augmentation.curves import augment
from augmentation.physical import physical
from run import (
    HERE,
    ROOT,
    dump,
    extended_metrics,
    feature_matrix,
    groups,
    joblib,
    make_model,
    pl,
    predict_original,
    splits,
)


def main() -> None:
    """Evaluate independent stress samples and pretraining transfer."""
    out = HERE / "reports/stress"
    out.mkdir(parents=True, exist_ok=True)
    train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    x, _ = feature_matrix(train)
    cells, _, _ = groups(train)
    y = train["soh"].to_numpy()
    bundle = joblib.load(HERE / "reports/quick/models.joblib")
    rank = pl.read_csv(HERE / "reports/quick/leaderboard.csv")
    best = rank["model"][0]
    results = {}
    for name, generator in [
        ("shape_noise", augment),
        ("physical_assumptions", physical),
    ]:
        batch = generator(val, 1000, 20261218)
        assert not set(batch.parents) & set(cells)
        batch.frame.write_parquet(out / f"{name}.parquet")
        xt, _ = feature_matrix(batch.frame)
        yt = batch.frame["soh"].to_numpy()
        pred = {
            "original": predict_original(bundle["original"], xt),
            **{n: m.predict(xt) for n, m in bundle["models"].items()},
        }
        for n, p in bundle["params"].items():
            if "components" in p:
                pred[n] = sum(
                    w * pred[c] for c, w in zip(p["components"], p["weights"], strict=False)
                )
        results[name] = {
            n: extended_metrics(yt, p, batch.parents)
            for n, p in pred.items()
            if n in ("original", best, "catboost", "xgboost")
        }
    dump(out / "stress_metrics.json", results)
    rows = []
    params = dict(n_estimators=100, max_depth=4, learning_rate=0.06, reg_lambda=3)
    for f, tr, te in splits(train, grouped=True):
        if f not in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "cells/1"):
            continue
        for method in ("real_only", "pretrain_1000", "pretrain_5000"):
            if method == "real_only":
                model = make_model("xgboost", params, 2).fit(x[tr], y[tr])
            else:
                count = int(method.split("_")[-1])
                synthetic = physical(train[tr], count, 42)
                assert not set(synthetic.parents) & set(cells[te])
                sx, _ = feature_matrix(synthetic.frame)
                sy = synthetic.frame["soh"].to_numpy()
                first = make_model("xgboost", params, 2).fit(sx, sy)
                model = make_model("xgboost", params, 2).fit(
                    x[tr], y[tr], xgb_model=first.get_booster()
                )
                synthetic.frame.select(
                    "fragment_id",
                    "parent_fragment_id",
                    "parent_cell_id",
                    "generator",
                    "soh",
                ).write_parquet(out / f"{method}_{f.replace('/', '_')}_provenance.parquet")
            rows.append(
                dict(
                    method=method,
                    fold=f,
                    **extended_metrics(y[te], model.predict(x[te]), cells[te]),
                )
            )
            print(method, f, round(rows[-1]["cell_mae"], 3), flush=True)
    pl.DataFrame(rows).write_csv(out / "pretraining.csv")


if __name__ == "__main__":
    main()
