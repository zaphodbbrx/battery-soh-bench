"""Official evaluation breakdowns and summary plots."""

from __future__ import annotations

from run import (
    HERE,
    ROOT,
    argparse,
    extended_metrics,
    np,
    pl,
)

from bsb.eval import _metrics
from experiments.visualization.plots import make_figures


def main() -> None:
    """Compute group-level metrics and diagnostic figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    args = parser.parse_args()
    out = HERE / "reports" / args.mode
    p = pl.read_parquet(out / "official_predictions.parquet")
    v = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    p = p.join(
        v.select("fragment_id", "v_start", "v_end", "temperature", "current"),
        on="fragment_id",
    )
    c = np.array(p["cell_id"].to_list())
    y = p["actual"].to_numpy()
    source = np.array([i.split("_", 1)[0].lower() for i in c])
    chem = np.array([i.split("_")[2].upper() if i.startswith("sandia_rd_") else "LCO" for i in c])
    bands = np.digitize(y, [0.6, 0.7, 0.8, 0.9, 1.0])
    groups = {"source": source, "chemistry": chem, "cell": c, "soh_band": bands}
    models = [
        n
        for n in p.columns
        if n
        not in (
            "fragment_id",
            "cell_id",
            "actual",
            "v_start",
            "v_end",
            "temperature",
            "current",
        )
    ]
    rows = []
    official = []
    for name in models:
        predicted = p[name].to_numpy()
        o = _metrics(pl.DataFrame({"soh": y, "soh_pred": predicted}))
        official.append(dict(model=name, **o))
        for group, labels in groups.items():
            for label in np.unique(labels):
                mask = labels == label
                res = extended_metrics(y[mask], predicted[mask], c[mask])
                rows.append(
                    dict(
                        model=name,
                        group=group,
                        label=str(label),
                        overprediction_rate=float(np.mean(predicted[mask] > y[mask])),
                        **res,
                    )
                )
    pl.DataFrame(rows).write_csv(out / "group_metrics.csv")
    pl.DataFrame(official).write_csv(out / "official_function_check.csv")
    best = pl.read_csv(out / "leaderboard.csv")["model"][0]
    p.with_columns((pl.col(best) - pl.col("actual")).abs().alias("absolute_error")).select(
        "fragment_id", "cell_id", "actual", best, "absolute_error"
    ).sort("absolute_error", descending=True).head(30).write_csv(out / "outliers.csv")
    make_figures(HERE / "reports", args.mode)


if __name__ == "__main__":
    main()
