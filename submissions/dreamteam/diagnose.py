"""Проверка состава групп и распределения прогнозов на неразмеченной партии."""

import polars as pl
from curves import HERE, load

test = load("test")
submission = pl.read_csv(HERE / "submission.csv")
df = test.join(submission, on="fragment_id", validate="1:1").with_columns(
    pl.col("current").list.mean().alias("amps")
)
if df.height != test.height or df.height != submission.height:
    raise ValueError("Mismatched fragment IDs")

print(
    df.group_by(
        pl.when(pl.col("amps") < 1)
        .then(pl.lit("0.55 A"))
        .when(pl.col("amps") < 1.55)
        .then(pl.lit("1.50 A"))
        .otherwise(pl.lit("1.62 A"))
        .alias("group")
    )
    .agg(
        pl.len().alias("n"),
        (pl.col("v_end") < 3.7).sum().alias("old_lfp"),
        pl.col("soh_pred").mean().alias("mean"),
        pl.col("soh_pred").quantile(0.10).alias("p10"),
        pl.col("soh_pred").median().alias("p50"),
        pl.col("soh_pred").quantile(0.90).alias("p90"),
    )
    .sort("group")
)
