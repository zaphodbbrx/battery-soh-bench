"""Диагностика распределения test-предсказаний по группам (LFP? / main?)."""
import numpy as np
import polars as pl

sub = pl.read_csv("submissions/dreamteam/submission.csv")
test = pl.read_parquet("data/fragments/test_unlabeled.parquet")
df = test.select("fragment_id", "v_start", "v_end").join(sub, on="fragment_id")

vc = (df["v_start"] + df["v_end"]) / 2
df = df.with_columns(pl.Series("v_center", vc.to_numpy()))
df = df.with_columns(
    pl.when(pl.col("v_center") < 3.45).then(pl.lit("LFP?"))
      .otherwise(pl.lit("main?")).alias("chem_guess")
)

print(df.group_by("chem_guess").agg(
    pl.len().alias("n"),
    pl.col("soh_pred").mean().alias("mean"),
    pl.col("soh_pred").quantile(0.10).alias("p10"),
    pl.col("soh_pred").quantile(0.50).alias("p50"),
    pl.col("soh_pred").quantile(0.90).alias("p90"),
))
