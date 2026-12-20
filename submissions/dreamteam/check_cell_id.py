"""Посмотреть формат cell_id в train и val."""

import polars as pl

from bsb.config import load_config

cfg = load_config()
train = pl.read_parquet(cfg.paths.fragments_path("train", labeled=True))
val = pl.read_parquet(cfg.paths.fragments_path("val", labeled=True))

print("train cell_id sample:")
print(train.select("cell_id").unique().head(30))
print("\nval cell_id sample:")
print(val.select("cell_id").unique().head(30))
