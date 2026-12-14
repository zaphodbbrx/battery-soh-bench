# submissions/dreamteam/diagnose_lfp.py
import numpy as np
import polars as pl
from bsb.config import load_config

cfg = load_config()
val = pl.read_parquet(cfg.paths.fragments_path("val", labeled=True))

print("val cell_id sample:")
print(val.select("cell_id").unique().sort("cell_id").head(30))

# Попробуем извлечь префикс химии из cell_id
val = val.with_columns(
    pl.col("cell_id").str.extract(r"^([a-zA-Z]+)", 0).alias("prefix")
)
print("\ncell_id prefixes:")
print(val.group_by("prefix").len().sort("prefix"))

# Сравним два правила классификации LFP
val = val.with_columns(
    (pl.col("v_end") < 3.7).alias("is_lfp_v_end"),
    ((pl.col("v_start") + pl.col("v_end")) / 2 < 3.45).alias("is_lfp_v_center"),
)
print("\nclassification distribution:")
print(val.group_by(["is_lfp_v_end", "is_lfp_v_center"]).len())

# Если префикс содержит nmc/nca/lfp — сводка
if val["prefix"].str.to_lowercase().is_in(["snl_nmc", "snl_nca", "snl_lfp",
                                             "nmc", "nca", "lfp"]).any():
    print("\nchem × classification:")
    print(val.group_by(["prefix", "is_lfp_v_end"]).len().sort("prefix"))
