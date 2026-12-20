"""Диагностика классификации химии по cell_id и правилу v_end."""

import polars as pl

from bsb.config import load_config

cfg = load_config()
val = pl.read_parquet(cfg.paths.fragments_path("val", labeled=True))

print("val cell_id sample:")
print(val.select("cell_id").unique().sort("cell_id").head(30))

# Извлечь префикс из cell_id
val = val.with_columns(pl.col("cell_id").str.extract(r"^([a-zA-Z]+)", 0).alias("prefix"))
print("\ncell_id prefixes:")
print(val.group_by("prefix").len().sort("prefix"))

# Сравнить два правила классификации LFP
val = val.with_columns(
    (pl.col("v_end") < 3.7).alias("is_lfp_v_end"),
    ((pl.col("v_start") + pl.col("v_end")) / 2 < 3.45).alias("is_lfp_v_center"),
)
print("\nclassification distribution:")
print(val.group_by(["is_lfp_v_end", "is_lfp_v_center"]).len())

# Если префиксы содержат химию — сводка по правилу v_end
chem_map = {
    "calce": "LCO",
    "oxford": "LCO",
    "sandia": "SANDIA",  # детализируем ниже по подстроке
}
val = val.with_columns(
    pl.when(pl.col("cell_id").str.to_lowercase().str.contains("lfp"))
    .then(pl.lit("LFP"))
    .when(pl.col("cell_id").str.to_lowercase().str.contains("nmc"))
    .then(pl.lit("NMC"))
    .when(pl.col("cell_id").str.to_lowercase().str.contains("nca"))
    .then(pl.lit("NCA"))
    .when(pl.col("cell_id").str.to_lowercase().str.contains("lco"))
    .then(pl.lit("LCO"))
    .when(pl.col("cell_id").str.to_lowercase().str.contains("oxford"))
    .then(pl.lit("LCO"))
    .when(pl.col("cell_id").str.to_lowercase().str.contains("calce"))
    .then(pl.lit("LCO"))
    .otherwise(pl.lit("UNKNOWN"))
    .alias("chemistry")
)
print("\nchemistry × is_lfp_v_end:")
print(val.group_by(["chemistry", "is_lfp_v_end"]).len().sort("chemistry"))

# Проверить, какие ячейки имеют v_end_max < 3.7 (кандидаты в LFP)
per_cell = val.group_by("cell_id").agg(
    pl.col("v_end").max().alias("v_end_max"),
    pl.col("v_end").min().alias("v_end_min"),
    pl.len().alias("n"),
)
print("\nper-cell v_end stats (sorted by v_end_max):")
print(per_cell.sort("v_end_max"))
