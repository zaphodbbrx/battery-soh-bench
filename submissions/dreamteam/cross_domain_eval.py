# submissions/dreamteam/cross_domain_eval.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from bsb.config import load_config
from bsb.features import window_features
from features_norm import extra_features


def parse_chemistry(cell_id: str) -> str:
    cid = cell_id.lower()
    if "lfp" in cid: return "LFP"
    if "nmc" in cid: return "NMC"
    if "nca" in cid: return "NCA"
    return "LCO"


def build(df, cfg):
    base = window_features(df, cfg)
    ext = extra_features(df, cfg)
    return base.join(ext, on="fragment_id", how="left")


def evaluate(feat_cols, train_df, cfg, tag):
    chem = train_df["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String).to_numpy()
    y = train_df["soh"].to_numpy()
    feats = build(train_df, cfg)
    X = feats.select(feat_cols).to_numpy()

    is_lco = chem == "LCO"
    is_target = np.isin(chem, ["NCA", "NMC"])

    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=cfg.seed,
    )
    model.fit(X[is_lco], y[is_lco])
    pred = model.predict(X[is_target])
    mae = mean_absolute_error(y[is_target], pred) * 100
    print(f"[{tag}] cross-domain LCO→NCA/NMC MAE = {mae:.3f} п.п. (n={is_target.sum()})")
    return mae


cfg = load_config()
train_df = pl.read_parquet(cfg.paths.fragments_path("train", labeled=True))
feats = build(train_df, cfg)

all_feats = [c for c in feats.columns if c.startswith(("f_", "g_"))]
shape_only = [c for c in all_feats if c.startswith("g_")]
shape_plus_env = shape_only + [
    "f_current_mean", "f_current_abs_max", "f_current_std",
    "f_temperature_mean", "f_temperature_std",
]

evaluate(all_feats,     train_df, cfg, "all 49 features")
evaluate(shape_plus_env, train_df, cfg, "shape + env (no v, no q, no raw dqdv)")
evaluate(shape_only,    train_df, cfg, "shape only (g_*)")
