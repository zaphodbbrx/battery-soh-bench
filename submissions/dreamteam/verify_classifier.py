"""Проверка классификатора химии (шаг 3) в изоляции от остальных шагов.

Запуск:
    uv run python submissions/dreamteam/verify_classifier.py

Использует только train.parquet и val.parquet (оба содержат cell_id).
Никакие другие шаги не требуются.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from bsb.config import load_config
from bsb.features import window_features
from features_norm import extra_features


def parse_chemistry(cell_id: str) -> str:
    cid = cell_id.lower()
    if "lfp" in cid: return "LFP"
    if "nmc" in cid: return "NMC"
    if "nca" in cid: return "NCA"
    if "lco" in cid or "oxford" in cid or "calce" in cid: return "LCO"
    return "UNKNOWN"


def build_features(df: pl.DataFrame, cfg) -> pl.DataFrame:
    base = window_features(df, cfg)
    ext = extra_features(df, cfg)
    return base.join(ext, on="fragment_id", how="left")


def make_xy(df: pl.DataFrame, cfg):
    feats = build_features(df, cfg)
    # Shape-признаки: нормированный dQ/dV + границы окна + пара пиков.
    # Это те же признаки, что пойдут в классификатор на тесте.
    shape_cols = [c for c in feats.columns if c.startswith("g_")]
    shape_cols += ["f_v_start", "f_v_end", "f_v_width",
                   "f_dqdv_max", "f_dqdv_min", "f_dqdv_mean", "f_dqdv_std"]
    X = feats.select(shape_cols).to_numpy()
    y = df["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String).to_numpy()
    return X, y, feats


def split_train_by_cell(train: pl.DataFrame, cfg, holdout_frac=0.25):
    """Разбить train по cell_id, стратифицированно по химии."""
    rng = np.random.default_rng(cfg.seed)
    cell_chem = (
        train.group_by("cell_id")
        .agg(pl.col("cell_id").map_elements(parse_chemistry,
                                            return_dtype=pl.String).first().alias("chem"))
    )
    holdout_cells: list[str] = []
    for chem in sorted(cell_chem["chem"].unique().to_list()):
        cells = cell_chem.filter(pl.col("chem") == chem)["cell_id"].to_numpy()
        if len(cells) >= 2:
            n_hold = max(1, int(round(holdout_frac * len(cells))))
            holdout_cells.extend(rng.choice(cells, size=n_hold, replace=False).tolist())
    train_fit = train.filter(~pl.col("cell_id").is_in(holdout_cells))
    train_hold = train.filter(pl.col("cell_id").is_in(holdout_cells))
    return train_fit, train_hold


def routing_metrics(y_true: np.ndarray, y_pred_branch: np.ndarray, label: str):
    """Сколько фрагментов уезжает не в ту ветку.

    y_pred_branch: True = модель отправила в LFP-ветку.
    """
    is_lfp = y_true == "LFP"
    fp = int((y_pred_branch & ~is_lfp).sum())   # NCA/NMC/LCO → LFP
    fn = int((~y_pred_branch & is_lfp).sum())   # LFP → main
    n_main = int((~is_lfp).sum())
    n_lfp = int(is_lfp.sum())
    print(f"\n  {label} routing:")
    print(f"    true LFP: {n_lfp}, true non-LFP: {n_main}")
    print(f"    non-LFP → LFP branch (FP): {fp} "
          f"({fp / max(n_main, 1) * 100:.1f}%)")
    print(f"    LFP → main branch  (FN): {fn} "
          f"({fn / max(n_lfp, 1) * 100:.1f}%)")


def main() -> None:
    cfg = load_config()
    train = pl.read_parquet(cfg.paths.fragments_path("train", labeled=True))
    val = pl.read_parquet(cfg.paths.fragments_path("val", labeled=True))

    # --- 1. Состав химий ---
    train_chem = train["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String)
    val_chem = val["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String)
    print("=== chemistry distribution (fragments) ===")
    print("train:", train_chem.value_counts().sort("count", descending=True).to_dicts())
    print("val  :", val_chem.value_counts().sort("count", descending=True).to_dicts())
    print("\n=== chemistry distribution (cells) ===")
    print("train:", train.group_by("cell_id").agg(
        pl.col("cell_id").map_elements(parse_chemistry, return_dtype=pl.String).first().alias("chem")
    )["chem"].value_counts().to_dicts())
    print("val  :", val.group_by("cell_id").agg(
        pl.col("cell_id").map_elements(parse_chemistry, return_dtype=pl.String).first().alias("chem")
    )["chem"].value_counts().to_dicts())

    # --- 2. Train/holdout split по cell_id ---
    train_fit, train_hold = split_train_by_cell(train, cfg, holdout_frac=0.25)
    print(f"\nfit: {train_fit.height} frags ({train_fit['cell_id'].n_unique()} cells), "
          f"holdout: {train_hold.height} frags ({train_hold['cell_id'].n_unique()} cells)")

    # --- 3. Features ---
    X_fit, y_fit, feat_fit = make_xy(train_fit, cfg)
    X_hold, y_hold, feat_hold = make_xy(train_hold, cfg)
    X_val, y_val, feat_val = make_xy(val, cfg)

    # --- 4. Classifier ---
    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=cfg.seed,
    )
    clf.fit(X_fit, y_fit)

    # --- 5. Reports ---
    print("\n=== holdout (train split, all 4 chemistries) ===")
    pred_hold = clf.predict(X_hold)
    print(classification_report(y_hold, pred_hold, zero_division=0))
    print("confusion matrix (rows=true, cols=pred):")
    labels = sorted(set(y_hold) | set(pred_hold))
    print(labels)
    print(confusion_matrix(y_hold, pred_hold, labels=labels))

    print("\n=== val (only LCO + NCA) ===")
    pred_val = clf.predict(X_val)
    print(classification_report(y_val, pred_val, zero_division=0))

    # --- 6. Routing metrics: classifier vs current heuristic ---
    print("\n=== routing: classifier ===")
    routing_metrics(y_hold, pred_hold == "LFP", "holdout")
    routing_metrics(y_val, pred_val == "LFP", "val")

    print("\n=== routing: current heuristic v_end < 3.7 ===")
    routing_metrics(y_hold, feat_hold["f_v_end"].to_numpy() < 3.7, "holdout")
    routing_metrics(y_val, feat_val["f_v_end"].to_numpy() < 3.7, "val")


if __name__ == "__main__":
    main()
