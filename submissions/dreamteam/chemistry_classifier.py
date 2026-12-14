import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report

def parse_chemistry(cell_id: str) -> str:
    cid = cell_id.lower()
    if "lfp" in cid: return "LFP"
    if "nmc" in cid: return "NMC"
    if "nca" in cid: return "NCA"
    if "lco" in cid or "oxford" in cid or "calce" in cid: return "LCO"
    return "UNKNOWN"

def train_chemistry_classifier(X_train_tbl, train_df, X_val_tbl, val_df):
    y_train_chem = train_df["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String).to_numpy()
    y_val_chem = val_df["cell_id"].map_elements(parse_chemistry, return_dtype=pl.String).to_numpy()

    # Только shape-признаки — они меньше всего зависят от химии, но при этом
    # достаточно различают LFP (плоское плато) от остальных
    cols = [c for c in X_train_tbl.columns if c.startswith("g_")]
    cols += ["f_v_start", "f_v_end", "f_v_width", "f_dqdv_max", "f_dqdv_min"]

    clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42,
    )
    clf.fit(X_train_tbl.select(cols).to_numpy(), y_train_chem)
    print(classification_report(y_val_chem, clf.predict(X_val_tbl.select(cols).to_numpy())))
    return clf, cols
