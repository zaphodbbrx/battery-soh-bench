"""Train-only feature ablations and physical residual model."""

from run import *
from sklearn.decomposition import PCA

from sklearn.linear_model import Ridge
from lightgbm import LGBMRegressor

# Import new feature module without masking the original feature extraction module.
import importlib.util

spec = importlib.util.spec_from_file_location(
    "curve_features", HERE / "features/curve_features.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from modeling import fit_v1
from features import (
    PROTOCOL_COLUMNS,
    VOLTAGE_COLUMNS,
    CHARGE_SHAPE_COLUMNS,
    LOG_GAIN_COLUMN,
)


def main():
    out = HERE / "reports/features"
    out.mkdir(parents=True, exist_ok=True)
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, shape = feature_matrix(frame)
    extra = module.extra_features(frame)
    extra_v2 = module.extra_features_v2(frame)
    raw = np.array(frame["q_norm"].to_list())
    curves = (raw - raw[:, 0, None]) / np.maximum(raw[:, -1] - raw[:, 0], 1e-8)[:, None]
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    folds = list(splits(frame, grouped=True))
    specs = [
        "all67",
        "no_protocol",
        "shape_only",
        "gain_voltage",
        "extended",
        "extended_v2",
        "functional_pca",
        "pca15",
        "select10",
        "select25",
        "select45",
        "lightgbm",
        "residual",
    ]
    path = out / "ablation.csv"
    rows = pl.read_csv(path).to_dicts() if path.exists() else []
    if any(
        r["method"].startswith("select") and not r.get("selected_features")
        for r in rows
    ):
        rows = [r for r in rows if not r["method"].startswith("select")]
    completed = {(r["method"], r["fold"]) for r in rows}
    for name in specs:
        for f, tr, te in folds:
            if (name, f) in completed:
                continue
            start = time.perf_counter()
            a, b = x[tr], x[te]
            selected_features = None
            if name == "no_protocol":
                k = np.setdiff1d(np.arange(67), PROTOCOL_COLUMNS)
                a, b = a[:, k], b[:, k]
            elif name == "shape_only":
                a, b = a[:, CHARGE_SHAPE_COLUMNS], b[:, CHARGE_SHAPE_COLUMNS]
            elif name == "gain_voltage":
                k = sorted({*VOLTAGE_COLUMNS, LOG_GAIN_COLUMN})
                a, b = a[:, k], b[:, k]
            elif name == "extended":
                a, b = np.column_stack([a, extra[tr]]), np.column_stack([b, extra[te]])
            elif name == "extended_v2":
                a, b = np.column_stack([a, extra_v2[tr]]), np.column_stack(
                    [b, extra_v2[te]]
                )
            elif name == "functional_pca":
                fpca = PCA(n_components=10, random_state=42).fit(curves[tr])
                a, b = np.column_stack(
                    [a, fpca.transform(curves[tr])]
                ), np.column_stack([b, fpca.transform(curves[te])])
            elif name == "pca15":
                scale = StandardScaler().fit(a)
                pca = PCA(n_components=15, random_state=42).fit(scale.transform(a))
                a, b = pca.transform(scale.transform(a)), pca.transform(
                    scale.transform(b)
                )
            elif name.startswith("select"):
                centered = a - a.mean(axis=0)
                target_centered = y[tr] - y[tr].mean()
                denom = np.linalg.norm(centered, axis=0) * np.linalg.norm(
                    target_centered
                )
                relevance = np.divide(
                    abs(centered.T @ target_centered),
                    denom,
                    out=np.zeros(a.shape[1]),
                    where=denom > 1e-10,
                )
                selected = np.argsort(-relevance, kind="stable")[: int(name[6:])]
                selected_features = json.dumps(selected.tolist())
                a, b = a[:, selected], b[:, selected]
            if name == "lightgbm":
                model = LGBMRegressor(
                    n_estimators=120,
                    max_depth=4,
                    num_leaves=15,
                    learning_rate=0.06,
                    n_jobs=2,
                    verbosity=-1,
                    random_state=42,
                )
                model.fit(a, y[tr])
                pred = model.predict(b)
            else:
                model = make_model(
                    "xgboost",
                    dict(
                        n_estimators=120, max_depth=4, learning_rate=0.06, reg_lambda=3
                    ),
                    2,
                )
                if name == "residual":
                    # Linear gain trend anchored to train, residual correction uses remaining measured features.
                    anchor = Ridge(alpha=1).fit(a[:, [LOG_GAIN_COLUMN]], y[tr])
                    model.fit(a, y[tr] - anchor.predict(a[:, [LOG_GAIN_COLUMN]]))
                    pred = anchor.predict(b[:, [LOG_GAIN_COLUMN]]) + model.predict(b)
                else:
                    model.fit(a, y[tr])
                    pred = model.predict(b)
            row = dict(
                method=name,
                fold=f,
                features=a.shape[1],
                selected_features=selected_features,
                seconds=time.perf_counter() - start,
                **extended_metrics(y[te], pred, cells[te]),
            )
            rows.append(row)
            pl.DataFrame(rows, infer_schema_length=None).write_csv(path)
            print(name, f, round(row["cell_mae"], 3), flush=True)


if __name__ == "__main__":
    main()
