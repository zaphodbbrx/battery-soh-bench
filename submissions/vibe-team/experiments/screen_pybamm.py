"""Convert independent PyBaMM traces to benchmark windows for research-only transfer."""

from __future__ import annotations

from run import (
    HERE,
    ROOT,
    extended_metrics,
    feature_matrix,
    groups,
    json,
    make_model,
    np,
    pl,
    splits,
)
from scipy.interpolate import PchipInterpolator


def main() -> None:
    """Evaluate research-only transfer from simulated charge curves."""
    out = HERE / "reports/pybamm"
    meta = json.loads((out / "simulations.json").read_text())
    rng = np.random.default_rng(42)
    nominal = {
        (a["parameter_set"], a["model"]): a["capacity_ah"]
        for a in meta
        if a["scenario"] == "nominal" and "capacity_ah" in a
    }
    rows = []
    chem_map = {"Chen2020": "NMC", "NCA_Kim2011": "NCA", "Prada2013": "LFP"}
    for a in meta:
        if "error" in a or a.get("soh_relative_to_nominal") is None:
            continue
        label = f"{a['parameter_set']}_{a['model']}_{a['scenario']}"
        trace = np.loadtxt(out / f"{label}.csv", delimiter=",", skiprows=1)
        v, idx = np.unique(trace[:, 1], return_index=True)
        q = trace[idx, 3]
        current = trace[idx, 2]
        if np.any(np.diff(q) < -1e-8):
            continue
        qfit = PchipInterpolator(v, q)
        cfit = PchipInterpolator(v, current)
        for start in rng.uniform(v.min(), v.max() - 0.2, 80):
            grid = np.linspace(start, start + 0.2, 128)
            qn = (qfit(grid) - qfit(grid)[0]) / nominal[(a["parameter_set"], a["model"])]
            rows.append(
                dict(
                    fragment_id=f"{label}-{len(rows)}",
                    cell_id=label,
                    chemistry=chem_map[a["parameter_set"]],
                    v_start=start,
                    v_end=start + 0.2,
                    q_norm=qn.tolist(),
                    current=cfit(grid).tolist(),
                    temperature=[25.0] * 128,
                    soh=a["soh_relative_to_nominal"],
                )
            )
    synth = pl.DataFrame(rows)
    synth.write_parquet(out / "external_windows.parquet")
    sx, _ = feature_matrix(synth)
    sy = synth["soh"].to_numpy()
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    cells, _, _chem = groups(frame)
    y = frame["soh"].to_numpy()
    sc = synth["chemistry"].to_numpy()
    results = []
    for f, tr, te in splits(frame, grouped=True):
        if f not in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "cells/1"):
            continue
        allowed = np.ones(len(sy), dtype=bool)
        if f.startswith("chem/"):
            allowed = sc != f.split("/")[1]
        for method in ("real_only", "external_only", "mixed"):
            if method == "real_only":
                a, b, w = x[tr], y[tr], np.ones(len(tr))
            elif method == "external_only":
                a, b, w = sx[allowed], sy[allowed], np.ones(allowed.sum())
            else:
                a, b, w = (
                    np.vstack([x[tr], sx[allowed]]),
                    np.r_[y[tr], sy[allowed]],
                    np.r_[np.ones(len(tr)), np.full(allowed.sum(), 0.25)],
                )
            model = make_model(
                "xgboost",
                dict(n_estimators=120, max_depth=4, learning_rate=0.06, reg_lambda=3),
                2,
            ).fit(a, b, sample_weight=w)
            row = dict(
                fold=f,
                method=method,
                **extended_metrics(y[te], model.predict(x[te]), cells[te]),
            )
            results.append(row)
            print(f, method, round(row["cell_mae"], 3), flush=True)
    pl.DataFrame(results).write_csv(out / "transfer.csv")


if __name__ == "__main__":
    main()
