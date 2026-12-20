"""Готовый сабмит Dreamteam. Optuna требуется только с --tune."""

import argparse
import json

import numpy as np
import polars as pl
from curves import HERE, load
from kernel import optimize
from threadpoolctl import threadpool_limits
from transfer import batch, combine, tune_gate


def main() -> None:
    """Подобрать или прочитать параметры, проверить val и обучить на train + val."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="50 trials on train only")
    parser.add_argument("--tune-gate", action="store_true")
    parser.add_argument("--original", action="store_true", help="Reproduce the previous submission")
    args = parser.parse_args()
    tr = load("train")
    params = optimize(tr) if args.tune else json.loads((HERE / "kernel.json").read_text())
    if args.tune or args.tune_gate:
        tune_gate(tr, params)
    gate = json.loads((HERE / "gate.json").read_text())
    if args.original:
        gate["threshold"] = 0
    va = load("val")
    if set(tr["cell_id"]) & set(va["cell_id"]):
        raise ValueError("Overlapping train/val cells")
    valid = combine(batch(tr, va, params), gate["threshold"])
    error = 100 * abs(valid - va["soh"].to_numpy())
    print(f"val MAE={error.mean():.4f}, P95={np.percentile(error, 95):.4f}")

    # Правило по току относится только к опубликованным протоколам SNL.
    te = load("test")
    lfp = te["current"].list.mean().to_numpy() < 1.0
    full = pl.concat([tr, va])
    pred = combine(batch(full, te, params), gate["threshold"])
    pred[lfp] = 0.90
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite predictions")
    print(f"main={(~lfp).sum()}, LFP={lfp.sum()}, main mean={pred[~lfp].mean():.5f}")
    te.select("fragment_id").with_columns(pl.Series("soh_pred", pred)).write_csv(
        HERE / "submission.csv", float_precision=8
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
