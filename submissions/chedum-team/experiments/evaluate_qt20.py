"""Воспроизвести выбор QT20 на открытых данных без чтения тестового файла."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from fit_folds import HERE, chemistry, m

SEEDS = (42, 17, 89, 173, 314)


def partitions(cells: np.ndarray, n: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Задать ограничения на обучающие ячейки и одинаковую проверочную пару."""
    chem = np.array([chemistry(cell) for cell in cells])
    pair = np.isin(chem, ["NCA", "NMC"])
    source = np.array([cell.split("_")[0] for cell in cells])
    masks = {
        "pair": (~pair, pair),
        "no_sandia": (source != "sandia", pair),
        "no_calce": (~pair & (source != "calce"), pair),
        "no_oxford": (~pair & (source != "oxford"), pair),
        "LFP": (chem != "LFP", chem == "LFP"),
        "val": (np.arange(len(cells)) < n, np.arange(len(cells)) >= n),
    }
    for name, (i, j) in masks.items():
        if set(cells[i]) & set(cells[j]):
            raise ValueError(f"{name} содержит общие ячейки")
        if name != "val" and set(chem[i]) & set(chem[j]):
            raise ValueError(f"{name} содержит общие химии")
    return {key: (np.flatnonzero(i), np.flatnonzero(j)) for key, (i, j) in masks.items()}


def run() -> pl.DataFrame:
    """Обучить обе версии с общей ветвью Responsive в каждом разбиении."""
    pool, n, y, cells = m.labeled()
    f = m.features(pool)
    splits = partitions(cells, n)

    def evaluate(task: tuple[str, int]) -> pl.DataFrame:
        split, seed = task
        i, j = splits[split]
        x, target, groups = f[i], y[i], cells[i]
        qt = m.QT20.train(x, target, groups, seed=seed)
        q19 = m.QT20(qt.responsive, m.fit(x, target, groups, "q19", seed), qt.calibration)
        z = qt.components(f[j])
        predictions = {
            "Responsive": z["responsive"],
            "Q19": q19.components(f[j])["soh_pred"],
            "QT20": z["soh_pred"],
        }
        subsets = {"all": np.ones(len(j), dtype=bool)}
        if split not in ("val", "LFP"):
            subsets.update(lt95=y[j] < 0.95, lt90=y[j] < 0.90)
        rows = []
        for key, mask in subsets.items():
            for model, pred in predictions.items():
                err = 100 * abs(pred[mask] - y[j[mask]])
                rows.append(
                    {
                        "split": split,
                        "seed": seed,
                        "subset": key,
                        "model": model,
                        "fragments": len(err),
                        "cells": len(np.unique(cells[j[mask]])),
                        "mae_pp": err.mean(),
                        "p95_pp": np.percentile(err, 95),
                    }
                )
        return pl.DataFrame(rows)

    tasks = [(key, seed) for key in splits for seed in (SEEDS if key == "pair" else (42,))]
    with ThreadPoolExecutor(max_workers=3) as executor:
        return pl.concat(list(executor.map(evaluate, tasks)))


if __name__ == "__main__":
    scores = run()
    scores.write_csv(HERE / "qt20.csv", float_precision=6)
    print(
        scores.filter(pl.col("split") == "pair")
        .group_by("model", "subset")
        .agg(pl.col("mae_pp").mean())
        .sort("subset", "model")
    )
