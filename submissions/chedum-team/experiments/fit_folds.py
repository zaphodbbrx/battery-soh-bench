"""Сохранить прогноз и поправку на исключённых данных до применения коэффициента."""

from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as m

HERE = Path(__file__).resolve().parent
Fold = tuple[str, str, np.ndarray, np.ndarray]


def chemistry(cell: str) -> str:
    """Определить группу валидации для ячеек из открытых данных."""
    if cell.startswith(("calce_", "oxford_")):
        return "LCO"
    if cell.startswith("sandia_rd_") and cell.split("_")[2] in {"NCA", "LCO", "LFP", "NMC"}:
        return cell.split("_")[2]
    raise ValueError(f"Неизвестный тип размеченной ячейки {cell}")


def splits(groups: np.ndarray, n: int) -> Iterator[Fold]:
    """Отложить целые химии, включая пары и тройки для внутреннего подбора."""
    ids = np.arange(len(groups))
    for label, limit, sizes in [
        ("single", len(ids), [1]),
        ("pair", len(ids), [2]),
        ("train", n, [1]),
        ("triple", len(ids), [3]),
    ]:
        for size in sizes:
            for names in itertools.combinations(np.unique(groups), size):
                held = np.isin(groups[:limit], names)
                yield label, "+".join(names), ids[:limit][~held], ids[:limit][held]


def fold_jobs(groups: np.ndarray, cells: np.ndarray, n: int) -> Iterator[Fold]:
    """Добавить обычный val и пятикратное разделение train по ячейкам."""
    for split, label, i, j in splits(groups, n):
        if not len(i) or not len(j) or set(groups[i]) & set(groups[j]):
            raise ValueError("Разбиение по химиям нарушено")
        yield split, label, i, j
    yield "val", "val", np.arange(n), np.arange(n, len(groups))
    for k, (i, j) in enumerate(GroupKFold(5).split(cells[:n], groups=cells[:n])):
        yield "cv", str(k), i, j


def ridge_parts(
    a: pl.DataFrame, b: pl.DataFrame, y: np.ndarray, cells: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Воспроизвести базовую Ridge и предсказания леса на её остатках."""
    w = m.cell_weights(cells)
    x = m.design(a, "en8")
    reg = Ridge(alpha=0.1).fit(x, logit(y / m.CEILING), sample_weight=w)
    forest = m.make_forest(seed)
    residual = y - m.CEILING * expit(reg.predict(x))
    forest.fit(a.select(m.FOREST).to_numpy(), residual, sample_weight=w)
    return (
        m.CEILING * expit(reg.predict(m.design(b, "en8"))),
        forest.predict(b.select(m.FOREST).to_numpy()),
    )


def run(seed: int, jobs: int, *, stability: bool = False) -> pl.DataFrame:
    """Получить прогнозы для нужных разбиений при фиксированном seed."""
    df, n, y, cells = m.labeled()
    groups = np.array([chemistry(c) for c in cells])
    f = m.features(df)
    ids = df["fragment_id"].to_numpy()
    tasks = list(fold_jobs(groups, cells, n))
    if stability:
        tasks = [t for t in tasks if t[0] in ("single", "val", "train") or t[1] == "NCA+NMC"]

    def evaluate(task: Fold) -> pl.DataFrame:
        split, label, i, j = task
        if set(cells[i]) & set(cells[j]) or set(ids[i]) & set(ids[j]):
            raise RuntimeError("Разбиение по ячейкам нарушено")
        a, b = f[i], f[j]
        out = {
            "split": [split] * len(j),
            "held": [label] * len(j),
            "fragment_id": ids[j],
            "cell_id": cells[j],
            "chem": groups[j],
            "soh": y[j],
        }
        for kind in ["en17"] if stability else ["ridge", "en8", "en17"]:
            if kind == "ridge":
                base, delta = ridge_parts(a, b, y[i], cells[i], seed)
            else:
                model = m.fit(a, y[i], cells[i], kind, seed)
                base, delta = model.parts(b)
            if not np.isfinite(base + delta).all():
                raise RuntimeError("Некорректный прогноз")
            out[kind] = base
            out[kind + "_delta"] = delta
        print(seed, split, label, len(i), len(j), flush=True)
        return pl.DataFrame(out)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(evaluate, tasks))
    return pl.concat(results)


def main() -> None:
    """Сохранить прогнозы для расчёта метрик на сетке коэффициентов."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 17, 89, 173, 314])
    args = parser.parse_args()
    for seed in args.seeds:
        result = run(seed, args.jobs, stability=seed != 42)
        result.write_parquet(HERE / f"folds_{seed}.parquet")


if __name__ == "__main__":
    main()
