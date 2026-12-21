"""Разбиения и метрики для открытых размеченных окон."""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import polars as pl
from modeling import BOUNDS
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def groups(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ячейки, источники и химии для открытых train и val."""
    cells = np.asarray(frame["cell_id"].to_list())
    # В sandia_rd_<химия>_... химия стоит третьей (индекс 2).
    # Для CALCE и Oxford в docs/02-задача-и-данные.md указана LCO.
    sources = np.array([cell.split("_", 1)[0].lower() for cell in cells])
    chemistry = np.array(
        [
            cell.split("_")[2].upper() if cell.lower().startswith("sandia_rd_") else "LCO"
            for cell in cells
        ]
    )
    if set(sources) != {"calce", "oxford", "sandia"} or set(chemistry) != {
        "LCO",
        "LFP",
        "NCA",
        "NMC",
    }:
        raise ValueError("Unexpected public training groups")
    return cells, sources, chemistry


def domain_labels(frame: pl.DataFrame) -> np.ndarray:
    """Метки доменов в виде пары «источник и химия»."""
    _, sources, chemistry = groups(frame)
    return np.char.add(np.char.add(sources, "/"), chemistry)


def splits(
    frame: pl.DataFrame, grouped: bool = False
) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Разбиения с целиком отложенными химиями, источниками или ячейками."""
    cells, sources, chemistry = groups(frame)
    for kind, labels in (("chem", chemistry), ("source", sources)):
        for label in np.unique(labels):
            held = labels == label
            yield f"{kind}/{label}", np.flatnonzero(~held), np.flatnonzero(held)
    if grouped:
        # Три части выбраны для проверки новых ячеек знакомых источников.
        # Вместе с четырьмя химиями и тремя источниками получаем 10 проверок.
        for number, (train, test) in enumerate(GroupKFold(3).split(cells, groups=cells), 1):
            yield f"cells/{number}", train, test


def metrics(y: np.ndarray, prediction: np.ndarray, cells: np.ndarray) -> dict:
    """Ошибки по окнам и ячейкам в процентных пунктах SOH."""
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite model prediction")
    absolute_error = np.abs(y - np.clip(prediction, *BOUNDS)) * 100  # Доли SOH переводим в п. п.
    aged = y < 0.90  # Наш срез потери более 10% ёмкости, как в balanced_svr.py.

    def cell_mean(mask: np.ndarray) -> float:
        # Сначала считаем ошибку внутри каждой ячейки, затем даём ячейкам равные веса.
        means = [absolute_error[mask & (cells == cell)].mean() for cell in np.unique(cells[mask])]
        return float(np.mean(means))

    return {
        "windows": len(y),
        "cells": len(np.unique(cells)),
        "window_mae": float(absolute_error.mean()),
        "cell_mae": cell_mean(np.ones(len(y), dtype=bool)),
        "aged_cell_mae": cell_mean(aged) if aged.any() else None,
        "p95": float(np.quantile(absolute_error, 0.95)),  # 95-й процентиль из метрик конкурса.
    }


def criterion(m: dict, reference: dict) -> float:
    """Сводная ошибка переноса со штрафами за отставание от линейной регрессии."""
    known = np.mean([m[f"cells/{i}"]["window_mae"] for i in (1, 2, 3)])
    ref_known = np.mean([reference[f"cells/{i}"]["window_mae"] for i in (1, 2, 3)])
    aged = [m[f"source/{s}"]["aged_cell_mae"] for s in ("calce", "oxford")]
    ref_aged = [reference[f"source/{s}"]["aged_cell_mae"] for s in ("calce", "oxford")]
    main = np.mean([m[f"chem/{c}"]["cell_mae"] for c in ("NCA", "NMC")])
    # Эти приоритеты заданы командой до поиска. На перенос между химиями
    # приходится 45%, между источниками 40%, на новые ячейки 15%.
    # Два последних слагаемых ограничивают потери относительно линейной
    # регрессии. За каждый лишний п. п. сверх допуска 0,4 на новых ячейках
    # прибавляем 0,5, а сверх 1,0 на состаренных CALCE или Oxford — по 0,2.
    return float(
        0.25 * main
        + 0.12 * m["chem/LFP"]["cell_mae"]
        + 0.08 * m["chem/LCO"]["window_mae"]
        + 0.15 * m["source/sandia"]["cell_mae"]
        + 0.25 * np.mean(aged)
        + 0.15 * known
        + 0.5 * max(0.0, known - ref_known - 0.4)
        + 0.2 * sum(max(0.0, a - r - 1.0) for a, r in zip(aged, ref_aged, strict=True))
    )


def baseline_matrix(frame: pl.DataFrame, root: Path) -> np.ndarray:
    """Матрица признаков публичного бейзлайна организаторов."""
    sys.path.insert(0, str(root / "src"))
    from bsb.config import load_config
    from bsb.features import FEATURE_PREFIX, window_features

    config = load_config(root / "configs" / "benchmark.yaml")
    return (
        window_features(frame, config).select(pl.selectors.starts_with(FEATURE_PREFIX)).to_numpy()
    )


def fit_baseline(x: np.ndarray, y: np.ndarray) -> Pipeline:
    """Линейная регрессия бейзлайна с регуляризацией Elastic Net."""
    # Сила штрафа, доля L1 и лимит итераций взяты из baseline в configs/benchmark.yaml.
    return make_pipeline(StandardScaler(), ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000)).fit(
        x, y
    )


def context_probe(frame: pl.DataFrame) -> np.ndarray:
    """Границы напряжения, средний ток и температура для контрольной модели."""
    return frame.select(
        "v_start",
        "v_end",
        pl.col("current").cast(pl.List(pl.Float64)).list.mean(),
        pl.col("temperature").cast(pl.List(pl.Float64)).list.mean(),
    ).to_numpy()


def fit_probe(x: np.ndarray, y: np.ndarray) -> Pipeline:
    """Обучение контрольной SVR по условиям измерения."""
    # Для сравнения оставляем C и допуск стартовой Settings без подбора по метрикам.
    return make_pipeline(StandardScaler(), SVR(C=0.5, epsilon=0.025)).fit(x, y)
