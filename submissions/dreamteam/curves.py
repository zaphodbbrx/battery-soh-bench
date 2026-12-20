"""Признаки одного окна и эталонная кривая неразмеченной партии."""

from pathlib import Path

import numpy as np
import polars as pl

from bsb.config import load_config

HERE = Path(__file__).resolve().parent
CFG = load_config(HERE.parents[1] / "configs/benchmark.yaml")
SEED = CFG.seed

SOURCES = ("calce", "oxford", "sandia")


def load(split: str) -> pl.DataFrame:
    """Читать только доступные участникам таблицы."""
    return pl.read_parquet(CFG.paths.fragments_path(split, labeled=split != "test"))


def groups(d: pl.DataFrame) -> np.ndarray:
    """Разделить протоколы по среднему току в пределах одной партии."""
    return np.digitize(d["current"].list.mean().to_numpy(), [0.25, 0.85, 1.3, 1.55, 2, 2.6, 2.85])


def reference(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Огибающая на сетке 10 мВ. В каждой точке нужно восемь окон."""
    bins = np.floor(v * 100).astype(int)
    valid = []
    for b in np.unique(bins):
        hit = bins == b
        if hit.any(axis=1).sum() >= 8:
            valid.append(((b + 0.5) / 100, np.quantile(q[hit], 0.95)))
    if len(valid) < 2:
        return np.full_like(q, np.nan)
    grid, ref = np.array(valid).T
    return np.interp(v, grid, ref, left=np.nan, right=np.nan)


def relative_features(d: pl.DataFrame) -> np.ndarray:
    """Относительные признаки партии без SOH, идентификаторов и номеров циклов."""
    q = np.stack(d["q_norm"].to_numpy())
    v = d["v_start"].to_numpy()[:, None] + np.linspace(0, 0.2, q.shape[1])
    t = d["temperature"].list.mean().to_numpy()
    temp = np.digitize(t, [10, 20, 31, 43])
    cluster = groups(d)
    ref = np.full_like(q, np.nan)
    for c in np.unique(cluster):
        m = cluster == c
        ref[m] = reference(q[m], v[m])
        for b in np.unique(temp[m]):
            idx = m & (temp == b)
            if idx.sum() >= 32:
                local = reference(q[idx], v[idx])
                ref[idx] = np.where(np.isfinite(local), local, ref[idx])
    valid = ref > 0.02
    total = np.where(valid, ref, 0).sum(axis=1)
    ratio = np.divide(
        np.where(valid, q, 0).sum(axis=1), total, out=np.ones(len(d)), where=total > 0
    )
    level = total / np.maximum(valid.sum(axis=1), 1)
    return np.column_stack([ratio, level])


def local_features(d: pl.DataFrame) -> np.ndarray:
    """Уровни и приращения заряда на восьми интервалах по 25 мВ."""
    q = np.stack(d["q_norm"].to_numpy())
    points = np.linspace(0, 1, 9)
    grid = np.linspace(0, 1, q.shape[1])
    knots = np.array([np.interp(points, grid, row) for row in q])
    diff = np.diff(knots, axis=1)
    shares = diff / np.maximum(diff.sum(axis=1, keepdims=True), 1e-8)
    return np.column_stack(
        [d["v_start"], d["current"].list.mean(), d["temperature"].list.mean(), knots, diff, shares]
    )
