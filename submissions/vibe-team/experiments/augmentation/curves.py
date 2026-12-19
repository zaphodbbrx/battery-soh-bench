"""Fold-local monotone charge-curve augmentation and provenance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class SyntheticBatch:
    """Store synthetic windows and the identifiers of their parent cells."""

    frame: pl.DataFrame
    parents: np.ndarray


def augment(frame: pl.DataFrame, count: int, seed: int, noise: float = 0.015) -> SyntheticBatch:
    """Augment charge increments while retaining parent labels and provenance."""
    if count < 1 or noise < 0:
        raise ValueError("count must be positive and noise nonnegative")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, frame.height, size=count)
    sampled = frame[indices]
    q = np.asarray(sampled["q_norm"].to_list(), dtype=float)
    increments = np.maximum(0, np.diff(q, axis=1))
    span = q[:, -1] - q[:, 0]
    if np.any(span <= 0):
        raise ValueError("Nonpositive charge span")
    jitter = gaussian_filter1d(rng.normal(size=increments.shape), sigma=3, axis=1)
    changed = increments * np.exp(noise * jitter)
    changed *= span[:, None] / changed.sum(axis=1, keepdims=True)
    curve = np.column_stack([q[:, 0], q[:, 0, None] + np.cumsum(changed, axis=1)])
    parents = np.asarray(sampled["cell_id"].to_list())
    synthetic = sampled.with_columns(
        pl.Series("q_norm", curve.tolist()),
        pl.Series("fragment_id", [f"aug-{seed}-{i}" for i in range(count)]),
        pl.Series("parent_cell_id", parents),
        pl.col("fragment_id").alias("parent_fragment_id"),
        pl.lit("monotone_shape_noise").alias("generator"),
    )
    return SyntheticBatch(synthetic, parents)


def interpolate(frame: pl.DataFrame, count: int, seed: int) -> SyntheticBatch:
    """Interpolate nearby windows from same cell at near-identical SOH/protocol."""
    rng = np.random.default_rng(seed)
    cells = np.asarray(frame["cell_id"].to_list())
    start = np.array(frame["v_start"])
    y = np.array(frame["soh"])
    q = np.asarray(frame["q_norm"].to_list())
    current = np.asarray(frame["current"].to_list())
    temp = np.asarray(frame["temperature"].to_list())
    im = current.mean(axis=1)
    tm = temp.mean(axis=1)
    a = rng.integers(0, frame.height, count)
    b = a.copy()
    for i, anchor in enumerate(a):
        compatible = np.flatnonzero(
            (cells == cells[anchor])
            & (abs(start - start[anchor]) <= 0.005)
            & (abs(y - y[anchor]) <= 0.003)
            & (abs(im - im[anchor]) <= 0.1 * max(abs(im[anchor]), 0.01))
            & (abs(tm - tm[anchor]) <= 2)
        )
        if len(compatible):
            b[i] = rng.choice(compatible)
    alpha = rng.uniform(size=count)
    w = alpha[:, None]
    curve = (1 - w) * q[a] + w * q[b]
    curve = np.maximum.accumulate(curve, axis=1)
    starts = (1 - alpha) * start[a] + alpha * start[b]
    sampled = frame[a]
    result = sampled.with_columns(
        pl.Series("q_norm", curve.tolist()),
        pl.Series("current", ((1 - w) * current[a] + w * current[b]).tolist()),
        pl.Series("temperature", ((1 - w) * temp[a] + w * temp[b]).tolist()),
        pl.Series("v_start", starts),
        pl.Series("v_end", starts + 0.2),
        pl.Series("soh", (1 - alpha) * y[a] + alpha * y[b]),
        pl.Series("fragment_id", [f"interp-{seed}-{i}" for i in range(count)]),
        pl.Series("parent_cell_id", cells[a]),
        pl.col("fragment_id").alias("parent_fragment_id"),
        pl.Series("second_parent_fragment_id", frame["fragment_id"][b]),
        pl.lit("same_cell_near_protocol").alias("generator"),
    )
    return SyntheticBatch(result, cells[a])
