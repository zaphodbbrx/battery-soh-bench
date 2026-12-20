"""Дополнительные признаки: нормированная форма dQ/dV внутри окна.

Сырая амплитуда dQ/dV различается между датасетами (мелкие ячейки Barkholtz
vs 18650 из SNL) и заставляет линейные модели экстраполировать. Нормировка
внутри окна (вычесть медиану, разделить на MAD) убирает масштаб и оставляет
только форму кривой — то, что действительно меняется с износом.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew

from bsb.config import BenchmarkConfig

__all__ = ["extra_features"]


def _normalized_dqdv(
    q_norm: list[float],
    v_start: float,
    v_end: float,
    savgol_window: int,
    savgol_polyorder: int,
) -> np.ndarray:
    q = np.asarray(q_norm, dtype=float)
    if q.size > savgol_window:
        q = savgol_filter(q, window_length=savgol_window, polyorder=savgol_polyorder)
    grid = np.linspace(v_start, v_end, q.size)
    dqdv = np.gradient(q, grid)
    med = float(np.median(dqdv))
    mad = float(np.median(np.abs(dqdv - med)))
    if mad < 1e-8:
        mad = float(dqdv.std())
    if mad < 1e-8:
        mad = 1.0
    return (dqdv - med) / mad


def _features_one(
    row: dict,
    savgol_window: int,
    savgol_polyorder: int,
) -> dict[str, float]:
    dn = _normalized_dqdv(
        row["q_norm"],
        float(row["v_start"]),
        float(row["v_end"]),
        savgol_window,
        savgol_polyorder,
    )
    n = dn.size
    idx = np.linspace(0.0, 1.0, n)
    x16 = np.linspace(0.0, 1.0, 16)
    dn16 = np.interp(x16, idx, dn)

    std = float(dn.std())
    if std < 1e-8:
        sk, ku = 0.0, 0.0
    else:
        sk = float(skew(dn))
        ku = float(kurtosis(dn))

    absd = np.abs(dn)
    out: dict[str, float] = {
        "g_dn_mean": float(dn.mean()),
        "g_dn_std": std,
        "g_dn_skew": sk,
        "g_dn_kurt": ku,
        "g_dn_min": float(dn.min()),
        "g_dn_max": float(dn.max()),
        "g_dn_argmax": float(np.argmax(dn)) / max(n, 1),
        "g_plateau_frac": float(np.mean(absd < 0.5)),
        "g_slope_start": float(dn[0]),
        "g_slope_end": float(dn[-1]),
    }
    for i, v in enumerate(dn16):
        out[f"g_dn16_{i}"] = float(v)
    return out


def extra_features(fragments: pl.DataFrame, config: BenchmarkConfig) -> pl.DataFrame:
    """Нормированные dQ/dV-признаки формы, по одной строке на фрагмент."""
    if fragments.height == 0:
        return pl.DataFrame(schema={"fragment_id": pl.String})

    win = config.baseline.savgol_window_length
    poly = config.baseline.savgol_polyorder
    rows: list[dict[str, object]] = []
    for row in fragments.iter_rows(named=True):
        rows.append(
            {
                "fragment_id": row["fragment_id"],
                **_features_one(row, win, poly),
            }
        )
    return pl.DataFrame(rows)
