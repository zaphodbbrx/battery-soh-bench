"""Numerically stable local shape descriptors on recorded voltage grids."""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.polynomial.legendre import legvander
from scipy.integrate import trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter


def extra_features(frame: pl.DataFrame) -> np.ndarray:
    """Extract local charge-curve shape descriptors."""
    q = np.asarray(frame["q_norm"].to_list(), dtype=float)
    t = np.linspace(0, 1, q.shape[1])
    span = np.maximum(q[:, -1] - q[:, 0], 1e-8)
    shape = (q - q[:, 0, None]) / span[:, None]
    smooth = savgol_filter(shape, 11, 3, axis=1)
    first = savgol_filter(shape, 11, 3, deriv=1, delta=0.2 / (q.shape[1] - 1), axis=1)
    second = savgol_filter(shape, 11, 3, deriv=2, delta=0.2 / (q.shape[1] - 1), axis=1)
    curvature = second / (1 + first**2) ** 1.5
    poly = smooth @ np.linalg.pinv(legvander(2 * t - 1, 6)).T
    pchip = PchipInterpolator(t, shape, axis=1)(np.linspace(0.05, 0.95, 10))
    result = np.column_stack(
        [
            np.quantile(second, [0.1, 0.5, 0.9], axis=1).T,
            np.std(second, axis=1),
            np.max(abs(second), axis=1),
            np.argmax(abs(second), axis=1) / 127,
            trapezoid(abs(curvature), t, axis=1),
            trapezoid(first**2, t, axis=1),
            np.argmax(first, axis=1) / 127,
            np.argmin(first, axis=1) / 127,
            poly,
            pchip,
        ]
    )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite extra features")
    return result


def extra_features_v2(frame: pl.DataFrame) -> np.ndarray:
    """Extract descriptors using dimensionless voltage and normalized charge."""
    from scipy.interpolate import BSpline

    q = np.asarray(frame["q_norm"].to_list(), dtype=float)
    t = np.linspace(0, 1, q.shape[1])
    shape = (q - q[:, 0, None]) / np.maximum(q[:, -1] - q[:, 0], 1e-8)[:, None]
    smooth = savgol_filter(shape, 11, 3, axis=1)
    first = savgol_filter(shape, 11, 3, deriv=1, delta=t[1], axis=1)
    second = savgol_filter(shape, 11, 3, deriv=2, delta=t[1], axis=1)
    curvature = second / (1 + first**2) ** 1.5
    knots = np.r_[np.zeros(4), [0.2, 0.4, 0.6, 0.8], np.ones(4)]
    basis = BSpline.design_matrix(t, knots, 3).toarray()
    spline_coefficients = smooth @ np.linalg.pinv(basis).T
    centered = first - first.mean(axis=1, keepdims=True)
    scale = np.maximum(first.std(axis=1, keepdims=True), 1e-8)
    standardized = centered / scale
    moments = np.column_stack([np.mean(standardized**3, axis=1), np.mean(standardized**4, axis=1)])
    old = extra_features(frame)
    old[:, 6] = trapezoid(abs(curvature), t, axis=1)
    old[:, 7] = trapezoid(first**2, t, axis=1)
    result = np.column_stack([old, spline_coefficients, moments])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite extra features")
    return result
