"""Fold-local weights for continuous regression."""

from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde


def weights(
    y: np.ndarray,
    cells: np.ndarray,
    chemistry: np.ndarray,
    source: np.ndarray,
    method: str = "none",
    power: float = 0.5,
) -> np.ndarray:
    """Calculate normalized training weights for the selected balancing scheme."""
    result = np.ones(len(y), dtype=float)
    factors = {"cell": cells, "chemistry": chemistry, "source": source}
    for key, labels in factors.items():
        if method in (key, "combined"):
            _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
            result *= (len(y) / counts[inverse]) ** power
    if method in ("soh", "combined"):
        result *= (1 + 10 * np.maximum(0, 0.9 - y)) ** power
    if method == "density" and np.std(y) > 1e-10:
        density = gaussian_kde(y)(y)
        result *= (np.median(density) / np.maximum(density, 1e-8)) ** power
    result /= result.mean()
    result = np.clip(result, 0.05, 20)
    return result / result.mean()
