"""Continuous-target resampling on training features with parent indices."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def resample(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    domains: np.ndarray,
    method: str,
    seed: int,
    count: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample continuous targets and return both parent indices."""
    rng = np.random.default_rng(seed)
    relevance = 1 + 10 * np.maximum(0, 0.9 - y)
    if method == "oversample":
        a = rng.choice(len(y), count, replace=True, p=relevance / relevance.sum())
        return x[a], y[a], a, a
    if method == "undersample":
        a = rng.choice(
            len(y),
            size=max(2, len(y) // 2),
            replace=False,
            p=relevance / relevance.sum(),
        )
        return x[a], y[a], a, a
    if method not in ("smoter", "smogn"):
        raise ValueError(method)
    scale = StandardScaler().fit(x)
    z = scale.transform(x)
    a = rng.choice(len(y), count, replace=True, p=relevance / relevance.sum())
    b = a.copy()
    generated = np.empty((count, x.shape[1]))
    labels = np.empty(count)
    for domain in np.unique(domains):
        members = np.flatnonzero(domains == domain)
        where = np.flatnonzero(domains[a] == domain)
        if len(where) == 0:
            continue
        if len(members) < 2:
            generated[where] = x[a[where]]
            labels[where] = y[a[where]]
            continue
        # Domain-compatible nearest neighbors; SOH is a continuous coordinate.
        joint = np.column_stack([z[members], (y[members] - 0.9) * 10])
        positions = np.searchsorted(members, a[where])
        knn = NearestNeighbors(n_neighbors=min(6, len(members))).fit(joint)
        distances, indices = knn.kneighbors(joint[positions])
        choice = rng.integers(1, indices.shape[1], size=len(where))
        b[where] = members[indices[np.arange(len(where)), choice]]
        mix = rng.uniform(size=len(where))
        generated[where] = (1 - mix[:, None]) * x[a[where]] + mix[:, None] * x[b[where]]
        labels[where] = (1 - mix) * y[a[where]] + mix * y[b[where]]
        if method == "smogn":
            far = distances[np.arange(len(where)), choice] > np.median(distances[:, 1:])
            idx = where[far]
            # Local Gaussian perturbation limited by distance to selected neighbor.
            sigma = np.minimum(abs(x[a[idx]] - x[b[idx]]) * 0.05, scale.scale_ * 0.01)
            generated[idx] = x[a[idx]] + rng.normal(size=sigma.shape) * sigma
            labels[idx] = y[a[idx]] + rng.normal(size=len(idx)) * np.minimum(
                0.005, abs(y[a[idx]] - y[b[idx]]) * 0.05
            )
    return generated, np.clip(labels, y.min(), y.max()), a, b
