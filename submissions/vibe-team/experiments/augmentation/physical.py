"""Illustrative inverse OCV model; parameters are unvalidated research assumptions."""

from __future__ import annotations

import numpy as np
import polars as pl

from .curves import SyntheticBatch


def physical(frame: pl.DataFrame, count: int, seed: int) -> SyntheticBatch:
    """Generate illustrative charge curves using the assumed OCV model."""
    rng = np.random.default_rng(seed)
    selected = frame[rng.integers(0, frame.height, size=count)]
    start = np.array(selected["v_start"])
    end = np.array(selected["v_end"])
    _v = np.linspace(start, end, 128, axis=1)
    current = np.array(selected["current"].to_list())
    temp = np.array(selected["temperature"].to_list())
    cell = np.array(selected["cell_id"].to_list())
    soh = np.array(selected["soh"])
    chem = np.array(
        [c.split("_")[2].upper() if c.startswith("sandia_rd_") else "LCO" for c in cell]
    )
    # Hypothetical effective OCV constants by chemistry; no validated cell parameterization.
    lo = np.where(chem == "LFP", 2.8, 3.0)
    hi = np.where(chem == "LFP", 3.65, 4.35)
    capacity0 = rng.uniform(1, 4, count)
    capacity = capacity0 * soh
    resistance = rng.uniform(0.005, 0.025, count) * (1 + 2 * np.maximum(0, 1 - soh))
    current_mean = np.maximum(0, current.mean(axis=1))
    temperature = temp.mean(axis=1)
    resistance *= np.exp(np.clip((25 - temperature) * 0.015, -1, 1))
    polarization = 0.01 * np.tanh(current_mean / capacity0)
    soc_grid = np.linspace(0, 1, 512)
    curves = []
    for i in range(count):
        # Monotonic voltage law, including a flat central plateau for illustrative LFP.
        z = soc_grid
        shape = (
            0.35 * z + 0.65 * (z**5 + 1 - (1 - z) ** 5) / 2
            if chem[i] == "LFP"
            else 0.7 * z + 0.3 * z**3
        )
        ocv = lo[i] + (hi[i] - lo[i]) * shape
        terminal = ocv + current_mean[i] * resistance[i] + polarization[i]
        # Extrapolation is disallowed. Shift the sampled window to the feasible range.
        a = np.clip(start[i], terminal[0], terminal[-1] - 0.2)
        voltage = np.linspace(a, a + 0.2, 128)
        soc = np.interp(voltage, terminal, z)
        q = (capacity[i] / capacity0[i]) * (soc - soc[0])
        start[i], end[i] = a, a + 0.2
        curves.append(q)
    result = selected.with_columns(
        pl.Series("v_start", start),
        pl.Series("v_end", end),
        pl.Series("q_norm", np.array(curves).tolist()),
        pl.Series("fragment_id", [f"phys-{seed}-{i}" for i in range(count)]),
        pl.Series("parent_cell_id", cell),
        pl.col("fragment_id").alias("parent_fragment_id"),
        pl.lit("illustrative_ocv").alias("generator"),
    )
    return SyntheticBatch(result, cell)
