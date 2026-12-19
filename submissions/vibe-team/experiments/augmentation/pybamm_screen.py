"""External-parameter exploratory PyBaMM simulations. No competition training data."""

from __future__ import annotations

import os

os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
import time
from pathlib import Path

import numpy as np
import pybamm


def main() -> None:
    """Run exploratory electrochemical simulations."""
    out = Path(__file__).resolve().parents[1] / "reports/pybamm"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for params_name in ("Chen2020", "NCA_Kim2011", "Prada2013"):
        for model_name in ("SPM", "SPMe", "DFN"):
            nominal_capacity = None
            for scenario, lam, lli in [
                ("nominal", 0.0, 0.0),
                ("lam", 0.15, 0.0),
                ("lli", 0.0, 0.15),
            ]:
                start = time.perf_counter()
                record = dict(
                    parameter_set=params_name,
                    model=model_name,
                    scenario=scenario,
                    lam_fraction=lam,
                    initial_concentration_reduction=lli,
                )
                try:
                    p = pybamm.ParameterValues(params_name)
                    p.set_initial_state(0.98)
                    for electrode in ("Negative", "Positive"):
                        key = f"{electrode} electrode active material volume fraction"
                        p.update({key: p[key] * (1 - lam)})
                    key = "Initial concentration in negative electrode [mol.m-3]"
                    p.update({key: p[key] * (1 - lli)})
                    low, high = (
                        p["Lower voltage cut-off [V]"],
                        p["Upper voltage cut-off [V]"],
                    )
                    experiment = pybamm.Experiment(
                        [
                            (
                                f"Discharge at C/10 until {low} V",
                                "Rest for 10 minutes",
                                f"Charge at C/3 until {high} V",
                            )
                        ],
                        period="30 seconds",
                    )
                    model = getattr(pybamm.lithium_ion, model_name)()
                    sim = pybamm.Simulation(model, parameter_values=p, experiment=experiment)
                    solution = sim.solve(calc_esoh=False)
                    discharge, _, charge = solution.cycles[0].steps
                    cap = abs(
                        float(
                            discharge["Discharge capacity [A.h]"].entries[-1]
                            - discharge["Discharge capacity [A.h]"].entries[0]
                        )
                    )
                    if scenario == "nominal":
                        nominal_capacity = cap
                    v = np.asarray(charge["Voltage [V]"].entries)
                    i = np.asarray(charge["Current [A]"].entries)
                    t = np.asarray(charge.t)
                    q = np.r_[0, np.cumsum(-(i[1:] + i[:-1]) / 2 * np.diff(t) / 3600)]
                    path = out / f"{params_name}_{model_name}_{scenario}.csv"
                    np.savetxt(
                        path,
                        np.column_stack([t - t[0], v, -i, q]),
                        delimiter=",",
                        header="time_s,voltage_v,charge_current_a,charge_ah",
                        comments="",
                    )
                    record.update(
                        capacity_ah=cap,
                        soh_relative_to_nominal=(
                            cap / nominal_capacity if nominal_capacity else None
                        ),
                        charge_points=len(t),
                        voltage_min=float(v.min()),
                        voltage_max=float(v.max()),
                    )
                except Exception as exc:
                    record["error"] = str(exc)[:1000]
                record["seconds"] = time.perf_counter() - start
                results.append(record)
                (out / "simulations.json").write_text(
                    json.dumps(results, indent=2), encoding="utf8"
                )
                print(record, flush=True)


if __name__ == "__main__":
    main()
