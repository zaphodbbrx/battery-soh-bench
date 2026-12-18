import numpy as np
from modeling import BOUNDS
from validation import metrics


def extended_metrics(y, pred, cells):
    pred = np.clip(pred, *BOUNDS)
    error = 100 * (pred - y)
    result = metrics(y, pred, cells)
    result.update(
        rmse=float(np.sqrt(np.mean(error**2))),
        medae=float(np.median(abs(error))),
        bias=float(error.mean()),
        max_error=float(abs(error).max()),
        above5=float(np.mean(abs(error) > 5)),
        above10=float(np.mean(abs(error) > 10)),
    )
    return result


def objective_score(scores):
    priority = {"chem/NCA": 2, "chem/NMC": 2, "chem/LFP": 1, "source/sandia": 2}
    return float(
        np.average(
            [
                m["cell_mae"]
                + 0.15 * m["p95"]
                + 0.3 * (m["aged_cell_mae"] or m["cell_mae"])
                for m in scores.values()
            ],
            weights=[priority.get(k, 1) for k in scores],
        )
    )
