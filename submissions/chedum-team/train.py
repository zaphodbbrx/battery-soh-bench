"""Оценка SOH по одному окну. Лес предсказывает ошибку ElasticNet в единицах SOH."""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import savgol_filter
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "fragments"
BOUNDS = (0.45, 1.0)
CEILING = 1.10
ALPHA, L1_RATIO = 0.0002, 0.75
# Минимум средней по пяти seed ошибки при исключении химий внутри train.
DEFAULT_WEIGHT = 0.58
INPUTS = ["v_start", "v_end", "q_norm", "current", "temperature"]
SHORT = ["v_mid", "q_mean", "dq", "log_dq", "current", "peak", "spread", "slope"]
FULL = [
    *SHORT,
    "v_spread",
    "v_slope",
    "dq_slope",
    "dq_spread",
    "shape_min",
    "shape_max",
    "moment2",
    "moment3",
    "temperature",
]
BINS = [f"shape_{i:02d}" for i in range(16)]
FOREST = [
    *BINS,
    "peak",
    "max_tree",
    "min_tree",
    "std_tree",
    "slope_tree",
    "q_start",
    "q_end",
    "dq",
    "v_mid",
]


def features(frame: pl.DataFrame) -> pl.DataFrame:
    """Сглаживание и вычисление всех признаков независимы для каждой строки."""
    frame = frame.select(INPUTS)
    if not len(frame):
        raise ValueError("Нет фрагментов")
    q, cur, t = [np.asarray(frame[k].to_list(), dtype=float) for k in INPUTS[2:]]
    lo, hi = [frame[k].to_numpy().astype(float) for k in INPUTS[:2]]
    if any(v.shape != (len(frame), 128) for v in (q, cur, t)):
        raise ValueError("Нужно по 128 измерений заряда, тока и температуры")
    if any(not np.isfinite(v).all() for v in (lo, hi, q, cur, t)):
        raise ValueError("Некорректное измерение")
    dq = q[:, -1] - q[:, 0]
    if np.any(hi <= lo) or np.any(dq <= 0):
        raise ValueError("Ожидаются положительные изменения напряжения и заряда")
    mid = (lo + hi) / 2
    v = mid - 3.7
    d = np.gradient(savgol_filter(q, 11, 3, axis=1), axis=1)
    if np.any(d.mean(axis=1) <= 1e-10):
        raise ValueError("Некорректное приращение заряда")
    # Две эквивалентные записи с разным порядком округления сохраняют точность
    # прежних скриптов для линейной модели и порогов деревьев.
    shape = d / d.mean(axis=1, keepdims=True)
    derivative = d / ((hi - lo) / 127)[:, None]
    tree = derivative / derivative.mean(axis=1, keepdims=True)
    bins = tree.reshape(len(frame), 16, 8).mean(axis=2)
    x = np.linspace(-0.5, 0.5, 128)
    spread = shape.std(axis=1)
    slope = (shape * x).sum(axis=1) / (x @ x)
    return pl.DataFrame(
        {
            "v_mid": mid,
            "q_mean": q.mean(axis=1),
            "dq": dq,
            "log_dq": np.log(dq),
            "current": cur.mean(axis=1),
            "peak": d.argmax(axis=1) / 127,
            "spread": spread,
            "slope": slope,
            "temperature": t.mean(axis=1),
            "v_spread": v * spread,
            "v_slope": v * slope,
            "dq_slope": dq * slope,
            "dq_spread": dq * spread,
            "shape_min": shape.min(axis=1),
            "shape_max": shape.max(axis=1),
            "moment2": (shape * x**2).mean(axis=1),
            "moment3": (shape * x**3).mean(axis=1),
            "q_start": q[:, 0],
            "q_end": q[:, -1],
            "max_tree": tree.max(axis=1),
            "min_tree": tree.min(axis=1),
            "std_tree": tree.std(axis=1),
            "slope_tree": (tree * x).sum(axis=1) / (x @ x),
            **{key: bins[:, k] for k, key in enumerate(BINS)},
        }
    )


def cell_weights(cells: np.ndarray) -> np.ndarray:
    """Снизить вклад длинных серий и привести средний вес к единице."""
    _, inv, counts = np.unique(cells, return_inverse=True, return_counts=True)
    w = counts[inv].astype(float) ** (-0.75)
    return w / w.mean()


def design(f: pl.DataFrame, kind: str) -> np.ndarray:
    """Выбрать признаки линейной части для основного или контрольного варианта."""
    if kind == "en17":
        return f.select(FULL).to_numpy()
    if kind == "en8":
        return f.select([*SHORT[:6], "std_tree", "slope_tree"]).to_numpy()
    raise ValueError("Нужен вариант en8 или en17")


def combine(base: np.ndarray, correction: np.ndarray, k: float) -> np.ndarray:
    """Применить поправку в долях SOH до ограничения итогового ответа."""
    if not np.isfinite(k) or not 0 <= k <= 1.5:
        raise ValueError("Коэффициент должен быть в диапазоне от 0 до 1.5")
    return np.clip(base + k * correction, *BOUNDS)


def make_forest(seed: int = 42, trees: int = 400) -> ExtraTreesRegressor:
    """Создать регрессор остатков с едиными настройками для всех экспериментов."""
    return ExtraTreesRegressor(
        n_estimators=trees, min_samples_leaf=10, max_features=0.6, random_state=seed, n_jobs=1
    )


@dataclass
class Model:
    """Обученная регрессия и лес поправок к ней."""

    kind: str
    scaler: StandardScaler | None
    linear: ElasticNet
    forest: ExtraTreesRegressor

    def parts(self, f: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть исходную оценку SOH и поправку без умножения на вес."""
        x = design(f, self.kind)
        if self.scaler is not None:
            x = self.scaler.transform(x)
        return (
            CEILING * expit(self.linear.predict(x)),
            self.forest.predict(f.select(FOREST).to_numpy()),
        )

    def predict(self, frame: pl.DataFrame, k: float) -> np.ndarray:
        """Предсказать SOH независимо для каждого входного фрагмента."""
        return combine(*self.parts(features(frame)), k)


def fit(
    f: pl.DataFrame,
    y: np.ndarray,
    cells: np.ndarray,
    kind: str = "en17",
    seed: int = 42,
    trees: int = 400,
) -> Model:
    """Обучить ElasticNet на логите, затем ExtraTrees на остатках в шкале SOH."""
    if not np.isfinite(y).all() or np.any((y <= 0) | (y >= CEILING)):
        raise ValueError("Некорректный SOH для logit")
    x = design(f, kind)
    w = cell_weights(cells)
    # en8 повторяет старую схему с весами и без стандартизации.
    # en17 сохраняет стандартизацию и равные веса из отдельной версии ElasticNet.
    scaler = StandardScaler().fit(x) if kind == "en17" else None
    if scaler is not None:
        x = scaler.transform(x)
    reg = ElasticNet(
        alpha=ALPHA,
        l1_ratio=L1_RATIO,
        tol=1e-6,
        max_iter=30000,
        precompute=True,
        selection="cyclic",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        reg.fit(x, logit(y / CEILING), sample_weight=None if scaler is not None else w)
    base = CEILING * expit(reg.predict(x))
    forest = make_forest(seed, trees)
    forest.fit(f.select(FOREST).to_numpy(), y - base, sample_weight=w)
    return Model(kind, scaler, reg, forest)


def labeled(data: Path = DATA) -> tuple[pl.DataFrame, int, np.ndarray, np.ndarray]:
    """Загрузить открытую разметку и проверить разделение ячеек."""
    tr, va = [pl.read_parquet(data / f"{s}.parquet") for s in ("train", "val")]
    if set(tr["cell_id"]) & set(va["cell_id"]):
        raise ValueError("Общие ячейки между train и val")
    pool = pl.concat([tr, va])
    if pool["fragment_id"].n_unique() != len(pool) or pool["fragment_id"].null_count():
        raise ValueError("Нарушена уникальность идентификаторов")
    return pool, len(tr), pool["soh"].to_numpy(), pool["cell_id"].to_numpy()


def main() -> None:
    """Проверить модель на val и при полном запуске создать submission.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--model", choices=["en8", "en17"], default="en17")
    parser.add_argument("--weight", type=float, default=DEFAULT_WEIGHT)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.weight <= 1.5:
        parser.error("Нужен коэффициент от 0 до 1.5")
    pool, n, y, cells = labeled(args.data)
    f = features(pool)
    check = fit(f[:n], y[:n], cells[:n], args.model)
    base, delta = check.parts(f[n:])
    val = combine(base, delta, args.weight)
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "fragment_id": pool["fragment_id"][n:],
            "soh": y[n:],
            "base": base,
            "delta": delta,
            "soh_pred": val,
        }
    ).write_csv(results / "val_predictions.csv")
    summary = {
        "version": args.model,
        "alpha": ALPHA,
        "l1_ratio": L1_RATIO,
        "correction_weight": args.weight,
        "bounds": BOUNDS,
        "ceiling": CEILING,
        "seed": 42,
        "trees": check.forest.n_estimators,
        "leaf": 10,
        "max_features": 0.6,
        "n_train": n,
        "n_val": len(val),
        "val_mae_pp": float(np.mean(abs(y[n:] - val)) * 100),
        "val_no_trees_pp": float(np.mean(abs(y[n:] - combine(base, delta, 0))) * 100),
    }
    if not args.validate_only:
        model = fit(f, y, cells, args.model)
        test = pl.read_parquet(
            args.data / "test_unlabeled.parquet", columns=["fragment_id", *INPUTS]
        )
        ids = test["fragment_id"]
        if ids.null_count() or ids.n_unique() != len(test) or set(ids) & set(pool["fragment_id"]):
            raise ValueError("Некорректные идентификаторы теста")
        forecast = np.round(model.predict(test, args.weight), 5)
        if not np.isfinite(forecast).all() or np.any(
            (forecast < BOUNDS[0]) | (forecast > BOUNDS[1])
        ):
            raise ValueError("Некорректные прогнозы")
        pl.DataFrame({"fragment_id": ids, "soh_pred": forecast}).write_csv(
            args.out / "submission.csv"
        )
        summary["final_fit_rows"] = len(pool)
        summary["test_predictions_only"] = {
            "n": len(forecast),
            "at_upper": int((forecast == BOUNDS[1]).sum()),
            "at_lower": int((forecast == BOUNDS[0]).sum()),
        }
    target = "validation.json" if args.validate_only else "metrics.json"
    (results / target).write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(summary)


if __name__ == "__main__":
    main()
