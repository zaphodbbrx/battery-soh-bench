"""QT20 с калибровкой Responsive для оценки SOH по одному окну заряда."""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from calibration import BOUNDS, WIDTH, Calibration
from scipy.signal import savgol_filter
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "fragments"
CEILING = 1.10
ALPHA, L1_RATIO = 0.0002, 0.75
DEFAULT_WEIGHT = 0.58  # Ветвь Responsive с регрессией на 17 признаках.
QT_ALPHA, QT_WEIGHT = 0.0015, 0.35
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
    if not np.allclose(hi - lo, WIDTH, rtol=0, atol=1e-6):
        raise ValueError("Ширина окна должна составлять 0,2 В")
    prefix = q[:, 12] - q[:, 0]
    ratio = (q[:, 24] - q[:, 12]) / np.maximum(prefix, 1e-8)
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
            "prefix": prefix,
            "growth": np.log(np.clip(ratio, 0.6, 1.8)),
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


def design(f: pl.DataFrame, kind: str, current_limit: float = np.inf) -> np.ndarray:
    """Выбрать признаки линейной части для основного или контрольного варианта."""
    if kind == "en17":
        return f.select(FULL).to_numpy()
    if kind == "en8":
        return f.select([*SHORT[:6], "std_tree", "slope_tree"]).to_numpy()
    if kind not in ("q19", "qt20"):
        raise ValueError(f"Неизвестная модель {kind}")

    # Убираем отдельный Δq, сохраняя log(Δq) и взаимодействия Δq с формой.
    inputs = [key for key in FULL if key != "dq"]
    a = f.select(inputs).to_numpy().copy()
    current = a[:, inputs.index("current")]
    if current_limit > 0:
        high = current > current_limit
        current[high] = current_limit * (1.0 + np.log(current[high] / current_limit))
    q = f["q_mean"].to_numpy()
    extra = [
        (f["v_mid"].to_numpy() - 3.7) ** 2,
        q * f["spread"].to_numpy(),
        q * f["slope"].to_numpy(),
    ]
    if kind == "qt20":
        extra.append(current * ((f["temperature"].to_numpy() - 25.0) / 10.0))
    return np.column_stack([a, *extra])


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
    current_limit: float

    def parts(self, f: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть исходную оценку SOH и поправку без умножения на вес."""
        x = design(f, self.kind, self.current_limit)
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
    current_limit = float(f["current"].max()) if kind in ("q19", "qt20") else np.inf
    x = design(f, kind, current_limit)
    w = cell_weights(cells)
    # Только историческая en8 использует веса ячеек в самой регрессии.
    scaler = StandardScaler().fit(x) if kind != "en8" else None
    if scaler is not None:
        x = scaler.transform(x)
    reg = ElasticNet(
        alpha=QT_ALPHA if kind in ("q19", "qt20") else ALPHA,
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
    return Model(kind, scaler, reg, forest, current_limit)


@dataclass
class QT20:
    """Две регрессии с отдельными лесами и общей калибровкой формы кривой."""

    responsive: Model
    extended: Model
    calibration: Calibration

    @classmethod
    def train(
        cls,
        f: pl.DataFrame,
        y: np.ndarray,
        cells: np.ndarray,
        kind: str = "qt20",
        seed: int = 42,
        trees: int = 400,
    ) -> QT20:
        """Обучить обе ветви с нуля на одном и том же разбиении."""
        if kind not in ("q19", "qt20"):
            raise ValueError("Нужна расширенная регрессия Q19 или QT20")
        return cls(
            fit(f, y, cells, "en17", seed, trees),
            fit(f, y, cells, kind, seed, trees),
            Calibration.fit(f, y, cells),
        )

    def components(self, f: pl.DataFrame, k: float = QT_WEIGHT) -> dict[str, np.ndarray]:
        """Смешать прогнозы по активности поправок исходной Responsive."""
        base, delta = self.responsive.parts(f)
        ref, activity = self.calibration.adjust(f, base, base + DEFAULT_WEIGHT * delta)
        base, delta = self.extended.parts(f)
        candidate, _ = self.calibration.adjust(f, base, base + k * delta)
        weight = self.calibration.blend_weight(activity)
        return {
            "responsive": ref,
            "extended": candidate,
            "weight": weight,
            "soh_pred": ref + weight * (candidate - ref),
        }

    def predict(self, frame: pl.DataFrame, k: float = QT_WEIGHT) -> np.ndarray:
        """Рассчитать прогнозы независимо по пяти входным полям."""
        return self.components(features(frame), k)["soh_pred"]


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
    parser.add_argument("--model", choices=["qt20", "q19", "en17", "en8"], default="qt20")
    parser.add_argument("--weight", type=float, help="Вес леса в выбранной регрессии")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    extended = args.model in ("qt20", "q19")
    k = args.weight if args.weight is not None else (QT_WEIGHT if extended else DEFAULT_WEIGHT)
    if not 0 <= k <= 1.5:
        parser.error("Нужен коэффициент от 0 до 1.5")
    pool, n, y, cells = labeled(args.data)
    f = features(pool)

    def train(rows: int) -> QT20 | Model:
        if extended:
            return QT20.train(f[:rows], y[:rows], cells[:rows], args.model)
        return fit(f[:rows], y[:rows], cells[:rows], args.model)

    check = train(n)
    if isinstance(check, QT20):
        predictions = check.components(f[n:], k)
    else:
        base, delta = check.parts(f[n:])
        predictions = {"base": base, "delta": delta, "soh_pred": combine(base, delta, k)}
    val = predictions["soh_pred"]
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"fragment_id": pool["fragment_id"][n:], "soh": y[n:], **predictions}).write_csv(
        results / "val_predictions.csv"
    )
    summary = {
        "version": args.model,
        "alpha": QT_ALPHA if extended else ALPHA,
        "l1_ratio": L1_RATIO,
        "correction_weight": k,
        "bounds": BOUNDS,
        "ceiling": CEILING,
        "seed": 42,
        "trees_per_forest": 400,
        "leaf": 10,
        "max_features": 0.6,
        "n_train": n,
        "n_val": len(val),
        "val_mae_pp": float(np.mean(abs(y[n:] - val)) * 100),
        "val_p95_pp": float(np.percentile(abs(y[n:] - val) * 100, 95)),
    }
    if extended:
        summary["responsive"] = {"alpha": ALPHA, "correction_weight": DEFAULT_WEIGHT}
    if not args.validate_only:
        model = train(len(pool))
        test = pl.read_parquet(
            args.data / "test_unlabeled.parquet", columns=["fragment_id", *INPUTS]
        )
        ids = test["fragment_id"]
        if ids.null_count() or ids.n_unique() != len(test) or set(ids) & set(pool["fragment_id"]):
            raise ValueError("Некорректные идентификаторы теста")
        forecast = np.round(model.predict(test, k), 5)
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
