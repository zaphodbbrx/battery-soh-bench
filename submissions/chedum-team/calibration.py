"""Поправки Responsive и выбор веса второй ветви по форме одного окна."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BOUNDS = (0.45, 1.0)
MORPH = [
    "v_mid",
    "peak",
    "spread",
    "slope",
    "v_spread",
    "v_slope",
    "shape_min",
    "shape_max",
    "moment2",
    "moment3",
]
WIDTH = 0.2


def ramp(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Линейный переход от нуля к единице, в том числе при убывании аргумента."""
    return np.clip((x - lo) / (hi - lo), 0, 1)


def soft_top(y: np.ndarray, tau: float) -> np.ndarray:
    """Плавное ограничение сверху рядом со 100 % SOH."""
    return 1.0 - tau * np.logaddexp(0.0, (1.0 - y) / tau)


def terminal(f: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Восстановить наклон конца кривой по последнему из 16 участков."""
    q = f["q_end"].to_numpy()
    relative = np.maximum(0, f["shape_15"].to_numpy())
    return q, relative, relative * f["dq"].to_numpy() / WIDTH


def prefix_design(f: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Умножение всей кривой на константу сохраняет третий признак."""
    d = np.maximum(f["prefix"].to_numpy(), 1e-8)
    v = f["v_mid"].to_numpy()
    temp = f["temperature"].to_numpy()
    relative = np.log1p(np.maximum(f["q_start"].to_numpy(), 0.0) / d)
    return np.column_stack([v, temp, relative]), np.log(d)


@dataclass
class Prefix:
    """Калибровка привязки начального прироста заряда к SOH."""

    scaler: StandardScaler
    model: Ridge
    rms: float

    @staticmethod
    def weights() -> np.ndarray:
        """Усилить регуляризацию температурного коэффициента после стандартизации."""
        return np.array([1.0, 0.03, 1.0])

    @classmethod
    def fit(cls, f: pl.DataFrame, y: np.ndarray, cells: np.ndarray) -> Prefix | None:
        """Обучить Ridge с равным суммарным весом каждой подходящей ячейки."""
        x, logd = prefix_design(f)
        growth = f["growth"].to_numpy()
        valid = (
            (f["prefix"].to_numpy() > 0)
            & (f["q_start"].to_numpy() < 0.16)
            & (growth > 0)
            & (growth < np.log(1.7))
            & (y < 1.0)
        )
        labels, inv, counts = np.unique(cells[valid], return_inverse=True, return_counts=True)
        if valid.sum() < 20 or len(labels) < 4:
            return None
        w = 1.0 / counts[inv]
        w /= w.mean()
        scaler = StandardScaler().fit(x[valid])
        train_x = scaler.transform(x[valid]) * cls.weights()
        train_y = logd[valid] - np.log(y[valid])
        model = Ridge(alpha=1.0).fit(train_x, train_y, sample_weight=w)
        rms = float(np.sqrt(np.mean((train_y - model.predict(train_x)) ** 2)))
        return cls(scaler, model, rms)

    def error(self, f: pl.DataFrame) -> np.ndarray:
        """Вычесть оценку log(d / SOH) из наблюдаемого log(d)."""
        x, logd = prefix_design(f)
        return logd - self.model.predict(self.scaler.transform(x) * self.weights())


@dataclass
class Calibration:
    """Общие для обеих ветвей статистики обучающей части."""

    scaler: StandardScaler
    precision: np.ndarray
    horizon: float
    cell_median: float
    prefix: Prefix | None
    iqr: float

    @classmethod
    def fit(cls, f: pl.DataFrame, y: np.ndarray, cells: np.ndarray) -> Calibration:
        """Оценить разброс формы, продолжение кривой и распределение SOH."""
        x = f.select(MORPH).to_numpy()
        scaler = StandardScaler().fit(x)
        cov = np.cov(scaler.transform(x).T)
        precision = np.linalg.inv(cov + 0.01 * np.eye(len(MORPH)))
        q, _, slope = terminal(f)
        early_cut = (q >= 0.60 * y) & (slope > 1e-6) & (q < y)
        if early_cut.any():
            h = float(
                np.clip(np.median((y[early_cut] - q[early_cut]) / slope[early_cut]), 0, WIDTH)
            )
        else:
            h = WIDTH / 2
        cell_averages = np.array([y[cells == cell].mean() for cell in np.unique(cells)])
        return cls(
            scaler,
            precision,
            h,
            float(np.median(cell_averages)),
            Prefix.fit(f, y, cells),
            float(np.subtract(*np.percentile(y, [75, 25]))),
        )

    def adjust(
        self, f: pl.DataFrame, base: np.ndarray, raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть прогноз ветви и активность самой сильной локальной поправки."""
        x = self.scaler.transform(f.select(MORPH).to_numpy())
        distance = np.sqrt(np.maximum(0.0, np.mean((x @ self.precision) * x, axis=1)))
        excess = (np.maximum(distance - 3.0, 0.0) / 0.5) ** 2
        risk = excess / (1.0 + excess)
        q, ratio, slope = terminal(f)
        tail_weight = ramp(q, 0.45, 0.75) * ramp(ratio, 0.8, 0.65) * ramp(distance, 0.65, 1.30)
        tail = soft_top(q + self.horizon * slope, 0.01)
        soft = soft_top(raw, 0.0075)
        # Сохраняем порядок операций исходной Responsive у границ диапазона.
        guarded = np.clip(soft + risk * (self.cell_median - soft), *BOUNDS)
        guarded = guarded + (1 - risk) * (soft_top(raw, 0.0065) - soft)
        core = np.clip((1 - tail_weight) * guarded + tail_weight * tail, *BOUNDS)
        q0 = f["q_start"].to_numpy()
        start = f["shape_00"].to_numpy()
        end = f["shape_15"].to_numpy()
        if self.prefix is not None:
            excess = self.prefix.error(f) - 1.65 * self.prefix.rms
            weight = (
                (f["prefix"].to_numpy() > 0)
                * ramp(f["growth"].to_numpy(), 0, 0.08)
                * ramp(q0, 0.1, 0.05)
                * (1 - tail_weight)
                # Учитываем насыщение исходной регрессии.
                * np.maximum(ramp(base, 0.99, 1.0), risk)
                * ramp(excess, -0.55, -0.30)
                * np.maximum(ramp(end, 1.40, 1.50), ramp(start, 0.40, 0.20))
            )
            estimate = np.exp(np.clip(excess, -0.22, 0))
        else:
            weight = np.zeros(len(f))
            estimate = core
        prefix = core + 0.25 * weight * (estimate - core)
        # Отдельная оценка для широкого плато с большим приростом заряда.
        shoulder_weight = (
            ramp(f["dq"].to_numpy(), 0.40, 0.60)
            * ramp(start, 0.25, 0.12)
            * ramp(end, 2.0, 1.3)
            * (1 - ramp(tail_weight, 0.4, 0.6))
        )
        shoulder_estimate = np.clip(q / 0.85, 0.8, 1.0)
        pred = prefix + 0.25 * shoulder_weight * (shoulder_estimate - prefix)
        activity = np.maximum.reduce([tail_weight, weight, shoulder_weight])
        return np.clip(pred, *BOUNDS), activity

    def blend_weight(self, activity: np.ndarray) -> np.ndarray:
        """Уменьшить вес второй ветви при узком диапазоне SOH или сильной поправке."""
        return np.clip(self.iqr / 0.10, 0, 1) * np.clip(1 - 2 * activity, 0, 1)
