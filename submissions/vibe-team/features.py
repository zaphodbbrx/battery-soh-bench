"""Признаки SOH из одного зарядного окна шириной 0,2 В."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.integrate import trapezoid
from scipy.signal import savgol_filter

_WINDOW_POINTS = 128  # По формату данных в docs/02-задача-и-данные.md. Между точками 127 шагов.
# Оба порога выбраны для устойчивости вычислений. На train минимальный прирост
# на порядки больше. Эти числа не описывают точность датчика.
_MIN_CHARGE_SPAN = 1e-8  # Нижняя граница делителя формы и аргумента логарифма прироста.
_INCREMENT_FLOOR = 1e-12  # Добавка к каждому шагу. Даже при нулевом приросте доли положительны.
_CHANNELS = ("q_norm", "current", "temperature")
_REQUIRED_COLUMNS = ("v_start", "v_end", *_CHANNELS)
# Эти уровни выбраны вручную. Медиана, квартили и два края описывают,
# где в окне набраны соответствующие доли положительного прироста.
_CHARGE_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
_CHARGE_BINS = 8  # Краткая сводка вместо 127 долей. Семь групп по 16 шагов и одна из 15.

# Общий порядок столбцов задаёт вход линейной регрессии и состав блоков
# признаков для SVR.
_HYBRID_MEASUREMENTS = (
    "v_start",
    "v_end",
    "v_width",
    "q_mean",
    "q_std",
    "q_min",
    "q_max",
    "q_last",
    "q_integral",
    "q_slope",
    "dqdv_mean",
    "dqdv_std",
    "dqdv_min",
    "dqdv_max",
    "dqdv_mid",
    "dqdv_step",
    "current_mean",
    "current_abs_max",
    "current_std",
    "temperature_mean",
    "temperature_std",
    "temperature_min",
    "temperature_max",
)
_HYBRID_CONTEXT = (
    "voltage_squared",
    "current_log",
    "temperature_squared",
    "voltage_current",
    "voltage_temperature",
    "current_temperature",
)
# Девять внутренних точек через 10% ширины окна. На концах форма обычно равна 0 и 1.
_SHAPE_SAMPLE_NAMES = tuple(f"shape_q_{index}" for index in range(9))
_HYBRID_SHAPE = (
    *_SHAPE_SAMPLE_NAMES,
    "shape_integral",
    "shape_std",
    "shape_derivative_std",
    "shape_derivative_q10",
    "shape_derivative_median",
    "shape_derivative_q90",
    "shape_residual_mean",
    "shape_residual_std",
    "flat_window",
)
_HYBRID_GAIN = ("q_span", "q_span_log", "q_offset", "q_span_voltage", "q_span_current")
_HYBRID_NAMES = (*_HYBRID_MEASUREMENTS, *_HYBRID_CONTEXT, *_HYBRID_SHAPE, *_HYBRID_GAIN)

PROTOCOL_COLUMNS = tuple(
    index for index, name in enumerate(_HYBRID_NAMES) if "current" in name or "temperature" in name
)
VOLTAGE_COLUMNS = tuple(
    index
    for index, name in enumerate(_HYBRID_NAMES)
    if name in {"v_start", "v_end", "v_width", "dqdv_step"} or "voltage" in name
)
LOG_GAIN_COLUMN = _HYBRID_NAMES.index("q_span_log")
Q_OFFSET_COLUMN = _HYBRID_NAMES.index("q_offset")
CHARGE_LEVEL_COLUMNS = tuple(
    _HYBRID_NAMES.index(name)
    for name in ("q_mean", "q_min", "q_max", "q_last", "q_integral", "q_offset")
)
# После 52 общих признаков идут пять положений, восемь долей и две сводки
# (концентрация и энтропия). Вместе с 18 признаками формы это 33 столбца.
CHARGE_SHAPE_COLUMNS = tuple(_HYBRID_NAMES.index(name) for name in _HYBRID_SHAPE) + tuple(
    range(len(_HYBRID_NAMES), len(_HYBRID_NAMES) + len(_CHARGE_QUANTILES) + _CHARGE_BINS + 2)
)


def _hybrid_features(
    voltage: np.ndarray,
    charge: np.ndarray,
    smoothed_charge: np.ndarray,
    current: np.ndarray,
    temperature: np.ndarray,
    relative_voltage: np.ndarray,
) -> np.ndarray:
    """Первые 52 признака окна, общие для линейной регрессии и SVR."""
    start, end = voltage[:, 0], voltage[:, -1]
    width = end - start
    # Производную dQ/dV считаем на сетке напряжения конкретного окна.
    charge_derivative = np.array(
        [np.gradient(curve, grid) for curve, grid in zip(smoothed_charge, voltage, strict=True)]
    )
    charge_span = smoothed_charge[:, -1] - smoothed_charge[:, 0]
    # Начальное значение и масштаб убираем из описания формы. Полный прирост
    # и начальный заряд добавляем отдельными признаками ниже.
    normalizer = np.maximum(np.abs(charge_span), _MIN_CHARGE_SPAN)
    shape = (smoothed_charge - smoothed_charge[:, :1]) / normalizer[:, None]
    shape_derivative = np.gradient(shape, relative_voltage, axis=1)
    mean_current = current.mean(axis=1)
    mean_temperature = temperature.mean(axis=1)
    # Для квадратов и произведений выбрали круглые ориентиры. Напряжение
    # отсчитываем от 3,5 В, температуру от 25 град. C в единицах по 20 град. C.
    # При 15 и 35 град. C получаются -0,5 и +0,5. Химию по этим числам не определяем.
    centered_voltage = (start + end) / 2 - 3.5
    scaled_temperature = (mean_temperature - 25) / 20
    shape_sample_positions = np.linspace(0.1, 0.9, len(_SHAPE_SAMPLE_NAMES))
    shape_samples = np.array(
        [np.interp(shape_sample_positions, relative_voltage, row) for row in shape]
    )

    measurements = {
        "v_start": start,
        "v_end": end,
        "v_width": width,
        "q_mean": charge.mean(axis=1),
        "q_std": charge.std(axis=1),
        "q_min": charge.min(axis=1),
        "q_max": charge.max(axis=1),
        "q_last": charge[:, -1],
        "q_integral": trapezoid(charge, voltage, axis=1),
        "q_slope": (charge[:, -1] - charge[:, 0]) / width,
        "dqdv_mean": charge_derivative.mean(axis=1),
        "dqdv_std": charge_derivative.std(axis=1),
        "dqdv_min": charge_derivative.min(axis=1),
        "dqdv_max": charge_derivative.max(axis=1),
        "dqdv_mid": charge_derivative[:, _WINDOW_POINTS // 2],  # Индекс 64, правее середины.
        "dqdv_step": width / (_WINDOW_POINTS - 1),  # Обе границы входят в сетку из 128 точек.
        "current_mean": mean_current,
        "current_abs_max": np.abs(current).max(axis=1),
        "current_std": current.std(axis=1),
        "temperature_mean": mean_temperature,
        "temperature_std": temperature.std(axis=1),
        "temperature_min": temperature.min(axis=1),
        "temperature_max": temperature.max(axis=1),
    }
    context = {
        "voltage_squared": centered_voltage**2,
        "current_log": np.log1p(np.abs(mean_current)),
        "temperature_squared": scaled_temperature**2,
        "voltage_current": centered_voltage * mean_current,
        "voltage_temperature": centered_voltage * scaled_temperature,
        "current_temperature": mean_current * scaled_temperature,
    }
    shape_features = {
        **dict(zip(_SHAPE_SAMPLE_NAMES, shape_samples.T, strict=True)),
        "shape_integral": trapezoid(shape, relative_voltage, axis=1),
        "shape_std": shape.std(axis=1),
        "shape_derivative_std": shape_derivative.std(axis=1),
        # 10-й и 90-й процентили дают типичные пологие и крутые наклоны без крайних выбросов.
        "shape_derivative_q10": np.quantile(shape_derivative, 0.1, axis=1),
        "shape_derivative_median": np.median(shape_derivative, axis=1),
        "shape_derivative_q90": np.quantile(shape_derivative, 0.9, axis=1),
        "shape_residual_mean": (shape - relative_voltage).mean(axis=1),
        "shape_residual_std": (shape - relative_voltage).std(axis=1),
        "flat_window": np.abs(charge_span) < _MIN_CHARGE_SPAN,
    }
    charge_gain = {
        "q_span": charge_span,
        "q_span_log": np.log(normalizer),
        "q_offset": smoothed_charge[:, 0],
        "q_span_voltage": charge_span * centered_voltage,
        "q_span_current": charge_span * mean_current,
    }
    columns = measurements | context | shape_features | charge_gain
    return np.column_stack([columns[name] for name in _HYBRID_NAMES])


def _normalized_charge_features(
    smoothed_charge: np.ndarray, relative_voltage: np.ndarray
) -> np.ndarray:
    """Признаки распределения положительного прироста заряда вдоль окна."""
    # Малая добавка сохраняет конечность логарифма и нормировки на плоских окнах.
    increments = np.maximum(np.diff(smoothed_charge, axis=1), 0) + _INCREMENT_FLOOR
    fractions = increments / increments.sum(axis=1, keepdims=True)
    cumulative = np.column_stack((np.zeros(smoothed_charge.shape[0]), np.cumsum(fractions, axis=1)))
    # Для каждой доли заряда ищем положение в окне, где она набрана.
    quantile_positions = np.array(
        [np.interp(_CHARGE_QUANTILES, row, relative_voltage) for row in cumulative]
    )
    interval_fractions = [
        part.sum(axis=1) for part in np.array_split(fractions, _CHARGE_BINS, axis=1)
    ]
    concentration = np.square(fractions).sum(axis=1)
    entropy = -(fractions * np.log(fractions)).sum(axis=1)
    return np.column_stack((quantile_positions, *interval_fractions, concentration, entropy))


def _read_measurements(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Чтение и проверка границ окон, заряда, тока и температуры."""
    missing = set(_REQUIRED_COLUMNS) - set(frame.columns)
    if missing or frame.is_empty():
        raise ValueError(f"Пустые данные или отсутствуют измерения: {sorted(missing)}")
    start = frame["v_start"].to_numpy().astype(np.float64)
    end = frame["v_end"].to_numpy().astype(np.float64)
    # Ширина окна задана 0,2 В. К относительному допуску NumPy
    # добавляем 1 мкВ абсолютного допуска на округление границ.
    if not np.isfinite([start, end]).all() or not np.allclose(end - start, 0.2, atol=1e-6):
        raise ValueError("Ожидались конечные границы окна напряжения шириной 0,2 В")
    channels = [np.array(frame[channel].to_list(), dtype=np.float64) for channel in _CHANNELS]
    if any(
        channel.shape != (frame.height, _WINDOW_POINTS) or not np.isfinite(channel).all()
        for channel in channels
    ):
        raise ValueError(f"Каждый канал должен содержать {_WINDOW_POINTS} конечных точек")
    return start, end, channels


def feature_matrix(frame: pl.DataFrame) -> tuple[np.ndarray, int]:
    """Матрица из 67 признаков и индекс начала блока формы.

    Извлечение признаков для каждого окна использует только его измерения.
    Обучаемое масштабирование выполняется отдельно после разбиения на фолды.
    """
    start, end, (charge, current, temperature) = _read_measurements(frame)
    voltage = np.linspace(start, end, _WINDOW_POINTS, axis=1)
    relative_voltage = np.linspace(0.0, 1.0, _WINDOW_POINTS)
    # Параметры из configs/benchmark.yaml. На 11 соседних точках сглаживаем
    # заряд полиномом степени 3, чтобы мелкие колебания меньше влияли на производную.
    smoothed_charge = savgol_filter(charge, window_length=11, polyorder=3, axis=1)
    original_features = _hybrid_features(
        voltage, charge, smoothed_charge, current, temperature, relative_voltage
    )
    curve_shape = _normalized_charge_features(smoothed_charge, relative_voltage)
    matrix = np.column_stack((original_features, curve_shape))
    if not np.isfinite(matrix).all():
        raise ValueError("Не удалось извлечь конечные признаки из зарядного окна")
    return matrix, original_features.shape[1]
