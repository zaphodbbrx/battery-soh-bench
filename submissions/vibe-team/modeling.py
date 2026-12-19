"""Базовые регрессоры по признакам зарядного окна."""

from dataclasses import dataclass

import numpy as np
from features import CHARGE_LEVEL_COLUMNS, LOG_GAIN_COLUMN, PROTOCOL_COLUMNS, VOLTAGE_COLUMNS
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Защитные границы команды охватывают SOH на train (примерно 0,498–1,0905).
# Они сдерживают крайние прогнозы. Валидатор допускает значения больше 0 и до 1,2.
BOUNDS = (0.40, 1.10)


@dataclass(frozen=True)
class Settings:
    """Настройки одной RBF-SVR перед обучением.

    Здесь хранятся параметры ядра, множители групп признаков и правило
    взвешивания окон. Объект создаётся из конфигурации или при поиске
    параметров и передаётся в fit_svr.
    """

    # Стартовая точка поиска задана вручную. Восемь отобранных наборов
    # приходят из selected_model.json. В этом списке есть и сама стартовая точка.
    c: float = 0.5  # Начальная цена ошибки за пределами допуска.
    epsilon: float = 0.025  # В прямом прогнозе ошибки до 2,5 п. п. не штрафуются.
    gamma_factor: float = 1.0  # Единица сохраняет базовый масштаб ядра 1 / (p * Var).
    shape_weight: float = 1.0  # Без изменения масштаба последних 15 признаков.
    protocol_weight: float = 1.0  # Исходный вклад тока, температуры и их взаимодействий.
    voltage_weight: float = 1.0  # Исходный вклад признаков напряжения.
    cell_power: float = 0.5  # Вес окна 1 / sqrt(n) между равным весом окон и равным весом ячеек.
    gain_slope: float = 0.0  # Начинаем без явного тренда. У всех восьми он остался нулевым.
    charge_level_weight: float = 1.0  # Без ослабления шести признаков уровня заряда.


def _gain_trend(x: np.ndarray, center: float, slope: float) -> np.ndarray:
    """Линейная поправка по логарифму прироста заряда вокруг центра."""
    # Для проб с ненулевым наклоном задали предел в две единицы логарифма от медианы.
    return slope * np.clip(x[:, LOG_GAIN_COLUMN] - center, -2.0, 2.0)


def cell_window_weights(cells: np.ndarray, power: float) -> np.ndarray:
    """Веса окон со средним 1 с учётом числа наблюдений для каждой ячейки."""
    _, window_cell, windows_per_cell = np.unique(cells, return_inverse=True, return_counts=True)
    weights = windows_per_cell[window_cell].astype(float) ** -power
    return weights / weights.mean()


@dataclass
class ChargeSVR:
    """Готовая к прогнозу SVR вместе с подготовкой её входа.

    Функция fit_svr сохраняет здесь масштабирование, множители признаков
    и параметры поправки по заряду. Метод predict повторяет подготовку
    для новых окон. Класс используется для прямого прогноза и для оценки
    ошибки линейной регрессии внутри ResidualSVR.
    """

    scaler: StandardScaler
    multipliers: np.ndarray
    svr: SVR
    gain_center: float
    gain_slope: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Прогноз по признакам после масштабирования и поправки."""
        standardized = np.clip(self.scaler.transform(x), -5.0, 5.0)
        scaled = standardized * self.multipliers
        prediction = self.svr.predict(scaled)
        trend = _gain_trend(x, self.gain_center, self.gain_slope)
        return prediction + trend


def fit_svr(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    shape_start: int,
    settings: Settings,
    *,
    scaler: StandardScaler | None = None,
) -> ChargeSVR:
    """Обучение SVR по признакам окна за вычетом заданного тренда."""
    if scaler is None:
        scaler = StandardScaler().fit(x)
    multipliers = np.ones(x.shape[1])
    # Один признак может входить в несколько блоков, например зависеть от
    # напряжения и тока. В этом случае действуют оба множителя.
    multipliers[shape_start:] = settings.shape_weight
    multipliers[list(PROTOCOL_COLUMNS)] *= settings.protocol_weight
    multipliers[list(VOLTAGE_COLUMNS)] *= settings.voltage_weight
    multipliers[list(CHARGE_LEVEL_COLUMNS)] *= settings.charge_level_weight
    # В обучении и прогнозе предел в пять стандартных отклонений ограничивает
    # влияние отдельных выбросов на расстояние. Порог выбран до поиска.
    scaled = np.clip(scaler.transform(x), -5.0, 5.0) * multipliers
    # Базовый масштаб как у gamma="scale" в sklearn. Нижняя граница 1e-12
    # защищает от деления на ноль при исчезающе малом разбросе признаков.
    gamma = settings.gamma_factor / max(scaled.shape[1] * scaled.var(), 1e-12)
    weights = cell_window_weights(cells, settings.cell_power)
    center = float(np.median(x[:, LOG_GAIN_COLUMN]))
    residual = y - _gain_trend(x, center, settings.gain_slope)
    # Технические настройки поиска. 128 МБ кэша на модель и допуск решателя 1e-4.
    estimator = SVR(C=settings.c, epsilon=settings.epsilon, gamma=gamma, cache_size=128, tol=1e-4)
    estimator.fit(scaled, residual, sample_weight=weights)
    return ChargeSVR(scaler, multipliers, estimator, center, settings.gain_slope)


def fit_v1(x: np.ndarray, y: np.ndarray) -> Pipeline:
    """Обучение линейной регрессии с регуляризацией Elastic Net."""
    model = make_pipeline(
        # Дисперсии до 1e-12 соответствует стандартное отклонение до 1e-6.
        VarianceThreshold(threshold=1e-12),
        StandardScaler(),
        # Пара alpha и l1_ratio дала минимум MAE среди сошедшихся вариантов
        # на пяти разбиениях по ячейкам (168 комбинаций, подробнее в METHOD.md).
        # Лимит в 20 000 итераций и точность 1e-5 заданы для численного решения.
        ElasticNet(alpha=0.001, l1_ratio=0.05, max_iter=20000, tol=1e-5, precompute=True),
    )
    return model.fit(x, y)
