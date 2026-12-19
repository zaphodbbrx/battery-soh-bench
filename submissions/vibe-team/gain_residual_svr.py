"""SVR с трендом по приросту заряда и SVR для коррекции линейного прогноза."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from features import (
    CHARGE_SHAPE_COLUMNS,
    LOG_GAIN_COLUMN,
    PROTOCOL_COLUMNS,
    Q_OFFSET_COLUMN,
    VOLTAGE_COLUMNS,
)
from modeling import BOUNDS, ChargeSVR, Settings, cell_window_weights, fit_svr, fit_v1
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Остаток использует форму и условия измерения. Масштаб прироста заряда
# входит в явное слагаемое модели через LOG_GAIN_COLUMN.
# Индексы из features.py с нуля. Границы окна занимают места 0 и 1,
# квадрат центрированного напряжения — 23. Первые 29 столбцов содержат
# 23 сводки и 6 признаков условий. Так мы исключаем произведение тока на прирост.
GAIN_VOLTAGE_COLUMNS = tuple(i for i in VOLTAGE_COLUMNS if i in (0, 1, 23))
GAIN_PROTOCOL_COLUMNS = tuple(i for i in PROTOCOL_COLUMNS if i < 29)
GAIN_COLUMNS = (
    *CHARGE_SHAPE_COLUMNS,
    *GAIN_VOLTAGE_COLUMNS,
    *GAIN_PROTOCOL_COLUMNS,
    Q_OFFSET_COLUMN,
)


@dataclass(frozen=True)
class GainSettings:
    """Настройки одной модели с явным вкладом прироста заряда.

    В них входят параметры тренда, ядра SVR и множители признаков.
    Функция fit_extended берёт эти значения из конфигурации для каждой из
    четырёх моделей и передаёт их в fit_gain_svr.
    """

    # Четыре набора из 263 проверенных на train. Диапазоны поиска есть в METHOD.md.
    c: float  # Цена превышения допуска.
    epsilon: float  # Допуск для остатка в логарифмической шкале SOH.
    gamma: float  # Множитель скорости убывания сходства, как gamma_factor в прямой SVR.
    beta: float  # Наклон тренда. При нуле этот регрессор обходится без тренда.
    gain_shift: float  # Добавка к приросту, смягчающая логарифм вблизи нуля.
    shape: float  # Масштаб 33 признаков формы в расстоянии между окнами.
    voltage: float  # Масштаб трёх признаков напряжения.
    protocol: float  # Масштаб 12 признаков тока, температуры и их взаимодействий.
    offset: float  # Масштаб начального заряда.
    cell_power: float  # Степень n в делителе веса окна ячейки с n окнами.


def _shifted_log_gain(matrix: np.ndarray, shift: float) -> np.ndarray:
    """Численно устойчивый логарифм суммы прироста заряда и сдвига."""
    return np.logaddexp(matrix[:, LOG_GAIN_COLUMN], np.log(shift))


@dataclass
class GainSVR:
    """Обученная модель формы кривой с поправкой по приросту заряда.

    Функция fit_gain_svr сохраняет здесь преобразование признаков,
    регрессор, настройки и центр логарифмического тренда. ExtendedEnsemble
    берёт среднее прогнозов четырёх таких моделей.
    """

    scaler: StandardScaler
    multipliers: np.ndarray
    model: SVR
    settings: GainSettings
    center: float

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        """Прогноз SOH из суммы тренда и остатка в логарифмической шкале."""
        standardized = np.clip(self.scaler.transform(matrix[:, GAIN_COLUMNS]), -5, 5)
        scaled = standardized * self.multipliers
        log_soh = self.model.predict(scaled) + self.trend(matrix)
        return np.exp(log_soh)

    def trend(self, matrix: np.ndarray) -> np.ndarray:
        """Вклад прироста при фиксированной форме и условиях измерения."""
        gain = _shifted_log_gain(matrix, self.settings.gain_shift)
        # При отклонении логарифма от медианы на 3 отношение уже достигает
        # exp(3) ~ 20 в одну из сторон. Дальше влияние тренда ограничили вручную.
        return self.settings.beta * np.clip(gain - self.center, -3, 3)


def fit_gain_svr(
    matrix: np.ndarray, target: np.ndarray, cells: np.ndarray, settings: GainSettings
) -> GainSVR:
    """Обучение SVR на разности между логарифмом SOH и заданным трендом."""
    multipliers = np.array(
        [
            *([settings.shape] * len(CHARGE_SHAPE_COLUMNS)),
            *([settings.voltage] * len(GAIN_VOLTAGE_COLUMNS)),
            *([settings.protocol] * len(GAIN_PROTOCOL_COLUMNS)),
            settings.offset,
        ]
    )
    scaler = StandardScaler().fit(matrix[:, GAIN_COLUMNS])
    # Как в прямой SVR, ограничиваем выбросы пятью стандартными отклонениями,
    # а знаменатель при расчёте gamma защищаем от нулевой дисперсии.
    scaled = np.clip(scaler.transform(matrix[:, GAIN_COLUMNS]), -5, 5) * multipliers
    gamma = settings.gamma / max(scaled.shape[1] * scaled.var(), 1e-12)
    gain = _shifted_log_gain(matrix, settings.gain_shift)
    # Кэш в 90 МБ и допуск решателя 5e-4 зафиксированы для серии опытов с трендом.
    estimator = SVR(C=settings.c, epsilon=settings.epsilon, gamma=gamma, cache_size=90, tol=5e-4)
    fitted = GainSVR(scaler, multipliers, estimator, settings, float(np.median(gain)))
    residual = np.log(target) - fitted.trend(matrix)
    estimator.fit(scaled, residual, sample_weight=cell_window_weights(cells, settings.cell_power))
    return fitted


@dataclass(frozen=True)
class ResidualSettings:
    """Настройки блока поправки к линейному прогнозу.

    Объект хранит параметры SVR, вес линейного прогноза при построении
    остатков и предельную величину поправки. Он поступает в
    fit_residual_svr из конфигурации ансамбля.
    """

    # Выбор из 274 вариантов по проверкам на train, раздел extended.residual.
    svr: Settings  # У выбранной поправки обнулены признаки тока и температуры.
    anchor_weight: float  # 1,0 означает вычитание всего линейного прогноза из цели.
    max_adjustment: float  # Предел 0,25 из стартовой сетки ограничивает поправку до +/-25 п. п.


@dataclass
class ResidualSVR:
    """Линейная регрессия и обученная SVR для поправки к её прогнозу.

    Функция fit_residual_svr сохраняет обе модели и границу признаков для
    линейной регрессии. ExtendedEnsemble использует прогноз с
    ограниченной поправкой как отдельный компонент.
    """

    svr: ChargeSVR
    anchor: Pipeline
    shape_start: int
    settings: ResidualSettings

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        """Линейный прогноз с поправкой, ограниченной по величине."""
        linear_prediction = np.clip(self.anchor.predict(matrix[:, : self.shape_start]), *BOUNDS)
        weighted_linear_prediction = self.settings.anchor_weight * linear_prediction
        adjusted_prediction = weighted_linear_prediction + self.svr.predict(matrix)
        adjustment = adjusted_prediction - linear_prediction
        max_adjustment = self.settings.max_adjustment
        return linear_prediction + np.clip(adjustment, -max_adjustment, max_adjustment)


def fit_residual_svr(
    matrix: np.ndarray,
    target: np.ndarray,
    cells: np.ndarray,
    shape_start: int,
    anchor: Pipeline,
    settings: ResidualSettings,
) -> ResidualSVR:
    """Обучение SVR на ошибках линейной регрессии для отложенных ячеек."""
    linear_features = matrix[:, :shape_start]

    def predict_held_cells(train_rows: np.ndarray, held_rows: np.ndarray) -> np.ndarray:
        training_features = linear_features[train_rows]
        training_target = target[train_rows]
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always", ConvergenceWarning)
            regression = fit_v1(training_features, training_target)
        # При предупреждении о сходимости даём решателю запас в 20 раз
        # относительно обычных 20 000 итераций, сохраняя ту же регуляризацию.
        if any(issubclass(message.category, ConvergenceWarning) for message in messages):
            regression.set_params(elasticnet__max_iter=400_000)
            regression.fit(training_features, training_target)
        return np.clip(regression.predict(linear_features[held_rows]), *BOUNDS)

    # Опорный прогноз каждого окна строит линейная регрессия, обученная
    # на других ячейках. Так SVR видит ошибки, характерные для новых ячеек.
    # Для этого внутреннего шага выбрали четыре группы. В каждом проходе
    # три группы служат обучением, на четвёртой считаем ошибки.
    held_predictions = np.empty(len(target))
    for train_rows, held_rows in GroupKFold(4).split(matrix, target, cells):
        held_predictions[held_rows] = predict_held_cells(train_rows, held_rows)
    residual = target - settings.anchor_weight * held_predictions
    model = fit_svr(matrix, residual, cells, shape_start, settings.svr)
    return ResidualSVR(model, anchor, shape_start, settings)
