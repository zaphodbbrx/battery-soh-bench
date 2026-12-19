"""RBF-SVR с учётом корреляций внутри блоков признаков и весами обучающих окон."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from features import (
    CHARGE_LEVEL_COLUMNS,
    CHARGE_SHAPE_COLUMNS,
    PROTOCOL_COLUMNS,
    VOLTAGE_COLUMNS,
)
from scipy.spatial.distance import cdist
from sklearn.svm import SVR

# Технические параметры и границу среза задали вручную.
_PREDICTION_BATCH_SIZE = 512  # До 512 окон за раз. Матрица 512 * 3977 в float64 занимает 15,5 МиБ.
_WHITENING_REGULARIZATION = 0.5  # Ограничивает усиление слабых направлений величиной sqrt(2).
_AGED_SOH_THRESHOLD = 0.90  # Отдельно учитываем потерю более 10% ёмкости, как в validation.py.


@dataclass(frozen=True)
class BalancedSettings:
    """Настройки SVR с балансировкой обучающих окон.

    Параметры из конфигурации задают ядро и вклад окон разных ячеек,
    источников, химий и уровней SOH. Их использует fit_balanced_svr.
    """

    # Здесь повторён выбранный набор из extended.balanced в selected_model.json.
    # Это точка 24 при счёте с нуля в серии Соболя для полных блоков с
    # поправкой на корреляции (seed=684). Расчёт из её координат приведён в METHOD.md.
    gamma: float = 0.15211918155048876  # Скорость убывания сходства, уже в масштабе ядра.
    c: float = 0.8339845759788631  # Цена ошибки за пределами допуска.
    epsilon: float = 0.010419629899784923  # При обучении допускаем примерно 1,04 п. п.
    protocol_strength: float = 1.4  # Множитель квадрата расстояния по уровню заряда и условиям.
    cell_power: float = 0.5  # Каждое из n окон ячейки получает исходный вес 1 / sqrt(n).
    domain_power: float = 0.55  # Вес окна делится на суммарный вес домена в степени 0,55.
    age_factor: float = 1.5  # До общей нормировки вес окна с SOH ниже 0,90 выше на 50%.


@dataclass
class _Block:
    """Сохранённое преобразование одной группы признаков.

    Здесь хранятся номера столбцов, центр, масштаб и поправка на
    корреляции, рассчитанные в _fit_block. BalancedSVR использует их,
    когда переводит признаки новых окон в координаты для ядра.
    """

    columns: list[int]
    center: np.ndarray
    spread: np.ndarray
    active: np.ndarray
    whitening: np.ndarray
    divisor: float

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Координаты блока после масштабирования и поправки на корреляции."""
        scaled = np.clip((x[:, self.columns] - self.center) / self.spread, -5.0, 5.0)
        return ((scaled * self.active) @ self.whitening) / self.divisor


def _block_columns(n_features: int) -> list[list[int]]:
    """Списки столбцов пяти непересекающихся групп признаков."""
    # Взаимодействия напряжения с током или температурой входят в блок протокола.
    protocol = set(PROTOCOL_COLUMNS)
    voltage = set(VOLTAGE_COLUMNS) - protocol
    shape = set(CHARGE_SHAPE_COLUMNS)
    level = set(CHARGE_LEVEL_COLUMNS)
    gain = set(range(n_features)) - protocol - voltage - shape - level
    return [sorted(b) for b in (gain, shape, voltage, level, protocol)]


def _fit_block(x: np.ndarray, columns: list[int]) -> _Block:
    """Центр, масштаб и поправка на корреляции по обучающим окнам."""
    values = x[:, columns]
    standard_deviation = np.std(values, axis=0)
    lower_quantile, center, upper_quantile = np.quantile(values, [0.2, 0.5, 0.8], axis=0)
    # Для нормального распределения расстояние между 20-м и 80-м процентилями
    # равно примерно 1,68 стандартного отклонения. Медиана задаёт центр.
    # Нижний предел в 30% обычного разброса выбран на случай совпадения квантилей.
    spread = np.maximum((upper_quantile - lower_quantile) / 1.68, 0.3 * standard_deviation)
    # Порог 1e-9 исключает почти постоянные столбцы. Для них делитель 1
    # предотвращает деление на ноль, а маска active обнуляет результат.
    active = (spread > 1e-9) & (standard_deviation > 1e-9)
    spread = np.where(active, spread, 1.0)
    # Пять масштабов от медианы — выбранный запас для редких значений на обоих этапах.
    scaled = np.clip((values - center) / spread, -5.0, 5.0) * active

    # Ослабляем направления, которые повторяются в коррелирующих признаках.
    # Ноль отсекает отрицательную погрешность округления. Степень -0,5 даёт
    # обратный квадратный корень из собственного значения с добавкой.
    eigenvalues, eigenvectors = np.linalg.eigh(scaled.T @ scaled / len(scaled))
    inverse_scale = (np.maximum(eigenvalues, 0.0) + _WHITENING_REGULARIZATION) ** -0.5
    whitening = eigenvectors @ np.diag(inverse_scale) @ eigenvectors.T

    # Деление на корень из числа активных столбцов уравновешивает вклад групп разного размера.
    divisor = np.sqrt(max(int(active.sum()), 1))
    return _Block(columns, center, spread, active, whitening, divisor)


def _coordinate_groups(blocks: list[_Block], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Координаты кривой и условий измерения для двух слагаемых расстояния."""
    gain, shape, voltage, charge_level, protocol = (block.transform(x) for block in blocks)
    # После возведения расстояний в квадрат получаем среднее по трём блокам
    # кривой и по двум блокам условий. Поэтому в делителях стоят корни.
    curve_coordinates = np.column_stack((gain, shape, voltage)) / np.sqrt(3)
    context_coordinates = np.column_stack((charge_level, protocol)) / np.sqrt(2)
    return curve_coordinates, context_coordinates


def _kernel(
    left: tuple[np.ndarray, np.ndarray],
    right: tuple[np.ndarray, np.ndarray],
    settings: BalancedSettings,
) -> np.ndarray:
    """Матрица RBF по взвешенной сумме квадратов двух расстояний."""
    # Расстояния и экспонента считаются в float32, как при подборе параметров.
    curve_distance = cdist(left[0], right[0], "sqeuclidean").astype(np.float32)
    context_distance = cdist(left[1], right[1], "sqeuclidean").astype(np.float32)
    distance = curve_distance + settings.protocol_strength * context_distance
    return np.exp(-settings.gamma * distance).astype(np.float64)


def _training_weights(
    y: np.ndarray, cells: np.ndarray, domains: np.ndarray, settings: BalancedSettings
) -> np.ndarray:
    """Веса по ячейкам и доменам с повышенным вкладом окон с низким SOH."""
    _, cell_indices, windows_per_cell = np.unique(cells, return_inverse=True, return_counts=True)
    weights = windows_per_cell[cell_indices].astype(float) ** -settings.cell_power
    _, domain_indices = np.unique(domains, return_inverse=True)
    domain_weight = np.bincount(domain_indices, weights=weights)
    weights *= domain_weight[domain_indices] ** -settings.domain_power
    weights *= np.where(y < _AGED_SOH_THRESHOLD, settings.age_factor, 1.0)
    return weights / weights.mean()


@dataclass
class BalancedSVR:
    """Готовая SVR, которая считает сходство окон своим ядром.

    Функция fit_balanced_svr сохраняет здесь регрессор, преобразования
    групп признаков и координаты обучающих окон. Во время прогноза они
    нужны для сравнения с новыми окнами. Этот прогноз входит в ансамбль
    отдельным компонентом.
    """

    blocks: list[_Block]
    train_coordinates: tuple[np.ndarray, np.ndarray]
    model: SVR
    settings: BalancedSettings

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Прогноз SOH с расчётом матрицы ядра по частям для экономии памяти."""
        if x.ndim != 2 or x.shape[1] != sum(len(b.columns) for b in self.blocks):
            raise ValueError("Unexpected feature layout for balanced SVR")
        curve_coordinates, context_coordinates = _coordinate_groups(self.blocks, x)
        prediction = np.empty(len(x), dtype=float)
        for start in range(0, len(x), _PREDICTION_BATCH_SIZE):
            part = slice(start, start + _PREDICTION_BATCH_SIZE)
            query = (curve_coordinates[part], context_coordinates[part])
            similarities = _kernel(query, self.train_coordinates, self.settings)
            prediction[part] = self.model.predict(similarities)
        return prediction


def fit_balanced_svr(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    domains: np.ndarray,
    settings: BalancedSettings,
) -> BalancedSVR:
    """Обучение преобразований признаков и SVR с весами окон."""
    if not len(x) or x.ndim != 2 or x.shape[1] != max(CHARGE_SHAPE_COLUMNS) + 1:
        raise ValueError("Expected nonempty windows with the full feature layout")
    if any(values.shape != (len(x),) for values in (y, cells, domains)):
        raise ValueError("Targets, cell identifiers and domain labels must match the windows")
    blocks = [_fit_block(x, columns) for columns in _block_columns(x.shape[1])]
    coordinates = _coordinate_groups(blocks, x)
    # Точность остановки решателя 1e-4 оставлена той же, что при поиске ядра.
    model = SVR(kernel="precomputed", C=settings.c, epsilon=settings.epsilon, tol=1e-4)
    model.fit(
        _kernel(coordinates, coordinates, settings),
        y,
        sample_weight=_training_weights(y, cells, domains, settings),
    )
    return BalancedSVR(blocks, coordinates, model, settings)
