"""Обучение дополнительных компонентов и смешивание пяти прогнозов."""

from dataclasses import dataclass

import numpy as np
from balanced_svr import BalancedSettings, BalancedSVR, fit_balanced_svr
from gain_residual_svr import (
    GainSettings,
    GainSVR,
    ResidualSettings,
    ResidualSVR,
    fit_gain_svr,
    fit_residual_svr,
)
from modeling import BOUNDS, Settings
from sklearn.pipeline import Pipeline


@dataclass
class ExtendedEnsemble:
    """Дополнительные модели и веса пяти прогнозов.

    Функция fit_extended создаёт этот объект и сохраняет в нём блок
    моделей по приросту заряда, поправку к линейной регрессии и SVR с
    балансировкой. При проверке и при расчёте сабмита метод predict
    получает ещё два готовых прогноза от линейной регрессии и блока
    прямых SVR. Здесь они объединяются в один прогноз.
    """

    gain: list[GainSVR]
    residual: ResidualSVR
    balanced: BalancedSVR
    weights: dict[str, float]

    def predict(self, matrix: np.ndarray, svr: np.ndarray, v1: np.ndarray) -> np.ndarray:
        """Взвешенное среднее прогнозов после ограничения их диапазона."""
        gain_predictions = [np.clip(model.predict(matrix), *BOUNDS) for model in self.gain]
        component_predictions = {
            "v1": v1,
            "svr": svr,
            "gain": np.mean(gain_predictions, axis=0),
            "residual": np.clip(self.residual.predict(matrix), *BOUNDS),
            "balanced": np.clip(self.balanced.predict(matrix), *BOUNDS),
        }
        result = sum(
            self.weights[name] * prediction for name, prediction in component_predictions.items()
        )
        if not np.isfinite(result).all():
            raise ValueError("The extended ensemble returned nonfinite predictions")
        return result


def fit_extended(
    matrix: np.ndarray,
    target: np.ndarray,
    cells: np.ndarray,
    domains: np.ndarray,
    shape_start: int,
    anchor: Pipeline,
    config: dict,
) -> ExtendedEnsemble:
    """Обучение трёх дополнительных блоков ансамбля по конфигурации."""
    # Доли получены на отложенных прогнозах train, их расчёт приведён в METHOD.md.
    # Неотрицательные веса с суммой 1 сохраняют общий диапазон пяти прогнозов.
    weights = config["weights"]
    if (
        weights.keys() != {"v1", "svr", "gain", "residual", "balanced"}
        or not all(weight >= 0 for weight in weights.values())
        or not np.isclose(sum(weights.values()), 1.0)
    ):
        raise ValueError("Expected nonnegative ensemble weights summing to one")
    gain = [fit_gain_svr(matrix, target, cells, GainSettings(**p)) for p in config["gain"]]
    if not gain:
        raise ValueError("Expected at least one charge-gain SVR")
    residual_config = config["residual"].copy()
    residual_config["svr"] = Settings(**residual_config["svr"])
    residual_settings = ResidualSettings(**residual_config)
    residual = fit_residual_svr(matrix, target, cells, shape_start, anchor, residual_settings)
    balanced = fit_balanced_svr(
        matrix, target, cells, domains, BalancedSettings(**config["balanced"])
    )
    return ExtendedEnsemble(gain, residual, balanced, weights)
