"""Проверка выбранной конфигурации и обучение модели для сабмита."""

import argparse
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import polars as pl
from extended_ensemble import fit_extended
from features import feature_matrix
from modeling import BOUNDS, Settings, fit_svr, fit_v1
from scipy.stats import qmc
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from validation import (
    baseline_matrix,
    context_probe,
    criterion,
    domain_labels,
    fit_baseline,
    fit_probe,
    metrics,
    splits,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Fold = tuple[str, np.ndarray, np.ndarray]
Predictions = dict[str, np.ndarray]


class PreparedFold(NamedTuple):
    """Один фолд с общими данными для проверки нескольких настроек SVR.

    Функция prepare сохраняет номера обучающих и отложенных строк,
    масштабировщик с обучающей части и линейный прогноз на отложенной.
    Поиск параметров и валидация берут эти значения из одного объекта.
    """

    train_rows: np.ndarray
    held_rows: np.ndarray
    scaler: StandardScaler
    v1_prediction: np.ndarray


Prepared = dict[str, PreparedFold]


def candidates() -> Iterator[Settings]:
    """Начальные настройки SVR и варианты по последовательности Соболя."""
    # Стартовая точка и 4 * 3 сочетания заданы вручную. Проверяем, помогает ли
    # ослабление протокола или изменение вклада формы. Одна точка повторяется.
    yield Settings()
    for protocol in (0.0, 0.25, 0.5, 1.0):
        for shape in (0.25, 1.0, 2.0):
            yield Settings(shape_weight=shape, protocol_weight=protocol)
    # Восемь координат на вариант, 2**7 = 128 вариантов в первом поиске.
    # Число 42 фиксирует перемешивание, как seed в configs/benchmark.yaml.
    for point in qmc.Sobol(d=8, scramble=True, seed=42).random_base2(m=7):
        c, epsilon, gamma, shape, protocol, voltage, cell, gain = point
        # Диапазоны заданы до отбора. Для C и gamma перебираем порядки величин
        # от 10**(-1.5) до 10**1.2 и от 10**(-1.75) до 10**0.35 соответственно.
        # Допуск от 0,3 до 4,5 п. п. задаём линейно. Округление до пяти знаков
        # фиксирует точность сетки. Индекс int(u * k) выбирает один из k уровней.
        yield Settings(
            c=round(float(10 ** (-1.5 + 2.7 * c)), 5),
            epsilon=round(float(0.003 + 0.042 * epsilon), 5),
            gamma_factor=round(float(10 ** (-1.75 + 2.1 * gamma)), 5),
            shape_weight=(0.45, 0.85, 1.4, 2.1)[int(shape * 4)],
            protocol_weight=(0.0, 0.25, 0.55, 1.0, 1.4)[int(protocol * 5)],
            voltage_weight=(0.25, 0.6, 1.0, 1.4)[int(voltage * 4)],
            cell_power=(0.0, 0.25, 0.5, 0.75)[int(cell * 4)],
            # Повтор нуля отводит половину диапазона вариантам без тренда.
            gain_slope=(0.0, 0.0, 0.025, 0.06)[int(gain * 4)],
        )


def refinements(leaders: list[Settings]) -> Iterator[Settings]:
    """Варианты настроек рядом с лидерами первого этапа на train."""
    for rank, leader in enumerate(leaders):
        # По 2**4 = 16 соседей на лидера. Семь координат меняются, вес
        # напряжения и степень веса ячейки наследуются. 74 + ранг задаёт
        # отдельную воспроизводимую последовательность для каждого лидера.
        points = qmc.Sobol(d=7, scramble=True, seed=74 + rank).random_base2(m=4)
        for c, epsilon, gamma, shape, protocol, gain, level in points:
            # Ширину окрестности задали вручную. Меняем C и gamma в пределах
            # множителя sqrt(10) в обе стороны, допуск в пределах 10**0,325 ~ 2,11.
            # Масштаб формы меняется от половины до полутора исходных значений.
            # Для уровня заряда сравниваем отключение, ослабление и полный вклад.
            yield replace(
                leader,
                c=round(float(leader.c * 10 ** (c - 0.5)), 5),
                epsilon=round(float(leader.epsilon * 10 ** (0.65 * (epsilon - 0.5))), 5),
                gamma_factor=round(float(leader.gamma_factor * 10 ** (gamma - 0.5)), 5),
                shape_weight=round(float(leader.shape_weight * (0.5 + shape)), 5),
                protocol_weight=(0.0, 0.2, 0.5, leader.protocol_weight)[int(protocol * 4)],
                gain_slope=(0.0, leader.gain_slope, 0.04, 0.09)[int(gain * 4)],
                charge_level_weight=(0.0, 0.35, 1.0)[int(level * 3)],
            )


def prepare(
    frame: pl.DataFrame, x: np.ndarray, shape_start: int, folds: Iterable[Fold]
) -> tuple[np.ndarray, np.ndarray, Prepared]:
    """Подготовка фолдов с масштабировщиком и линейными прогнозами."""
    y = frame["soh"].to_numpy()
    cells = np.asarray(frame["cell_id"].to_list())
    prepared = {}
    for name, train_rows, held_rows in folds:
        if set(cells[train_rows]) & set(cells[held_rows]):
            raise ValueError(f"Cell overlap in {name}")
        scaler = StandardScaler().fit(x[train_rows])
        v1 = fit_v1(x[train_rows, :shape_start], y[train_rows])
        v1_prediction = np.clip(v1.predict(x[held_rows, :shape_start]), *BOUNDS)
        prepared[name] = PreparedFold(train_rows, held_rows, scaler, v1_prediction)
    return y, cells, prepared


def predict_folds(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    shape_start: int,
    prepared: Prepared,
    settings: Settings,
) -> Predictions:
    """Прогнозы на отложенных строках для одной настройки SVR."""
    predictions = {}
    for name, fold in prepared.items():
        train_rows = fold.train_rows
        model = fit_svr(
            x[train_rows],
            y[train_rows],
            cells[train_rows],
            shape_start,
            settings,
            scaler=fold.scaler,
        )
        predictions[name] = np.clip(model.predict(x[fold.held_rows]), *BOUNDS)
    return predictions


def fold_metrics(
    y: np.ndarray,
    cells: np.ndarray,
    prepared: Prepared,
    predictions: Predictions,
    v1_weight: float = 0.0,
) -> dict:
    """Метрики смеси с заданной долей линейного прогноза на каждом фолде."""
    report = {}
    for name, (_, held_rows, _, linear_prediction) in prepared.items():
        mixture = (1 - v1_weight) * predictions[name] + v1_weight * linear_prediction
        report[name] = metrics(y[held_rows], mixture, cells[held_rows])
    return report


def anchor_predictions(prepared: Prepared) -> Predictions:
    """Линейные прогнозы в порядке отложенных строк каждого фолда."""
    return {name: fold.v1_prediction for name, fold in prepared.items()}


def mean_predictions(predictions: list[Predictions]) -> Predictions:
    """Средние прогнозы моделей на одних и тех же фолдах."""
    return {
        name: np.mean([model_predictions[name] for model_predictions in predictions], axis=0)
        for name in predictions[0]
    }


def search(frame: pl.DataFrame, x: np.ndarray, shape_start: int, jobs: int, output: Path) -> dict:
    """Подбор блока SVR и его смеси с линейным прогнозом на train."""
    y, cells, prepared = prepare(frame, x, shape_start, splits(frame, grouped=True))
    v1 = fold_metrics(y, cells, prepared, anchor_predictions(prepared))
    settings = list(dict.fromkeys(candidates()))
    initial_count = len(settings)
    print(
        f"Searching {initial_count} initial settings on {len(prepared)} train-only folds",
        flush=True,
    )

    ranked = []
    predictions = []

    def score_mixtures(setting_ids: tuple[int, ...], held_predictions: Predictions) -> None:
        # Четыре контрольные доли от чистой SVR до равной смеси. Пять итоговых
        # весов подобраны отдельно по отложенным прогнозам, см. METHOD.md.
        for v1_weight in (0.0, 0.2, 0.4, 0.5):
            report = fold_metrics(y, cells, prepared, held_predictions, v1_weight)
            ranked.append((criterion(report, v1), setting_ids, v1_weight, report))

    def screen(parallel: joblib.Parallel, first_setting: int) -> None:
        # По 16 задач в пакете для удобства распределения работы и вывода прогресса.
        for start in range(first_setting, len(settings), 16):
            batch = settings[start : start + 16]
            predictions.extend(
                parallel(
                    joblib.delayed(predict_folds)(x, y, cells, shape_start, prepared, p)
                    for p in batch
                )
            )
            for index in range(start, start + len(batch)):
                score_mixtures((index,), predictions[index])
            print(
                f"{len(predictions)}/{len(settings)} best {min(r[0] for r in ranked):.4f}",
                flush=True,
            )

    with joblib.Parallel(n_jobs=jobs, prefer="threads") as parallel:
        screen(parallel, 0)
        # Бюджет уточнения — 64 проверки, по 16 для четырёх разных лидеров.
        initial_leaders = list(dict.fromkeys(row[1][0] for row in sorted(ranked)))[:4]
        settings = list(
            dict.fromkeys([*settings, *refinements([settings[i] for i in initial_leaders])])
        )
        screen(parallel, initial_count)
    ranked.sort(key=lambda row: row[0])
    # Вручную задали четыре размера ансамбля для сравнения. Для самого
    # большого нужны восемь разных настроек, независимо от доли линейной части.
    leaders = list(dict.fromkeys(row[1][0] for row in ranked))[:8]
    for count in (2, 3, 5, 8):
        setting_ids = tuple(leaders[:count])
        score_mixtures(setting_ids, mean_predictions([predictions[i] for i in setting_ids]))
    ranked.sort(key=lambda row: row[0])
    chosen = ranked[0]
    pure = next(item for item in ranked if item[2] == 0)

    def describe(item: tuple[float, tuple[int, ...], float, dict]) -> dict:
        score, setting_ids, v1_weight, metrics_by_fold = item
        return {
            "score": score,
            "settings": [asdict(settings[i]) for i in setting_ids],
            "v1_weight": v1_weight,
            "metrics": metrics_by_fold,
        }

    record = {
        "n_settings": len(settings),
        "v1": v1,
        "selected": describe(chosen),
        "best_pure_svr": describe(pure),
        "ranking": [describe(item) for item in ranked],
    }
    output.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Selected: {chosen[1]} v1_weight={chosen[2]} score={chosen[0]:.4f}", flush=True)
    return record["selected"]


def evaluate(
    frame: pl.DataFrame, x: np.ndarray, shape_start: int, train_size: int, selection: dict
) -> dict:
    """Метрики конфигурации на val и отложенных доменах."""
    official = ("val", np.arange(train_size), np.arange(train_size, frame.height))
    y, cells, prepared = prepare(frame, x, shape_start, [official, *splits(frame)])
    svr_predictions = [
        predict_folds(x, y, cells, shape_start, prepared, Settings(**p))
        for p in selection["settings"]
    ]
    baseline = baseline_matrix(frame, ROOT)
    baseline_predictions = {
        name: fit_baseline(baseline[tr], y[tr]).predict(baseline[te])
        for name, (tr, te, _, _) in prepared.items()
    }
    context = context_probe(frame)
    context_predictions = {
        name: fit_probe(context[tr], y[tr]).predict(context[te])
        for name, (tr, te, _, _) in prepared.items()
    }
    svr = mean_predictions(svr_predictions)
    reports = {
        "selected": fold_metrics(y, cells, prepared, svr, selection["v1_weight"]),
        "v1": fold_metrics(y, cells, prepared, anchor_predictions(prepared)),
        "public_baseline": fold_metrics(y, cells, prepared, baseline_predictions),
        "context_probe": fold_metrics(y, cells, prepared, context_predictions),
    }
    extended = selection.get("extended")
    if extended:
        domains = domain_labels(frame)
        extended_predictions = {}
        for name, fold in prepared.items():
            train_rows = fold.train_rows
            anchor = fit_v1(x[train_rows, :shape_start], y[train_rows])
            model = fit_extended(
                x[train_rows],
                y[train_rows],
                cells[train_rows],
                domains[train_rows],
                shape_start,
                anchor,
                extended,
            )
            extended_predictions[name] = model.predict(
                x[fold.held_rows], svr[name], fold.v1_prediction
            )
        reports["previous_v2"] = reports["selected"]
        reports["selected"] = fold_metrics(y, cells, prepared, extended_predictions)
    return reports


def fit_submission(
    frame: pl.DataFrame, matrix: np.ndarray, shape_start: int, selection: dict
) -> dict:
    """Обучение итогового ансамбля на всех размеченных окнах train и val."""
    target = frame["soh"].to_numpy()
    cells = np.asarray(frame["cell_id"].to_list())
    v1_weight = selection["v1_weight"]
    extended = selection.get("extended")
    models = [
        fit_svr(matrix, target, cells, shape_start, Settings(**settings))
        for settings in selection["settings"]
    ]
    anchor = fit_v1(matrix[:, :shape_start], target) if v1_weight or extended else None
    artifact = {
        "shape_start": shape_start,
        "models": models,
        "v1": anchor,
        "v1_weight": v1_weight,
    }
    if extended:
        artifact["extended"] = fit_extended(
            matrix, target, cells, domain_labels(frame), shape_start, anchor, extended
        )
    return artifact


def main() -> None:
    """Точка запуска обучения, валидации и сохранения модели."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "fragments")
    parser.add_argument("--output-dir", type=Path, default=HERE / "reports")
    parser.add_argument("--selection", type=Path, default=HERE / "selected_model.json")
    parser.add_argument("--search", action="store_true", help="повторить подбор блока SVR на train")
    parser.add_argument("--jobs", type=int, default=4)  # Четыре параллельные задачи поиска.
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train = pl.read_parquet(args.data_dir / "train.parquet")
    # Один поток численных библиотек на задачу исключает вложенный параллелизм.
    with threadpool_limits(limits=1):
        selection = (
            json.loads(args.selection.read_text(encoding="utf-8"))
            if args.selection.exists()
            else {}
        )
        if args.search:
            x_train, shape_start = feature_matrix(train)
            result = search(train, x_train, shape_start, args.jobs, args.output_dir / "search.json")
            selection.update({k: result[k] for k in ("settings", "v1_weight")})
            args.selection.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        elif not selection:
            parser.error(f"selection not found: {args.selection}")
        val = pl.read_parquet(args.data_dir / "val.parquet")
        frame = pl.concat([train, val])
        x, shape_start = feature_matrix(frame)
        diagnostics = evaluate(frame, x, shape_start, train.height, selection)
        (args.output_dir / "validation.json").write_text(
            json.dumps(diagnostics, indent=2, allow_nan=False), encoding="utf-8"
        )
        artifact = fit_submission(frame, x, shape_start, selection)
        temporary = args.output_dir / "model.tmp"
        joblib.dump(artifact, temporary, compress=3)  # Умеренное сжатие файла модели без потерь.
        temporary.replace(args.output_dir / "model.joblib")
    print(f"Fitted selected ensemble on {frame.height} windows", flush=True)


if __name__ == "__main__":
    main()
