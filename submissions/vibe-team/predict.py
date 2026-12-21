"""Прогноз SOH для открытых тестовых окон и запись CSV для сдачи."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import polars as pl
from extended_ensemble import ExtendedEnsemble
from features import feature_matrix
from modeling import BOUNDS, ChargeSVR
from sklearn.pipeline import Pipeline

TEAM_DIR = Path(__file__).resolve().parent
DATA_DIR = TEAM_DIR.parents[1] / "data" / "fragments"  # Выше submissions находится корень проекта.
MAX_SUBMISSION_BYTES = 250_000  # Лимит CSV в байтах из scripts/score_pull_requests.py.


def _clipped_prediction(model: ChargeSVR | Pipeline, matrix: np.ndarray) -> np.ndarray:
    prediction = np.asarray(model.predict(matrix), dtype=float)
    if prediction.shape != (len(matrix),) or not np.isfinite(prediction).all():
        raise ValueError("The model returned nonfinite predictions or an unexpected shape")
    return np.clip(prediction, *BOUNDS)


def _fragment_ids(frame: pl.DataFrame) -> pl.Series:
    if frame.is_empty() or frame.schema.get("fragment_id") != pl.String:
        raise ValueError("The input must be a nonempty table with String fragment_id values")
    identifiers = frame["fragment_id"]
    if identifiers.null_count() or (identifiers.str.strip_chars() == "").any():
        raise ValueError("fragment_id values must not be null or empty")
    if identifiers.n_unique() != frame.height:
        raise ValueError("fragment_id values must be unique")
    return identifiers


def predict_frame(frame: pl.DataFrame, bundle: dict[str, Any]) -> pl.DataFrame:
    """Прогнозы SOH в исходном порядке строк теста."""
    identifiers = _fragment_ids(frame)

    models = bundle["models"]
    if (
        not isinstance(models, list)
        or not models
        or not all(isinstance(m, ChargeSVR) for m in models)
    ):
        raise ValueError("The model bundle must contain a nonempty list of fitted SVRs")
    linear_model = bundle.get("v1")
    # Без заданной доли линейной регрессии её вклад в простую смесь равен нулю.
    # При наличии extended итоговые пять долей берём только из него.
    linear_share = float(bundle.get("v1_weight", 0.0))
    extended = bundle.get("extended")
    if extended is not None and not isinstance(extended, ExtendedEnsemble):
        raise ValueError("Invalid extended ensemble")
    needs_linear_model = bool(linear_share or extended)
    if not 0 <= linear_share <= 1 or (
        needs_linear_model and not isinstance(linear_model, Pipeline)
    ):
        raise ValueError("The v1 weight must be in [0, 1] and use a fitted pipeline if positive")

    matrix, shape_start = feature_matrix(frame)
    if shape_start != bundle["shape_start"]:
        raise ValueError("The feature layout differs from that of the saved model")
    if matrix.ndim != 2 or matrix.shape[0] != frame.height or not np.isfinite(matrix).all():
        raise ValueError("Feature extraction returned a nonfinite or incorrectly shaped matrix")

    svr_predictions = [_clipped_prediction(model, matrix) for model in models]
    prediction = np.mean(svr_predictions, axis=0)
    if needs_linear_model:
        linear_prediction = _clipped_prediction(linear_model, matrix[:, :shape_start])
        if extended:
            prediction = extended.predict(matrix, prediction, linear_prediction)
        else:
            # Для двухкомпонентной смеси доля линейного прогноза задана отдельно.
            prediction = (1 - linear_share) * prediction + linear_share * linear_prediction
    return pl.DataFrame({"fragment_id": identifiers, "soh_pred": prediction})


def save_submission(frame: pl.DataFrame, output: Path) -> int:
    """Атомарная запись CSV с возвратом размера файла в байтах."""
    # Десять знаков после точки выбраны для повторяемой записи. Погрешность
    # округления до 5e-11 SOH пренебрежимо мала относительно ошибок модели.
    content = frame.write_csv(float_precision=10).encode("utf-8")
    if len(content) > MAX_SUBMISSION_BYTES:
        raise ValueError(f"The submission CSV must be at most {MAX_SUBMISSION_BYTES} bytes")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as temp:
            temporary_path = Path(temp.name)
            temp.write(content)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return len(content)


def main(argv: Sequence[str] | None = None) -> int:
    """Точка запуска прогноза для тестовых окон и записи CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=TEAM_DIR / "reports" / "model.joblib")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=TEAM_DIR / "submission.csv")
    args = parser.parse_args(argv)
    input_path = args.data_dir / "test_unlabeled.parquet"
    try:
        if args.output.resolve() in {input_path.resolve(), args.model.resolve()}:
            raise ValueError("The output must differ from the input and model paths")
        bundle = joblib.load(args.model)
        if not isinstance(bundle, dict):
            raise ValueError("The model file must contain a fitted model bundle")
        predictions = predict_frame(pl.read_parquet(input_path), bundle)
        size = save_submission(predictions, args.output)
    except (OSError, ValueError, TypeError, KeyError, pl.exceptions.PolarsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved {predictions.height} predictions ({size} bytes) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
