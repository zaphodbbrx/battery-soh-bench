"""Train and reproduce the selected source-transfer submission without search reports."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from full_p95 import blend_values
from full_targeted import CandidateTrainer, load_json
from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    feature_matrix,
    joblib,
    np,
    pl,
    save_submission,
    threadpool_limits,
)

CONFIG_PATH = HERE / "configs/selected_transfer.json"
DEFAULT_DATA = ROOT / "data/fragments"
DEFAULT_MODEL = HERE / "reports/selected_transfer/model.joblib"


def trainer_from_config(
    shape: int, threads: int, selection: dict[str, Any], config: dict[str, Any]
) -> CandidateTrainer:
    """Instantiate the shared candidate trainer using only committed parameters."""
    return CandidateTrainer(shape, threads, selection, config["standard"], config["composition"])


def train_transfer(
    frame: pl.DataFrame, config: dict[str, Any], selection: dict[str, Any], threads: int = 4
) -> dict[str, Any]:
    """Refit FULL P95 and the selected transfer correction on public labeled windows."""
    _, shape = feature_matrix(frame)
    trainer = trainer_from_config(shape, threads, selection, config)
    return {
        "shape_start": shape,
        "selection": selection,
        "config": config,
        "full": trainer.fit_candidate(frame, config["full"]),
        "p95": trainer.fit_candidate(frame, config["p95"]),
        "transfer": trainer.fit_candidate(frame, config["transfer"]),
    }


def transfer_blend(
    base: np.ndarray, alternative: np.ndarray, distance: np.ndarray, params: list[float]
) -> np.ndarray:
    """Apply the selected trial's distance-dependent interpolation with FULL P95."""
    low, high, threshold, age_factor = params
    novelty = distance / (distance + threshold)
    age = np.clip((0.97 - base) / 0.12, 0, 1)
    alpha = (low + (high - low) * novelty) * (1 - age + age_factor * age)
    return np.clip(base + alpha * (alternative - base), *BOUNDS)


def predict_transfer(frame: pl.DataFrame, bundle: dict[str, Any]) -> pl.DataFrame:
    """Produce one prediction per fragment using measured curve features only."""
    ids = frame["fragment_id"]
    if ids.null_count() or ids.n_unique() != frame.height:
        raise ValueError("fragment_id must contain unique non-null values")
    x, shape = feature_matrix(frame)
    if shape != bundle["shape_start"]:
        raise ValueError("Feature layout differs from the saved model")
    config = bundle["config"]
    trainer = trainer_from_config(shape, 4, bundle["selection"], config)
    p_full = trainer.predict_candidate(bundle["full"], frame)
    p_p95 = trainer.predict_candidate(bundle["p95"], frame)
    base = blend_values(p_full, p_p95, config["p95_mix"], config["p95_aged_ratio"])
    # The transfer search used the FULL P95 CSV, which stores ten decimal places.
    base = np.round(base, 10)
    transfer = bundle["transfer"]
    alternative = trainer.predict_candidate(transfer, frame)
    distance = transfer["nn"].kneighbors(transfer["distance_scaler"].transform(x))[0].mean(
        axis=1
    ) / np.sqrt(x.shape[1])
    prediction = transfer_blend(base, alternative, distance, config["transfer_mix"])
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite SOH predictions")
    return pl.DataFrame({"fragment_id": ids, "soh_pred": prediction})


def main() -> None:
    """Run training or prediction using the committed selected-transfer configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    train.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    train.add_argument("--threads", type=int, default=4)
    predict = sub.add_parser("predict")
    predict.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    predict.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    predict.add_argument("--output", type=Path, default=TEAM / "submission.csv")
    args = parser.parse_args()
    if args.command == "train":
        if args.threads <= 0:
            parser.error("--threads must be positive")
        frame = pl.concat(
            [pl.read_parquet(args.data_dir / name) for name in ("train.parquet", "val.parquet")]
        )
        with threadpool_limits(limits=args.threads):
            bundle = train_transfer(
                frame, load_json(CONFIG_PATH), load_json(TEAM / "selected_model.json"), args.threads
            )
        args.model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, args.model, compress=3)
        print(f"Fitted {frame.height} windows; saved {args.model}")
    else:
        test_path = args.data_dir / "test_unlabeled.parquet"
        if args.output.resolve() in {args.model.resolve(), test_path.resolve()}:
            parser.error("--output must differ from the model and input paths")
        bundle = joblib.load(args.model)
        with threadpool_limits(limits=4):
            result = predict_transfer(pl.read_parquet(test_path), bundle)
        save_submission(result, args.output)
        print(f"Saved {result.height} predictions to {args.output}")


if __name__ == "__main__":
    main()
