"""Generate and validate CSV from a previously fitted experiment model."""

from run import *
from components import components
from bsb.validate_submission import validate_submission
from bsb.config import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = joblib.load(args.model)
    test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
    x, shape = feature_matrix(test)
    if shape != bundle["shape_start"]:
        raise ValueError("Feature layout mismatch")
    predictions = {}
    for name, model in bundle["models"].items():
        if name == "original":
            predictions[name] = predict_original(model, x)
            predictions.update(components(model, x))
        else:
            predictions[name] = model.predict(x)
    pred = sum(
        weight * np.clip(predictions[name], *BOUNDS)
        for name, weight in bundle["weights"].items()
    )
    save_submission(
        pl.DataFrame(
            {"fragment_id": test["fragment_id"], "soh_pred": np.clip(pred, *BOUNDS)}
        ),
        args.output,
    )
    report = validate_submission(
        args.output, config=load_config(ROOT / "configs/benchmark.yaml")
    )
    assert report.ok, report.errors
    print("Validated", report.n_rows, "rows", flush=True)


if __name__ == "__main__":
    main()
