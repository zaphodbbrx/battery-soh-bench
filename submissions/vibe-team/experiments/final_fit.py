"""Refit a previously selected candidate on public train+val and validate test CSV."""

from __future__ import annotations

from components import components
from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    argparse,
    dump,
    feature_matrix,
    fit_original,
    groups,
    joblib,
    json,
    make_model,
    np,
    pl,
    predict_original,
    save_submission,
    threadpool_limits,
    weights,
)

from bsb.config import load_config
from bsb.validate_submission import validate_submission


def main() -> None:
    """Refit a selected configuration on all public labeled data."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    parser.add_argument(
        "--candidate",
        choices=["screen", "robust", "component", "component_strict"],
        default="screen",
    )
    args = parser.parse_args()
    root = HERE / "reports" / args.mode
    out = root / f"final_{args.candidate}"
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads((root / "best_params.json").read_text())
    rank = pl.read_csv(root / "leaderboard.csv")
    name = rank["model"][0]
    if args.candidate == "robust":
        robust = json.loads((root / "robust/metrics.json").read_text())
        composition = dict(zip(robust["components"], robust["weights"], strict=False))
    elif args.candidate.startswith("component"):
        folder = (
            "component_blend_strict" if args.candidate == "component_strict" else "component_blend"
        )
        composition = json.loads((root / folder / "metrics.json").read_text())["weights"]
    elif name in params and "components" in params[name]:
        composition = dict(zip(params[name]["components"], params[name]["weights"], strict=False))
    else:
        composition = {name: 1.0}
    composition = {n: w for n, w in composition.items() if w > 1e-8}
    total = sum(composition.values())
    composition = {n: w / total for n, w in composition.items()}
    frame = pl.concat(
        [pl.read_parquet(ROOT / "data/fragments" / f"{n}.parquet") for n in ("train", "val")]
    )
    x, shape = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    domains = np.char.add(np.char.add(source, "/"), chem)
    test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
    xt, _ = feature_matrix(test)
    models = {}
    pred = np.zeros(test.height)
    selection = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))
    with threadpool_limits(limits=2):
        component_names = set(selection["extended"]["weights"])
        if component_names & composition.keys():
            model = fit_original(x, y, cells, domains, shape, selection)
            models["original"] = model
            original_components = components(model, xt)
        for n, weight in composition.items():
            if n in component_names:
                pred += weight * original_components[n]
                continue
            if n == "original":
                model = fit_original(x, y, cells, domains, shape, selection)
                p = predict_original(model, xt)
            else:
                cfg = params[n]
                model = make_model(n, cfg["params"], 2)
                w = weights(y, cells, chem, source, cfg["balance"], cfg["power"])
                if n == "elastic":
                    model.fit(
                        x,
                        y,
                        standardscaler__sample_weight=w,
                        elasticnet__sample_weight=w,
                    )
                else:
                    model.fit(x, y, sample_weight=w)
                p = model.predict(xt)
            models[n] = model
            pred += weight * np.clip(p, *BOUNDS)
    path = out / "submission.csv"
    save_submission(
        pl.DataFrame({"fragment_id": test["fragment_id"], "soh_pred": np.clip(pred, *BOUNDS)}),
        path,
    )
    config = load_config(ROOT / "configs/benchmark.yaml")
    validation = validate_submission(path, config=config)
    assert validation.ok, validation.errors
    joblib.dump(
        {"models": models, "weights": composition, "shape_start": shape},
        out / "model.joblib",
        compress=3,
    )
    dump(
        out / "metadata.json",
        {
            "selected_on": "train OOF only",
            "fit_windows": frame.height,
            "fit_cells": len(np.unique(cells)),
            "candidate": args.candidate,
            "weights": composition,
            "submission_rows": validation.n_rows,
            "valid": validation.ok,
        },
    )
    print("Validated", validation.n_rows, "rows", composition, flush=True)


if __name__ == "__main__":
    main()
