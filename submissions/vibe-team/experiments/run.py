"""Sequential, resumable train-only screening and official validation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Configure thread limits and module paths before importing numerical libraries.
# ruff: noqa: E402
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("POLARS_MAX_THREADS", "4")
HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
ROOT = TEAM.parents[1]
sys.path.insert(0, str(TEAM))
sys.path.insert(0, str(ROOT / "src"))
import joblib
import numpy as np
import optuna
import polars as pl
import yaml
from extended_ensemble import fit_extended
from features import feature_matrix
from modeling import BOUNDS, Settings, fit_svr, fit_v1
from predict import save_submission
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from validation import groups, splits

from experiments.models.boosting import early_stop_fit, make_model
from experiments.models.weights import weights
from experiments.optimization.search_space import parameters
from experiments.validation.metrics import extended_metrics, objective_score

# Shared experiment API used by command-line runners.
__all__ = [
    "BOUNDS",
    "HERE",
    "ROOT",
    "TEAM",
    "GroupKFold",
    "GroupShuffleSplit",
    "Path",
    "StandardScaler",
    "argparse",
    "dump",
    "early_stop_fit",
    "extended_metrics",
    "feature_matrix",
    "fit_original",
    "groups",
    "joblib",
    "json",
    "make_model",
    "minimize",
    "np",
    "objective_score",
    "optuna",
    "pl",
    "predict_original",
    "save_submission",
    "splits",
    "sys",
    "threadpool_limits",
    "time",
    "weights",
]


def dump(path: Path, value: Any) -> None:
    """Write a JSON artifact atomically."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def fit_original(
    x: np.ndarray,
    y: np.ndarray,
    cells: np.ndarray,
    domains: np.ndarray,
    shape: int,
    sel: dict[str, Any],
) -> dict[str, Any]:
    """Fit the original five-block ensemble using its selected configuration."""
    models = [fit_svr(x, y, cells, shape, Settings(**s)) for s in sel["settings"]]
    anchor = fit_v1(x[:, :shape], y)
    extended = fit_extended(x, y, cells, domains, shape, anchor, sel["extended"])
    return dict(models=models, v1=anchor, extended=extended, shape_start=shape)


def predict_original(bundle: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """Return predictions from the original ensemble."""
    svr = np.mean([np.clip(m.predict(x), *BOUNDS) for m in bundle["models"]], axis=0)
    anchor = np.clip(bundle["v1"].predict(x[:, : bundle["shape_start"]]), *BOUNDS)
    return bundle["extended"].predict(x, svr, anchor)


def main() -> None:
    """Run the requested experiment stage with an explicit compute budget."""
    stages = {
        "analysis": "analyze_data.py",
        "benchmark": "benchmark.py",
        "augmentation": "screen_augmentation.py",
        "interpolation": "screen_interpolation.py",
        "resampling": "screen_resampling.py",
        "features": "screen_features.py",
        "nested": "nested_blend.py",
        "residual": "residual_original.py",
        "quantiles": "quantiles.py",
        "stress": "stress.py",
        "report": "report.py",
        "resources": "resources.py",
        "robust": "robust_blend.py",
        "summary": "summarize.py",
        "diagnostics": "diagnostics.py",
        "components": "components.py",
        "gpr": "screen_gpr.py",
        "joint": "optimization/joint_search.py",
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "suite", *stages], default="train")
    parser.add_argument("--mode", choices=["QUICK", "STANDARD", "FULL"], default="QUICK")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--sampler", choices=["tpe", "random"], default="tpe")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--early-stop", action="store_true")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.trials is not None and args.trials <= 0:
        parser.error("--trials must be positive")
    if args.stage == "suite":
        if args.mode == "FULL" and args.seconds is None:
            parser.error("FULL suite requires --seconds")
        budget = args.seconds or 7200
        deadline = time.monotonic() + budget
        status_dir = HERE / "reports" / args.mode.lower()
        status_dir.mkdir(parents=True, exist_ok=True)
        status_file = status_dir / "suite_status.json"
        status = json.loads(status_file.read_text(encoding="utf8")) if status_file.exists() else {}
        tasks = [
            "train",
            "analysis",
            "benchmark",
            "augmentation",
            "interpolation",
            "resampling",
            "features",
            "nested",
            "residual",
            "quantiles",
            "stress",
            "joint",
            "components",
            "gpr",
            "report",
            "diagnostics",
            "robust",
            "resources",
            "summary",
        ]
        for stage in tasks:
            if status.get(stage) == "complete":
                continue
            remaining = int(deadline - time.monotonic())
            if remaining <= 0:
                break
            command = [
                sys.executable,
                str(HERE / "run.py"),
                "--stage",
                stage,
                "--mode",
                args.mode,
            ]
            if stage == "train":
                command.extend(["--seconds", str(max(1, remaining // 3))])
                if args.trials:
                    command.extend(["--trials", str(args.trials)])
            try:
                subprocess.run(command, check=True, timeout=remaining)
                status[stage] = "complete"
            except subprocess.TimeoutExpired:
                status[stage] = "timeout_resume"
                dump(status_file, status)
                break
            except subprocess.CalledProcessError as exc:
                status[stage] = f"exit_{exc.returncode}"
            dump(status_file, status)
        return
    if args.stage != "train":
        command = [sys.executable, str(HERE / stages[args.stage])]
        if args.stage in ("report", "resources", "robust", "summary", "diagnostics"):
            command.extend(["--mode", args.mode.lower()])
        subprocess.run(command, check=True, timeout=args.seconds)
        return
    config = yaml.safe_load((HERE / "configs/default.yaml").read_text(encoding="utf-8-sig"))
    if args.mode == "FULL" and args.seconds is None:
        parser.error("FULL requires --seconds")
    threads = min(4, max(1, args.threads or config["threads"]))
    out = (
        HERE
        / "reports"
        / (
            "smoke"
            if args.smoke
            else args.mode.lower()
            + ("_random" if args.sampler == "random" else "")
            + ("_early" if args.early_stop else "")
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    data = ROOT / "data/fragments"
    train, val = [pl.read_parquet(data / f"{n}.parquet") for n in ("train", "val")]
    x, shape = feature_matrix(train)
    xv, _ = feature_matrix(val)
    y, yv = train["soh"].to_numpy(), val["soh"].to_numpy()
    cells, source, chem = groups(train)
    domains = np.char.add(np.char.add(source, "/"), chem)
    vcells = np.array(val["cell_id"].to_list())
    _vsource = np.array([c.split("_", 1)[0].lower() for c in vcells])
    vchem = np.array(
        [c.split("_")[2].upper() if c.startswith("sandia_rd_") else "LCO" for c in vcells]
    )
    assert x.shape[1] == 67 and not set(cells) & set(vcells)
    fold_list = list(splits(train, grouped=True))
    if args.smoke:
        fold_list = [f for f in fold_list if f[0].startswith("chem/")][:2]
    sel = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))
    scores, predictions, all_models = {}, {}, {}

    def run_model(
        name: str,
        factory: Callable[[], Any] | None,
        params: dict[str, Any] | None = None,
        method: str = "none",
        power: float = 0.5,
    ) -> dict[str, np.ndarray]:
        path = out / f"{name}_folds.parquet"
        if path.exists() and name == "original":
            previous = pl.read_parquet(path)
            return {
                f: previous.filter(pl.col("fold") == f)["prediction"].to_numpy()
                for f, _, _ in fold_list
            }
        records = []
        result = {}
        for f, tr, te in fold_list:
            assert not set(cells[tr]) & set(cells[te])
            start = time.perf_counter()
            if name == "original":
                model = fit_original(x[tr], y[tr], cells[tr], domains[tr], shape, sel)
                pred = predict_original(model, x[te])
            else:
                model = factory()
                w = weights(y[tr], cells[tr], chem[tr], source[tr], method, power)
                if name == "elastic":
                    model.fit(
                        x[tr],
                        y[tr],
                        standardscaler__sample_weight=w,
                        elasticnet__sample_weight=w,
                    )
                elif args.early_stop and name in ("catboost", "xgboost"):
                    model = early_stop_fit(name, params, threads, x[tr], y[tr], cells[tr], w)
                else:
                    model.fit(x[tr], y[tr], sample_weight=w)
                pred = model.predict(x[te])
            result[f] = np.clip(pred, *BOUNDS)
            records.append(
                pl.DataFrame(
                    {
                        "fold": [f] * len(te),
                        "row": te,
                        "prediction": np.asarray(result[f], dtype=float),
                    }
                )
            )
            print(name, f, round(time.perf_counter() - start, 2), flush=True)
        pl.concat(records).write_parquet(path)
        return result

    def evaluate_folds(preds: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
        return {f: extended_metrics(y[te], preds[f], cells[te]) for f, _, te in fold_list}

    with threadpool_limits(limits=threads):
        predictions["original"] = run_model("original", None)
        scores["original"] = evaluate_folds(predictions["original"])
        dump(out / "baseline_train_folds.json", scores["original"])
        bundle = fit_original(x, y, cells, domains, shape, sel)
        original_val = predict_original(bundle, xv)
        dump(out / "baseline_official.json", extended_metrics(yv, original_val, vcells))
        if args.baseline_only:
            return
        params_by_model = {}
        for name in ("elastic", "catboost", "xgboost", "extra", "forest", "hist"):
            if name in ("catboost", "xgboost"):
                study = optuna.create_study(
                    study_name=f"{args.mode}_{name}",
                    storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
                    load_if_exists=True,
                    direction="minimize",
                    sampler=(
                        optuna.samplers.TPESampler(seed=42)
                        if args.sampler == "tpe"
                        else optuna.samplers.RandomSampler(seed=42)
                    ),
                    pruner=optuna.pruners.MedianPruner(
                        n_startup_trials=5 if args.mode != "QUICK" else 3,
                        n_warmup_steps=2 if args.mode != "QUICK" else 0,
                    ),
                )

                def objective(trial: optuna.Trial, name: str = name) -> float:
                    p = parameters(trial, name, args.mode != "QUICK")
                    method = trial.suggest_categorical(
                        "balance",
                        [
                            "none",
                            "cell",
                            "chemistry",
                            "source",
                            "soh",
                            "density",
                            "combined",
                        ],
                    )
                    power = trial.suggest_float("power", 0.25, 1.0)
                    values = {}
                    for i, (f, tr, te) in enumerate(fold_list):
                        w = weights(y[tr], cells[tr], chem[tr], source[tr], method, power)
                        if args.early_stop:
                            model = early_stop_fit(name, p, threads, x[tr], y[tr], cells[tr], w)
                        else:
                            model = make_model(name, p, threads)
                            model.fit(x[tr], y[tr], sample_weight=w)
                        values[f] = extended_metrics(y[te], model.predict(x[te]), cells[te])
                        trial.report(objective_score(values), i)
                        if trial.should_prune():
                            raise optuna.TrialPruned()
                    trial.set_user_attr("model_params", p)
                    return objective_score(values)

                total = 1 if args.smoke else args.trials or config[args.mode.lower() + "_trials"]
                seconds = args.seconds or config.get(args.mode.lower() + "_seconds", 900)
                remaining = max(0, total - len([t for t in study.trials if t.state.is_finished()]))
                if remaining:
                    study.optimize(objective, n_trials=remaining, timeout=seconds, n_jobs=1)
                best = study.best_trial
                p, method, power = (
                    best.user_attrs["model_params"],
                    best.params["balance"],
                    best.params["power"],
                )
            else:
                p, method, power = {}, "none", 0.5
            params_by_model[name] = dict(params=p, balance=method, power=power)
            predictions[name] = run_model(
                name, lambda name=name, p=p: make_model(name, p, threads), p, method, power
            )
            scores[name] = evaluate_folds(predictions[name])
            model = make_model(name, p, threads)
            w = weights(y, cells, chem, source, method, power)
            if name == "elastic":
                model.fit(x, y, standardscaler__sample_weight=w, elasticnet__sample_weight=w)
            elif args.early_stop and name in ("catboost", "xgboost"):
                model = early_stop_fit(name, p, threads, x, y, cells, w)
            else:
                model.fit(x, y, sample_weight=w)
            all_models[name] = model
            dump(out / "best_params.json", params_by_model)
        val_preds = {
            "original": original_val,
            **{n: m.predict(xv) for n, m in all_models.items()},
        }
        for combo in [("catboost", "xgboost"), ("catboost", "xgboost", "original")]:
            name = "+".join(combo)

            def loss(w: np.ndarray, combo: tuple[str, ...] = combo) -> float:
                return objective_score(
                    evaluate_folds(
                        {
                            f: sum(a * predictions[n][f] for a, n in zip(w, combo, strict=False))
                            for f, _, _ in fold_list
                        }
                    )
                )

            result = minimize(
                loss,
                np.ones(len(combo)) / len(combo),
                method="SLSQP",
                bounds=[(0, 1)] * len(combo),
                constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
            )
            w = np.clip(result.x, 0, 1)
            w /= w.sum()
            predictions[name] = {
                f: sum(a * predictions[n][f] for a, n in zip(w, combo, strict=False))
                for f, _, _ in fold_list
            }
            scores[name] = evaluate_folds(predictions[name])
            val_preds[name] = sum(a * val_preds[n] for a, n in zip(w, combo, strict=False))
            params_by_model[name] = dict(components=list(combo), weights=w.tolist())
        rows = []
        for name, fs in scores.items():
            vm = extended_metrics(yv, val_preds[name], vcells)
            rows.append({"model": name, "screen_score": objective_score(fs), **vm})
            fs["official_val"] = vm
            fs["official_chemistry"] = {
                c: extended_metrics(yv[vchem == c], val_preds[name][vchem == c], vcells[vchem == c])
                for c in np.unique(vchem)
            }
        ranking = pl.DataFrame(rows).sort("screen_score")
        ranking.write_csv(out / "leaderboard.csv")
        dump(out / "metrics.json", scores)
        dump(out / "best_params.json", params_by_model)
        pl.concat(
            [
                pl.DataFrame(
                    {
                        "model": [n] * len(te),
                        "fold": [f] * len(te),
                        "row": te,
                        "cell_id": cells[te],
                        "actual": y[te],
                        "prediction": np.asarray(preds[f], dtype=float),
                    }
                )
                for n, preds in predictions.items()
                for f, _, te in fold_list
            ]
        ).write_parquet(out / "oof_predictions.parquet")
        joblib.dump(
            {"original": bundle, "models": all_models, "params": params_by_model},
            out / "models.joblib",
            compress=3,
        )
        test = pl.read_parquet(data / "test_unlabeled.parquet")
        xt, _ = feature_matrix(test)
        best_name = ranking["model"][0]
        if best_name == "original":
            pred = predict_original(bundle, xt)
        elif best_name in all_models:
            pred = all_models[best_name].predict(xt)
        else:
            spec = params_by_model[best_name]
            pred = sum(
                w * (predict_original(bundle, xt) if n == "original" else all_models[n].predict(xt))
                for n, w in zip(spec["components"], spec["weights"], strict=False)
            )
        save_submission(
            pl.DataFrame({"fragment_id": test["fragment_id"], "soh_pred": np.clip(pred, *BOUNDS)}),
            out / "submission.csv",
        )
        print(ranking.write_csv(), flush=True)


if __name__ == "__main__":
    main()
