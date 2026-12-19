"""Budgeted continuation of STANDARD, prioritizing transfer and aged cells."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import psutil
from catboost import CatBoostError
from components import components
from run import (
    BOUNDS,
    HERE,
    ROOT,
    TEAM,
    dump,
    extended_metrics,
    feature_matrix,
    fit_original,
    groups,
    joblib,
    make_model,
    np,
    optuna,
    pl,
    predict_original,
    save_submission,
    splits,
    threadpool_limits,
    weights,
)
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost.core import XGBoostError

from bsb.config import load_config
from bsb.validate_submission import validate_submission


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON from disk."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def target_score(scores: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]]) -> float:
    """Absolute pp loss with explicit penalty for degraded transfer/aged scores."""
    terms = [
        ("chem/NCA", "cell_mae", 0.19),
        ("chem/NMC", "cell_mae", 0.19),
        ("chem/NCA", "aged_cell_mae", 0.20),
        ("chem/NCA", "p95", 0.055),
        ("chem/NMC", "p95", 0.055),
        ("source/sandia", "aged_cell_mae", 0.12),
        ("source/sandia", "cell_mae", 0.06),
        ("chem/LFP", "cell_mae", 0.03),
    ]
    for key in ("cells/1", "cells/2", "cells/3"):
        terms += [(key, "aged_cell_mae", 0.025), (key, "cell_mae", 0.015)]
    total = mass = penalty = 0.0
    guarded = {
        ("chem/NCA", "cell_mae"),
        ("chem/NMC", "cell_mae"),
        ("chem/NCA", "aged_cell_mae"),
        ("chem/NCA", "p95"),
        ("chem/NMC", "p95"),
        ("source/sandia", "aged_cell_mae"),
    }
    for fold, metric, weight in terms:
        if fold not in scores or scores[fold][metric] is None:
            continue
        value = scores[fold][metric]
        base = reference[fold][metric]
        total += weight * value
        mass += weight
        if (fold, metric) in guarded and base is not None:
            penalty += weight * max(0.0, value - base)
    if not mass:
        raise ValueError("No valid targeted fold metrics")
    return float((total + 2.5 * penalty) / mass)


def transfer_guard(scores: dict[str, dict[str, Any]], standard: dict[str, Any]) -> bool:
    """Allow at most 0.05 pp regression in the prioritized cell-level metrics."""
    checks = [
        ("chem/NCA", "cell_mae"),
        ("chem/NMC", "cell_mae"),
        ("chem/NCA", "aged_cell_mae"),
        ("source/sandia", "aged_cell_mae"),
    ]
    return all(scores[fold][metric] <= standard[fold][metric] + 0.05 for fold, metric in checks)


def model_params(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert trial parameters into an estimator configuration."""
    common = dict(learning_rate=cfg["lr"])
    if cfg["model"] == "catboost":
        return dict(
            **common,
            iterations=cfg["iterations"],
            depth=cfg["depth"],
            l2_leaf_reg=cfg["reg"],
            bootstrap_type="Bernoulli",
            subsample=cfg["subsample"],
            rsm=cfg["columns"],
            loss_function={"rmse": "RMSE", "mae": "MAE", "huber": "Huber:delta=0.03"}[cfg["loss"]],
        )
    return dict(
        **common,
        n_estimators=cfg["iterations"],
        max_depth=cfg["depth"],
        reg_lambda=cfg["reg"],
        reg_alpha=cfg["alpha"],
        subsample=cfg["subsample"],
        colsample_bytree=cfg["columns"],
        min_child_weight=cfg["child"],
        objective={
            "rmse": "reg:squarederror",
            "mae": "reg:absoluteerror",
            "huber": "reg:pseudohubererror",
        }[cfg["loss"]],
    )


def suggest(trial: optuna.Trial) -> dict[str, Any]:
    """Sample a complete candidate configuration from Optuna."""
    return dict(
        model=trial.suggest_categorical("model", ["catboost", "xgboost"]),
        learning=trial.suggest_categorical("learning", ["residual", "direct"]),
        prior=trial.suggest_categorical("prior", ["standard", "original"]),
        features=trial.suggest_categorical("features", ["original67", "pca15", "both"]),
        balance=trial.suggest_categorical(
            "balance", ["none", "cell", "chemistry", "source", "combined", "density"]
        ),
        power=trial.suggest_float("power", 0.2, 1.0),
        age=trial.suggest_float("age", 0.0, 18.0),
        rare=trial.suggest_float("rare", 0.0, 1.5),
        lr=trial.suggest_float("lr", 0.02, 0.2, log=True),
        iterations=trial.suggest_int("iterations", 80, 350),
        depth=trial.suggest_int("depth", 2, 6),
        reg=trial.suggest_float("reg", 0.1, 25.0, log=True),
        alpha=trial.suggest_float("alpha", 1e-4, 1.0, log=True),
        child=trial.suggest_float("child", 1.0, 15.0),
        subsample=trial.suggest_float("subsample", 0.65, 1.0),
        columns=trial.suggest_float("columns", 0.6, 1.0),
        loss=trial.suggest_categorical("loss", ["rmse", "mae", "huber"]),
        shrink=trial.suggest_float("shrink", 0.1, 1.0),
        limit=trial.suggest_float("limit", 0.015, 0.15, log=True),
        gate=trial.suggest_categorical("gate", ["none", "soft", "strong"]),
    )


def sample_weights(
    y: np.ndarray, cells: np.ndarray, chem: np.ndarray, source: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    """Compute fold-local sample weights for chemistry and aging."""
    w = weights(y, cells, chem, source, cfg["balance"], cfg["power"])
    w *= 1 + cfg["age"] * np.maximum(0, 0.9 - y)
    w *= np.where(np.isin(chem, ["NCA", "NMC"]), 1 + cfg["rare"], 1.0)
    w = np.clip(w, 0.05, 30.0)
    return w / w.mean()


def prepare_features(
    x: np.ndarray,
    base: np.ndarray,
    mode: str,
    scaler: StandardScaler | None = None,
    pca: PCA | None = None,
) -> tuple[np.ndarray, StandardScaler | None, PCA | None]:
    """Transform features and append the base SOH forecast."""
    if mode == "original67":
        return np.column_stack([x, base]), None, None
    if scaler is None:
        scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    if pca is None:
        pca = PCA(n_components=15, random_state=42).fit(scaled)
    projected = pca.transform(scaled)
    a = projected if mode == "pca15" else np.column_stack([x, projected])
    return np.column_stack([a, base]), scaler, pca


def correction(
    model: Any, features: np.ndarray, base: np.ndarray, distance: np.ndarray, cfg: dict[str, Any]
) -> np.ndarray:
    """Apply a bounded direct or residual correction to the base forecast."""
    raw = model.predict(features)
    delta = raw if cfg["learning"] == "residual" else raw - base
    factor = (
        1.0
        if cfg["gate"] == "none"
        else np.exp(-distance / (1.5 if cfg["gate"] == "soft" else 0.5))
    )
    return np.clip(
        base + cfg["shrink"] * factor * np.clip(delta, -cfg["limit"], cfg["limit"]),
        *BOUNDS,
    )


class CandidateTrainer:
    """Fit and predict fixed candidate configurations without search artifacts."""

    def __init__(
        self,
        shape: int,
        threads: int,
        selection: dict[str, Any],
        standard: dict[str, Any],
        composition: dict[str, float],
    ) -> None:
        self.shape = shape
        self.threads = threads
        self.sel = selection
        self.standard = standard
        self.composition = composition

    def fit_priors(
        self, x: np.ndarray, y: np.ndarray, cells: np.ndarray, chem: np.ndarray, source: np.ndarray
    ) -> tuple[dict[str, Any], Any]:
        """Fit the original ensemble and STANDARD CatBoost on the supplied data."""
        domains = np.char.add(np.char.add(source, "/"), chem)
        base = fit_original(x, y, cells, domains, self.shape, self.sel)
        tree = self.standard["catboost"]
        w = weights(y, cells, chem, source, tree["balance"], tree["power"])
        cat = make_model("catboost", tree["params"], self.threads).fit(x, y, sample_weight=w)
        return base, cat

    def predict_priors(self, bundle: tuple[dict[str, Any], Any], x: np.ndarray) -> np.ndarray:
        """Return STANDARD and original predictions in that order."""
        base, cat = bundle
        p = components(base, x)
        p["catboost"] = np.clip(cat.predict(x), *BOUNDS)
        standard = sum(w * p[n] for n, w in self.composition.items() if w > 1e-9)
        return np.column_stack([np.clip(standard, *BOUNDS), predict_original(base, x)])

    def inner_priors(
        self, x: np.ndarray, y: np.ndarray, cells: np.ndarray, chem: np.ndarray, source: np.ndarray
    ) -> np.ndarray:
        """Build cross-fitted prior predictions using disjoint cell groups."""
        prediction = np.empty((len(y), 2))
        for a, b in GroupKFold(3, shuffle=True, random_state=42).split(x, y, cells):
            assert not set(cells[a]) & set(cells[b])
            prediction[b] = self.predict_priors(
                self.fit_priors(x[a], y[a], cells[a], chem[a], source[a]), x[b]
            )
        return prediction

    def fit_candidate(self, frame: pl.DataFrame, cfg: dict[str, Any] | None) -> dict[str, Any]:
        """Refit a candidate and its preprocessing on public labeled data."""
        x, _ = feature_matrix(frame)
        y = frame["soh"].to_numpy()
        cells, source, chem = groups(frame)
        priors = self.fit_priors(x, y, cells, chem, source)
        if cfg is None:
            return {"priors": priors, "config": None, "composition": self.composition}
        j = 0 if cfg["prior"] == "standard" else 1
        base = self.inner_priors(x, y, cells, chem, source)[:, j]
        a, scaler, pca = prepare_features(x, base, cfg["features"])
        target = y - base if cfg["learning"] == "residual" else y
        model = make_model(cfg["model"], model_params(cfg), self.threads).fit(
            a, target, sample_weight=sample_weights(y, cells, chem, source, cfg)
        )
        distance_scaler = StandardScaler().fit(x)
        nn = NearestNeighbors(n_neighbors=5).fit(distance_scaler.transform(x))
        return dict(
            priors=priors,
            config=cfg,
            composition=self.composition,
            model=model,
            scaler=scaler,
            pca=pca,
            distance_scaler=distance_scaler,
            nn=nn,
        )

    def predict_candidate(self, bundle: dict[str, Any], frame: pl.DataFrame) -> np.ndarray:
        """Predict SOH using a saved candidate and its preprocessing."""
        x, _ = feature_matrix(frame)
        priors = self.predict_priors(bundle["priors"], x)
        cfg = bundle["config"]
        if cfg is None:
            return priors[:, 0]
        base = priors[:, 0 if cfg["prior"] == "standard" else 1]
        a, _, _ = prepare_features(x, base, cfg["features"], bundle["scaler"], bundle["pca"])
        distance = bundle["nn"].kneighbors(bundle["distance_scaler"].transform(x))[0].mean(
            axis=1
        ) / np.sqrt(x.shape[1])
        return correction(bundle["model"], a, base, distance, cfg)


class Research(CandidateTrainer):
    """Manage the prior models, fold caches, and candidate evaluation."""

    def __init__(self, out: Path, threads: int) -> None:
        self.out = out
        self.train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
        self.x, shape = feature_matrix(self.train)
        self.y = self.train["soh"].to_numpy()
        self.cells, self.source, self.chem = groups(self.train)
        self.domains = np.char.add(np.char.add(self.source, "/"), self.chem)
        super().__init__(
            shape,
            threads,
            load_json(TEAM / "selected_model.json"),
            load_json(HERE / "reports/standard/best_params.json"),
            load_json(HERE / "reports/final/best_params.json")["weights"],
        )
        self.folds = list(splits(self.train, grouped=True))
        order = [
            "chem/NCA",
            "chem/NMC",
            "source/sandia",
            "cells/1",
            "cells/2",
            "cells/3",
            "chem/LFP",
        ]
        self.folds.sort(key=lambda f: order.index(f[0]) if f[0] in order else len(order))
        self.reference = load_json(HERE / "reports/standard/baseline_train_folds.json")
        self.prior_metrics = load_json(HERE / "reports/final/metrics.json")["train_folds"]
        self.guard_reference = {
            name: {
                key: (
                    min(value, self.prior_metrics[name][key])
                    if value is not None
                    and self.prior_metrics[name].get(key) is not None
                    and isinstance(value, (int, float))
                    else value
                )
                for key, value in metrics.items()
            }
            for name, metrics in self.reference.items()
        }
        self.cache = {}
        self.prior_predictions = {}
        known = pl.read_parquet(HERE / "reports/final/oof_predictions.parquet")
        original = pl.read_parquet(HERE / "reports/standard/oof_predictions.parquet").filter(
            pl.col("model") == "original"
        )
        for name, tr, te in self.folds:
            assert not set(self.cells[tr]) & set(self.cells[te])
            priors = []
            for source in (known, original):
                part = source.filter(pl.col("fold") == name).sort("row")
                assert np.array_equal(part["row"].to_numpy(), te)
                priors.append(part["prediction"].to_numpy())
            self.prior_predictions[name] = np.column_stack(priors)

    def cache_fold(
        self, name: str, tr: np.ndarray, te: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load or compute the prior predictions and OOD distances for a fold."""
        if name in self.cache:
            return self.cache[name]
        path = self.out / f"cache_{name.replace('/', '_')}.npz"
        if path.exists():
            saved = np.load(path)
            assert np.array_equal(saved["tr"], tr) and np.array_equal(saved["te"], te)
            inner = saved["inner"]
        else:
            inner = self.inner_priors(
                self.x[tr], self.y[tr], self.cells[tr], self.chem[tr], self.source[tr]
            )
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, tr=tr, te=te, inner=inner)
            temp.replace(path)
        scaler = StandardScaler().fit(self.x[tr])
        nn = NearestNeighbors(n_neighbors=5).fit(scaler.transform(self.x[tr]))
        distance = nn.kneighbors(scaler.transform(self.x[te]))[0].mean(axis=1) / np.sqrt(
            self.x.shape[1]
        )
        data = (inner, self.prior_predictions[name], distance)
        self.cache[name] = data
        return data

    def fold_prediction(
        self, name: str, tr: np.ndarray, te: np.ndarray, cfg: dict[str, Any]
    ) -> np.ndarray:
        """Fit one candidate on a training fold and predict held-out cells."""
        inner, outer, distance = self.cache_fold(name, tr, te)
        j = 0 if cfg["prior"] == "standard" else 1
        base_tr, base_te = inner[:, j], outer[:, j]
        a, scaler, pca = prepare_features(self.x[tr], base_tr, cfg["features"])
        b, _, _ = prepare_features(self.x[te], base_te, cfg["features"], scaler, pca)
        target = self.y[tr] - base_tr if cfg["learning"] == "residual" else self.y[tr]
        w = sample_weights(self.y[tr], self.cells[tr], self.chem[tr], self.source[tr], cfg)
        model = make_model(cfg["model"], model_params(cfg), self.threads).fit(
            a, target, sample_weight=w
        )
        return correction(model, b, base_te, distance, cfg)

    def evaluate(
        self, cfg: dict[str, Any], trial: optuna.Trial | None = None, deadline: float | None = None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
        """Evaluate the candidate on ordered train-only validation folds."""
        scores = {}
        predictions = {}
        for i, (name, tr, te) in enumerate(self.folds):
            if deadline is not None and time.monotonic() >= deadline:
                raise optuna.TrialPruned("time budget")
            p = self.fold_prediction(name, tr, te, cfg)
            predictions[name] = p
            scores[name] = extended_metrics(self.y[te], p, self.cells[te])
            if trial is not None:
                trial.report(target_score(scores, self.guard_reference), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return scores, predictions


def seed_trials(study: optuna.Study, standard: dict[str, Any]) -> None:
    """Initialize the search with the previously selected STANDARD configurations."""
    if study.trials:
        return
    for name in ("catboost", "xgboost"):
        p = standard[name]["params"]
        cat = name == "catboost"
        pretrained = dict(
            model=name,
            learning="residual",
            prior="standard",
            features="original67",
            balance=standard[name]["balance"],
            power=standard[name]["power"],
            age=6.0,
            rare=0.5,
            lr=p["learning_rate"],
            iterations=p["iterations" if cat else "n_estimators"],
            depth=p["depth" if cat else "max_depth"],
            reg=p["l2_leaf_reg" if cat else "reg_lambda"],
            alpha=p.get("reg_alpha", 0.01),
            child=p.get("min_child_weight", 5.0),
            subsample=p["subsample"],
            columns=p["rsm" if cat else "colsample_bytree"],
            loss="rmse" if cat else "mae",
            shrink=0.5,
            limit=0.04,
            gate="soft",
        )
        study.enqueue_trial(pretrained)
        study.enqueue_trial(
            dict(pretrained, learning="direct", shrink=0.25, age=10.0, features="pca15")
        )


def main() -> None:
    """Run the resumable chemistry-transfer optimization."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or args.trials <= 0:
        parser.error("positive budget and trials required")
    out = HERE / "reports" / ("full_smoke" if args.smoke else "full_targeted")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + args.seconds
    reserve = min(300, max(30, args.seconds * 0.1))
    search_deadline = deadline - reserve
    status = out / "status.json"
    if status.exists():
        previous = load_json(status)
        previous_pid = previous.get("pid")
        if (
            previous.get("state") in ("preparing", "searching", "finalizing")
            and previous_pid
            and psutil.pid_exists(previous_pid)
        ):
            try:
                if any("full_targeted.py" in arg for arg in psutil.Process(previous_pid).cmdline()):
                    raise SystemExit(f"A FULL process is already running (PID {previous_pid})")
            except psutil.NoSuchProcess:
                pass
    def_status = {
        "pid": os.getpid(),
        "budget_seconds": args.seconds,
        "started_unix": time.time(),
        "state": "preparing",
        "trials_requested": args.trials,
    }
    dump(status, def_status)
    try:
        with threadpool_limits(limits=min(4, args.threads)):
            research = Research(out, min(4, args.threads))
            study = optuna.create_study(
                study_name="FULL_transfer_residual",
                storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
                direction="minimize",
                load_if_exists=True,
                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=12),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=3),
            )
            for trial in study.get_trials(
                deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)
            ):
                study.tell(
                    trial.number,
                    state=optuna.trial.TrialState.FAIL,
                    skip_if_finished=True,
                )
            seed_trials(study, research.standard)
            reference_score = target_score(research.prior_metrics, research.guard_reference)
            dump(
                out / "baseline.json",
                {
                    "standard_score": reference_score,
                    "original_score": target_score(research.reference, research.guard_reference),
                    "standard_folds": research.prior_metrics,
                    "original_folds": research.reference,
                },
            )

            def objective(trial: optuna.Trial) -> float:
                cfg = suggest(trial)
                scores, _ = research.evaluate(cfg, trial, search_deadline)
                trial.set_user_attr("metrics", scores)
                return target_score(scores, research.guard_reference)

            def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
                complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
                best = min(complete, key=lambda t: t.value) if complete else None
                dump(
                    status,
                    {
                        **def_status,
                        "state": "searching",
                        "elapsed_seconds": time.monotonic() - start,
                        "complete": len(complete),
                        "finished": sum(t.state.is_finished() for t in study.trials),
                        "best_score": best.value if best else None,
                        "standard_score": reference_score,
                        "last_trial": trial.number,
                    },
                )
                if best:
                    dump(
                        out / "best_so_far.json",
                        {
                            "trial": best.number,
                            "score": best.value,
                            "params": best.params,
                            "metrics": best.user_attrs["metrics"],
                        },
                    )
                if time.monotonic() >= search_deadline:
                    study.stop()

            remaining = max(0, args.trials - sum(t.state.is_finished() for t in study.trials))
            if remaining and time.monotonic() < search_deadline:
                study.optimize(
                    objective,
                    n_trials=remaining,
                    timeout=max(1, search_deadline - time.monotonic()),
                    n_jobs=1,
                    callbacks=[callback],
                    catch=(
                        ValueError,
                        RuntimeError,
                        ArithmeticError,
                        CatBoostError,
                        XGBoostError,
                    ),
                )
            complete = sorted(
                [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
                key=lambda t: t.value,
            )
            leaderboard = [{"trial": t.number, "score": t.value, **t.params} for t in complete]
            (pl.DataFrame(leaderboard).write_csv(out / "leaderboard.csv") if leaderboard else None)
            cfg = None
            selected_score = reference_score
            selected_metrics = research.prior_metrics
            selected_predictions = {
                n: research.prior_predictions[n][:, 0] for n, _, _ in research.folds
            }
            feasible = [
                t
                for t in complete
                if t.value < reference_score
                and transfer_guard(t.user_attrs["metrics"], research.prior_metrics)
            ]
            if feasible:
                cfg = feasible[0].params
                selected_metrics, selected_predictions = research.evaluate(cfg)
                selected_score = target_score(selected_metrics, research.guard_reference)
                if selected_score >= reference_score or not transfer_guard(
                    selected_metrics, research.prior_metrics
                ):
                    cfg = None
                    selected_score = reference_score
                    selected_metrics = research.prior_metrics
                    selected_predictions = {
                        n: research.prior_predictions[n][:, 0] for n, _, _ in research.folds
                    }
            dump(
                status,
                {
                    **def_status,
                    "state": "finalizing",
                    "elapsed_seconds": time.monotonic() - start,
                    "selected_score": selected_score,
                    "standard_score": reference_score,
                },
            )
            dump(
                out / "best_params.json",
                {
                    "config": cfg,
                    "target_score": selected_score,
                    "standard_target_score": reference_score,
                },
            )
            pl.concat(
                [
                    pl.DataFrame(
                        {
                            "fold": [n] * len(te),
                            "row": te,
                            "cell_id": research.cells[te],
                            "actual": research.y[te],
                            "prediction": selected_predictions[n],
                        }
                    )
                    for n, _, te in research.folds
                ]
            ).write_parquet(out / "oof_predictions.parquet")
            val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
            vc = np.asarray(val["cell_id"].to_list())
            yv = val["soh"].to_numpy()
            assert not set(vc) & set(research.cells)
            test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
            if cfg is None:
                standard_val = pl.read_parquet(
                    HERE / "reports/standard/official_predictions.parquet"
                )
                comp = pl.read_parquet(
                    HERE / "reports/components/component_predictions.parquet"
                ).filter(pl.col("fold") == "official_val")
                pv = np.zeros(len(yv))
                for name, w in research.composition.items():
                    if w <= 1e-9:
                        continue
                    p = (
                        comp.filter(pl.col("model") == name)["prediction"].to_numpy()
                        if name in ("v1", "svr", "gain", "residual", "balanced")
                        else standard_val[name].to_numpy()
                    )
                    pv += w * p
                for name in ("submission.csv", "model.joblib"):
                    shutil.copy2(HERE / "reports/final" / name, out / name)
            else:
                fit = research.fit_candidate(research.train, cfg)
                pv = research.predict_candidate(fit, val)
                final = research.fit_candidate(pl.concat([research.train, val]), cfg)
                prediction = research.predict_candidate(final, test)
                joblib.dump(final, out / "model.joblib", compress=3)
                reloaded = research.predict_candidate(joblib.load(out / "model.joblib"), test)
                if not np.allclose(prediction, reloaded, atol=1e-10, rtol=0):
                    raise ValueError("Reloaded model predictions differ")
                save_submission(
                    pl.DataFrame({"fragment_id": test["fragment_id"], "soh_pred": prediction}),
                    out / "submission.csv",
                )
            valid = validate_submission(
                out / "submission.csv",
                config=load_config(ROOT / "configs/benchmark.yaml"),
            )
            assert valid.ok, valid.errors
            vm = extended_metrics(yv, pv, vc)
            comparison = []
            for fold in selected_metrics:
                for metric in ("cell_mae", "aged_cell_mae", "p95", "window_mae"):
                    old = research.prior_metrics[fold][metric]
                    new = selected_metrics[fold][metric]
                    comparison.append(
                        {
                            "fold": fold,
                            "metric": metric,
                            "standard": old,
                            "full_selected": new,
                            "delta_pp": (
                                new - old if new is not None and old is not None else None
                            ),
                        }
                    )
            pl.DataFrame(comparison).write_csv(out / "transfer_comparison.csv")
            pl.DataFrame(
                {
                    "fragment_id": val["fragment_id"],
                    "cell_id": vc,
                    "actual": yv,
                    "prediction": pv,
                }
            ).write_parquet(out / "official_predictions.parquet")
            dump(
                out / "metrics.json",
                {
                    "selected": "full" if cfg else "standard",
                    "target_score": selected_score,
                    "standard_target_score": reference_score,
                    "train_folds": selected_metrics,
                    "standard_folds": research.prior_metrics,
                    "official_val": vm,
                    "official_val_standard": load_json(HERE / "reports/final/metrics.json")[
                        "official_val"
                    ],
                    "completed_trials": len(complete),
                    "total_finished_trials": sum(t.state.is_finished() for t in study.trials),
                    "submission_rows": valid.n_rows,
                },
            )
            result = {
                **def_status,
                "state": "complete",
                "elapsed_seconds": time.monotonic() - start,
                "selected_score": selected_score,
                "standard_score": reference_score,
                "selected": "full" if cfg else "standard",
                "completed_trials": len(complete),
                "finished": sum(t.state.is_finished() for t in study.trials),
                "submission_rows": valid.n_rows,
            }
            standard_vm = load_json(HERE / "reports/final/metrics.json")["official_val"]
            lines = [
                "# FULL — перенос SOH",
                "",
                (
                    f"Завершено {result['finished']} попыток, из них {len(complete)} "
                    "полностью оценены."
                ),
                (
                    f"Выбран вариант: {result['selected']}. Target score STANDARD "
                    f"{reference_score:.5f}, итог {selected_score:.5f}."
                ),
                "",
                "| Метрика | STANDARD | FULL итог |",
                "|---|---:|---:|",
            ]
            for key in ("window_mae", "p95", "cell_mae", "aged_cell_mae"):
                lines.append(f"| {key} | {standard_vm[key]:.4f} | {vm[key]:.4f} |")
            lines.extend(
                [
                    "",
                    "| Отложенная группа | Метрика | STANDARD | FULL итог |",
                    "|---|---|---:|---:|",
                ]
            )
            for row in comparison:
                if (
                    row["fold"] in ("chem/NCA", "chem/NMC", "source/sandia")
                    and row["metric"] in ("cell_mae", "aged_cell_mae", "p95")
                    and row["standard"] is not None
                ):
                    lines.append(
                        f"| {row['fold']} | {row['metric']} | {row['standard']:.4f} "
                        f"| {row['full_selected']:.4f} |"
                    )
            lines.extend(
                [
                    "",
                    (
                        "Выбор только по train OOF. Официальная validation "
                        "используется для оценки после фиксации конфигурации. "
                        "Сохранены раздельные модели, OOF, метрики, Optuna SQLite и "
                        "проверенный экспериментальный сабмит."
                    ),
                    "",
                    f"Время работы: {result['elapsed_seconds'] / 60:.1f} мин.",
                ]
            )
            (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf8")
            dump(status, result)
            print(result, flush=True)
    except BaseException as exc:
        dump(
            status,
            {
                **def_status,
                "state": "failed",
                "elapsed_seconds": time.monotonic() - start,
                "error": repr(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
