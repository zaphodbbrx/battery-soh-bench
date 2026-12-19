"""Constrained P95 continuation from the saved FULL model and train OOF predictions."""

from __future__ import annotations

import argparse
import os
import shutil
import time
from typing import Any

import psutil
from catboost import CatBoostError
from full_targeted import (
    HERE,
    ROOT,
    Research,
    dump,
    extended_metrics,
    joblib,
    load_config,
    load_json,
    np,
    optuna,
    pl,
    save_submission,
    suggest,
    threadpool_limits,
    validate_submission,
)
from xgboost.core import XGBoostError

PROTECTED = [
    ("chem/NCA", "cell_mae"),
    ("chem/NMC", "cell_mae"),
    ("chem/NCA", "aged_cell_mae"),
    ("source/sandia", "aged_cell_mae"),
    ("chem/NCA", "p95"),
    ("chem/NMC", "p95"),
]


def protection(
    scores: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]]
) -> dict[str, float]:
    """Positive deviations mean a regression from FULL."""
    result = {f"{f}/{m}": scores[f][m] - baseline[f][m] for f, m in PROTECTED}
    result["grouped/aged_cell_mae"] = (
        scores["grouped"]["aged_cell_mae"] - baseline["grouped"]["aged_cell_mae"]
    )
    return result


def feasible(scores: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]]) -> bool:
    """Check all protected metrics against their baseline."""
    return max(protection(scores, baseline).values()) <= 1e-6


def tail_score(scores: dict[str, dict[str, Any]]) -> float:
    """Compute the weighted tail-error criterion."""
    return float(
        0.50 * scores["grouped"]["p95"]
        + 0.18 * scores["chem/NCA"]["p95"]
        + 0.18 * scores["chem/NMC"]["p95"]
        + 0.10 * scores["source/sandia"]["p95"]
        + 0.04 * scores["chem/LFP"]["p95"]
    )


def full_score(research: Research, predictions: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    """Calculate per-fold and pooled group metrics for predictions."""
    scores = {
        name: extended_metrics(research.y[te], predictions[name], research.cells[te])
        for name, _, te in research.folds
    }
    grouped = [(name, te) for name, _, te in research.folds if name.startswith("cells/")]
    all_rows = np.concatenate([te for _, te in grouped])
    all_predictions = np.concatenate([predictions[name] for name, _ in grouped])
    assert len(np.unique(all_rows)) == len(research.y)
    scores["grouped"] = extended_metrics(
        research.y[all_rows], all_predictions, research.cells[all_rows]
    )
    return scores


def blend_values(
    base: np.ndarray, alternative: np.ndarray, weight: float, aged_ratio: float = 1.0
) -> np.ndarray:
    # Age is estimated only from the FULL prediction, available at inference.
    """Blend two forecasts using an age-dependent weight."""
    age = np.clip((0.96 - base) / 0.12, 0.0, 1.0)
    alpha = np.clip(weight * (1.0 + (aged_ratio - 1.0) * age), 0.0, 1.0)
    return base + alpha * (alternative - base)


def blend(
    a: dict[str, np.ndarray], b: dict[str, np.ndarray], weight: float, aged_ratio: float = 1.0
) -> dict[str, np.ndarray]:
    """Apply the forecast blending rule to each validation fold."""
    return {name: blend_values(a[name], b[name], weight, aged_ratio) for name in a}


def bootstrap(y: np.ndarray, cells: np.ndarray, old: np.ndarray, new: np.ndarray) -> pl.DataFrame:
    """Estimate paired metric differences by resampling whole cells."""
    groups = [np.flatnonzero(cells == c) for c in np.unique(cells)]
    rng = np.random.default_rng(42)

    def delta(indices: np.ndarray) -> list[float]:
        rows = np.concatenate([groups[i] for i in indices])
        aged = [groups[i][y[groups[i]] < 0.9] for i in indices]
        aged = [i for i in aged if len(i)]
        ea, eb = abs(old - y) * 100, abs(new - y) * 100
        d = eb - ea
        return [
            float(d[rows].mean()),
            float(np.quantile(eb[rows], 0.95) - np.quantile(ea[rows], 0.95)),
            float(np.mean([d[groups[i]].mean() for i in indices])),
            float(np.mean([d[i].mean() for i in aged])) if aged else np.nan,
        ]

    point = delta(np.arange(len(groups)))
    values = np.array([delta(rng.integers(len(groups), size=len(groups))) for _ in range(2000)])
    low, high = np.nanquantile(values, [0.025, 0.975], axis=0)
    return pl.DataFrame(
        {
            "metric": ["MAE", "P95", "Cell MAE", "Aged Cell MAE"],
            "delta_pp": point,
            "ci_low_pp": low,
            "ci_high_pp": high,
        }
    )


def main() -> None:
    """Run the resumable constrained P95 optimization."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or args.trials <= 0:
        parser.error("positive budget and trials required")
    root = HERE / "reports/full_targeted"
    out = HERE / "reports" / ("full_p95_smoke" if args.smoke else "full_p95")
    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    start = time.monotonic()
    deadline = start + args.seconds
    reserve = min(300, max(30, args.seconds * 0.1))
    search_deadline = deadline - reserve
    if status.exists():
        previous = load_json(status)
        pid = previous.get("pid")
        if (
            pid
            and previous.get("state") in ("preparing", "searching", "finalizing")
            and psutil.pid_exists(pid)
        ):
            try:
                if any("full_p95.py" in a for a in psutil.Process(pid).cmdline()):
                    raise SystemExit(f"Already running: {pid}")
            except psutil.NoSuchProcess:
                pass
    initial = {
        "pid": os.getpid(),
        "state": "preparing",
        "started_unix": time.time(),
        "budget_seconds": args.seconds,
        "trials_requested": args.trials,
    }
    dump(status, initial)
    try:
        with threadpool_limits(limits=min(4, args.threads)):
            for path in root.glob("cache_*.npz"):
                if not (out / path.name).exists():
                    shutil.copy2(path, out / path.name)
            research = Research(out, min(4, args.threads))
            cfg_full = load_json(root / "best_params.json")["config"]
            if cfg_full is None:
                raise ValueError("The preceding FULL result has no residual configuration")
            original = pl.read_parquet(root / "oof_predictions.parquet")
            base = {}
            for name, _, te in research.folds:
                part = original.filter(pl.col("fold") == name).sort("row")
                assert np.array_equal(part["row"].to_numpy(), te)
                base[name] = part["prediction"].to_numpy()
            base_scores = full_score(research, base)
            base_tail = tail_score(base_scores)
            dump(
                out / "baseline.json",
                {
                    "p95_score": base_tail,
                    "metrics": base_scores,
                    "full_config": cfg_full,
                },
            )
            study = optuna.create_study(
                study_name="FULL_p95_constrained",
                storage=f"sqlite:///{(out / 'optuna.db').as_posix()}",
                direction="minimize",
                load_if_exists=True,
                sampler=optuna.samplers.TPESampler(
                    seed=103, n_startup_trials=20, multivariate=False
                ),
            )
            for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
                study.tell(t.number, state=optuna.trial.TrialState.FAIL, skip_if_finished=True)
            if not study.trials:
                previous = optuna.load_study(
                    study_name="FULL_transfer_residual",
                    storage=f"sqlite:///{(root / 'optuna.db').as_posix()}",
                )
                completed = [
                    t for t in previous.trials if t.state == optuna.trial.TrialState.COMPLETE
                ]
                # Reuse diverse leaders by transfer score and NCA/NMC/Sandia tail errors.
                seeds = (
                    sorted(completed, key=lambda t: t.value)[:15]
                    + sorted(
                        completed,
                        key=lambda t: sum(
                            t.user_attrs["metrics"][f]["p95"]
                            for f in (
                                "chem/NCA",
                                "chem/NMC",
                                "source/sandia",
                                "cells/1",
                                "cells/2",
                                "cells/3",
                            )
                        ),
                    )[:20]
                )
                seen = set()
                for t in seeds:
                    if t.number in seen:
                        continue
                    seen.add(t.number)
                    study.enqueue_trial(dict(t.params, mix=0.5, aged_ratio=1.0))

            def objective(trial: optuna.Trial) -> float:
                cfg = suggest(trial)
                mix = trial.suggest_float("mix", 0.05, 1.0)
                aged_ratio = trial.suggest_float("aged_ratio", 0.0, 1.5)
                _, pred = research.evaluate(cfg, None, search_deadline)
                scores = full_score(research, blend(base, pred, mix, aged_ratio))
                tail = tail_score(scores)
                violations = protection(scores, base_scores)
                trial.set_user_attr("metrics", scores)
                trial.set_user_attr("tail_score", tail)
                trial.set_user_attr("feasible", feasible(scores, base_scores))
                trial.set_user_attr("guard_deltas", violations)
                # An explicit penalty guides the search toward physically useful candidates.
                return tail + 8 * sum(max(0, v) for v in violations.values())

            def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
                finished = [t for t in study.trials if t.state.is_finished()]
                complete = [t for t in finished if t.state == optuna.trial.TrialState.COMPLETE]
                safe = [
                    t
                    for t in complete
                    if t.user_attrs.get("feasible") and t.user_attrs["tail_score"] < base_tail
                ]
                best = min(safe, key=lambda t: t.user_attrs["tail_score"]) if safe else None
                dump(
                    status,
                    {
                        **initial,
                        "state": "searching",
                        "elapsed_seconds": time.monotonic() - start,
                        "finished": len(finished),
                        "complete": len(complete),
                        "feasible_improved": len(safe),
                        "baseline_p95_score": base_tail,
                        "best_feasible_p95_score": (
                            best.user_attrs["tail_score"] if best else None
                        ),
                        "last_trial": trial.number,
                    },
                )
                if best:
                    dump(
                        out / "best_so_far.json",
                        {
                            "trial": best.number,
                            "params": best.params,
                            "p95_score": best.user_attrs["tail_score"],
                            "metrics": best.user_attrs["metrics"],
                            "guard_deltas": best.user_attrs["guard_deltas"],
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
            complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            safe = sorted(
                [
                    t
                    for t in complete
                    if t.user_attrs.get("feasible") and t.user_attrs["tail_score"] < base_tail
                ],
                key=lambda t: t.user_attrs["tail_score"],
            )
            if complete:
                pl.DataFrame(
                    [
                        {
                            "trial": t.number,
                            "objective": t.value,
                            "p95_score": t.user_attrs["tail_score"],
                            "feasible": t.user_attrs["feasible"],
                            **t.params,
                        }
                        for t in complete
                    ]
                ).sort("objective").write_csv(out / "leaderboard.csv")
            selected = None
            selected_predictions = base
            selected_metrics = base_scores
            selected_tail = base_tail
            mix = 0.0
            aged_ratio = 1.0
            if safe:
                t = safe[0]
                cfg = {k: v for k, v in t.params.items() if k not in ("mix", "aged_ratio")}
                _, pred = research.evaluate(cfg)
                try_predictions = blend(base, pred, t.params["mix"], t.params["aged_ratio"])
                m = full_score(research, try_predictions)
                if feasible(m, base_scores) and tail_score(m) < base_tail:
                    selected = cfg
                    mix = t.params["mix"]
                    aged_ratio = t.params["aged_ratio"]
                    selected_metrics = m
                    selected_predictions = try_predictions
                    selected_tail = tail_score(m)
            dump(
                status,
                {
                    **initial,
                    "state": "finalizing",
                    "elapsed_seconds": time.monotonic() - start,
                    "finished": len(complete),
                    "selected_p95_score": selected_tail,
                    "baseline_p95_score": base_tail,
                },
            )
            val = pl.read_parquet(ROOT / "data/fragments/val.parquet")
            test = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
            old = pl.read_parquet(root / "official_predictions.parquet")
            vc = np.asarray(val["cell_id"].to_list())
            y = val["soh"].to_numpy()
            assert old["fragment_id"].equals(val["fragment_id"]) and not set(vc) & set(
                research.cells
            )
            old_pred = old["prediction"].to_numpy()
            old_vm = extended_metrics(y, old_pred, vc)
            candidate_vm = old_vm
            candidate_pred = old_pred
            promoted = False
            if selected:
                train_full = research.fit_candidate(research.train, cfg_full)
                train_candidate = research.fit_candidate(research.train, selected)
                candidate_pred = blend_values(
                    research.predict_candidate(train_full, val),
                    research.predict_candidate(train_candidate, val),
                    mix,
                    aged_ratio,
                )
                candidate_vm = extended_metrics(y, candidate_pred, vc)
                # Independent final acceptance check; never fed back into Optuna.
                promoted = bool(
                    candidate_vm["p95"] < old_vm["p95"]
                    and candidate_vm["aged_cell_mae"] <= old_vm["aged_cell_mae"] + 1e-6
                )
                public = pl.concat([research.train, val])
                final_full = joblib.load(root / "model.joblib")
                final_candidate = research.fit_candidate(public, selected)
                bundle = {
                    "full": final_full,
                    "candidate": final_candidate,
                    "mix": mix,
                    "aged_ratio": aged_ratio,
                }
                joblib.dump(bundle, out / "candidate_model.joblib", compress=3)
                pred = blend_values(
                    research.predict_candidate(final_full, test),
                    research.predict_candidate(final_candidate, test),
                    mix,
                    aged_ratio,
                )
                save_submission(
                    pl.DataFrame({"fragment_id": test["fragment_id"], "soh_pred": pred}),
                    out / "candidate_submission.csv",
                )
                assert validate_submission(
                    out / "candidate_submission.csv",
                    config=load_config(ROOT / "configs/benchmark.yaml"),
                ).ok
            for name in ("model.joblib", "submission.csv"):
                src = out / f"candidate_{name}" if promoted else root / name
                shutil.copy2(src, out / name)
            assert validate_submission(
                out / "submission.csv",
                config=load_config(ROOT / "configs/benchmark.yaml"),
            ).ok
            pl.concat(
                [
                    pl.DataFrame(
                        {
                            "fold": [n] * len(te),
                            "row": te,
                            "cell_id": research.cells[te],
                            "actual": research.y[te],
                            "full_prediction": base[n],
                            "candidate_prediction": selected_predictions[n],
                        }
                    )
                    for n, _, te in research.folds
                ]
            ).write_parquet(out / "oof_predictions.parquet")
            pl.DataFrame(
                {
                    "fragment_id": val["fragment_id"],
                    "cell_id": vc,
                    "actual": y,
                    "full_prediction": old_pred,
                    "candidate_prediction": candidate_pred,
                }
            ).write_parquet(out / "official_predictions.parquet")
            bootstrap(y, vc, old_pred, candidate_pred).write_csv(out / "bootstrap.csv")
            report = {
                "promoted": promoted,
                "candidate_found": selected is not None,
                "candidate_p95_score": selected_tail,
                "full_p95_score": base_tail,
                "candidate_metrics": selected_metrics,
                "full_metrics": base_scores,
                "guard_deltas": protection(selected_metrics, base_scores),
                "official_full": old_vm,
                "official_candidate": candidate_vm,
                "official_selected": candidate_vm if promoted else old_vm,
                "candidate_config": selected,
                "mix": mix,
                "aged_ratio": aged_ratio,
                "completed_trials": len(complete),
                "feasible_improved": len(safe),
            }
            dump(out / "metrics.json", report)
            dump(
                out / "best_params.json",
                {
                    "candidate": selected,
                    "mix": mix,
                    "aged_ratio": aged_ratio,
                    "full": cfg_full,
                    "promoted": promoted,
                },
            )
            lines = [
                "# FULL P95 — продолжение",
                "",
                f"Полностью оценены {len(complete)} попыток; допустимых улучшений {len(safe)}.",
                (
                    f"Целевой P95 score FULL {base_tail:.5f}; кандидат "
                    f"{selected_tail:.5f}. Выбран для итогового сабмита: "
                    f"{'кандидат' if promoted else 'предыдущий FULL'}."
                ),
                "",
                "| Официальная метрика | FULL | Кандидат |",
                "|---|---:|---:|",
            ]
            for key in ("window_mae", "p95", "cell_mae", "aged_cell_mae"):
                lines.append(f"| {key} | {old_vm[key]:.4f} | {candidate_vm[key]:.4f} |")
            lines += [
                "",
                "| Защищенная группа/метрика | Разница с FULL (п.п.) |",
                "|---|---:|",
            ]
            lines += [f"| {key} | {val:.5f} |" for key, val in report["guard_deltas"].items()]
            lines += [
                "",
                (
                    "Официальный val оценивался один раз после выбора по train OOF. "
                    "Кандидат допускается к итоговому сабмиту только при снижении "
                    "официальной P95 и сохранении Aged Cell MAE. Если условие не "
                    "выполняется, итоговый CSV копируется из предыдущего FULL."
                ),
            ]
            (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf8")
            dump(
                status,
                {
                    **initial,
                    "state": "complete",
                    "elapsed_seconds": time.monotonic() - start,
                    "finished": sum(t.state.is_finished() for t in study.trials),
                    "complete": len(complete),
                    "promoted": promoted,
                    "baseline_p95_score": base_tail,
                    "candidate_p95_score": selected_tail,
                    "official_p95": report["official_selected"]["p95"],
                },
            )
            print(report["promoted"], old_vm, candidate_vm, flush=True)
    except BaseException as exc:
        dump(
            status,
            {
                **initial,
                "state": "failed",
                "elapsed_seconds": time.monotonic() - start,
                "error": repr(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
