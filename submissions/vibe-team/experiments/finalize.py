"""Consolidate measured runs and refit the train-OOF-selected candidate."""

from __future__ import annotations

import shutil
import subprocess

from run import (
    HERE,
    ROOT,
    dump,
    groups,
    json,
    np,
    pl,
    splits,
    sys,
)


def main() -> None:
    """Select and export the final candidate using training OOF scores."""
    report = HERE / "reports"
    out = report / "final"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    candidates = []
    for mode in ("quick", "quick_random", "standard", "full"):
        root = report / mode
        if not (root / "leaderboard.csv").exists():
            continue
        rank = pl.read_csv(root / "leaderboard.csv").to_dicts()
        for r in rank:
            rows.append(
                {
                    "mode": mode,
                    "candidate": "screen",
                    "model": r["model"],
                    "screen_score": r["screen_score"],
                    "mae": r["window_mae"],
                    "p95": r["p95"],
                    "cell_mae": r["cell_mae"],
                    "aged_cell_mae": r["aged_cell_mae"],
                }
            )
        top = rank[0]
        candidates.append(
            dict(
                mode=mode,
                candidate="screen",
                score=top["screen_score"],
                model=top["model"],
                source=root,
            )
        )
        for folder, candidate in [
            ("component_blend", "component"),
            ("component_blend_strict", "component_strict"),
        ]:
            path = root / folder / "metrics.json"
            if not path.exists():
                continue
            v = json.loads(path.read_text())
            m = v["official_val"]
            rows.append(
                dict(
                    mode=mode,
                    candidate=candidate,
                    model="reweighted original blocks + trees",
                    screen_score=v["score"],
                    mae=m["window_mae"],
                    p95=m["p95"],
                    cell_mae=m["cell_mae"],
                    aged_cell_mae=m["aged_cell_mae"],
                )
            )
            candidates.append(
                dict(
                    mode=mode,
                    candidate=candidate,
                    score=v["score"],
                    model="reweighted original blocks + trees",
                    source=root,
                )
            )
    ranking = pl.DataFrame(rows).sort("screen_score")
    ranking.write_csv(out / "leaderboard.csv")
    winner = min(candidates, key=lambda p: p["score"])
    strict = min(
        [p for p in candidates if p["candidate"] == "component_strict"],
        key=lambda p: p["score"],
    )
    standard = next(p for p in candidates if p["mode"] == "standard" and p["candidate"] == "screen")
    for selection in (winner, strict, standard):
        root = selection["source"]
        candidate = selection["candidate"]
        subprocess.run(
            [
                sys.executable,
                str(HERE / "final_fit.py"),
                "--mode",
                selection["mode"],
                "--candidate",
                candidate,
            ],
            check=True,
        )
    root = winner["source"]
    candidate = winner["candidate"]
    final = root / f"final_{candidate}"
    for filename in ("submission.csv", "model.joblib", "metadata.json"):
        shutil.copy2(final / filename, out / filename)
    shutil.copy2(root / "optuna.db", out / "optuna.db")
    if candidate.startswith("component"):
        folder = "component_blend_strict" if candidate == "component_strict" else "component_blend"
        m = json.loads((root / folder / "metrics.json").read_text())
        dump(out / "metrics.json", m)
        cfg = json.loads((root / "best_params.json").read_text())
        dump(
            out / "best_params.json",
            {
                "weights": m["weights"],
                "tree_configurations": {n: cfg[n] for n in m["weights"] if n in cfg},
            },
        )
        component = pl.read_parquet(report / "components/component_predictions.parquet")
        trees = pl.read_parquet(root / "oof_predictions.parquet")
        train = pl.read_parquet(ROOT / "data/fragments/train.parquet")
        cells, _, _ = groups(train)
        y = train["soh"].to_numpy()
        records = []
        for fold, _, te in splits(train, grouped=True):
            pred = np.zeros(len(te))
            for name, w in m["weights"].items():
                if w < 1e-10:
                    continue
                if name in m["original_weights"] and name in (
                    "v1",
                    "svr",
                    "gain",
                    "residual",
                    "balanced",
                ):
                    p = component.filter((pl.col("fold") == fold) & (pl.col("model") == name))
                    assert np.allclose(p["actual"].to_numpy(), y[te])
                    v = p["prediction"].to_numpy()
                else:
                    p = trees.filter((pl.col("fold") == fold) & (pl.col("model") == name)).sort(
                        "row"
                    )
                    assert np.array_equal(p["row"].to_numpy(), te)
                    v = p["prediction"].to_numpy()
                pred += w * v
            records.append(
                pl.DataFrame(
                    {
                        "fold": [fold] * len(te),
                        "row": te,
                        "cell_id": cells[te],
                        "actual": y[te],
                        "prediction": pred,
                    }
                )
            )
        pl.concat(records).write_parquet(out / "oof_predictions.parquet")
    else:
        m = json.loads((root / "metrics.json").read_text())[winner["model"]]
        dump(out / "metrics.json", m)
        dump(
            out / "best_params.json",
            json.loads((root / "best_params.json").read_text()).get(winner["model"], {}),
        )
        pl.read_parquet(root / "oof_predictions.parquet").filter(
            pl.col("model") == winner["model"]
        ).write_parquet(out / "oof_predictions.parquet")
    selections = {
        label: {k: v for k, v in pick.items() if k != "source"}
        for label, pick in [
            ("selected_by_train_oof", winner),
            ("strict_domain_constraints", strict),
            ("standard_screen", standard),
        ]
    }
    dump(out / "selection.json", selections)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "predict_final.py"),
            "--model",
            str(out / "model.joblib"),
            "--output",
            str(out / "reloaded.csv"),
        ],
        check=True,
    )
    assert (out / "submission.csv").read_bytes() == (out / "reloaded.csv").read_bytes()
    print(selections, flush=True)


if __name__ == "__main__":
    main()
