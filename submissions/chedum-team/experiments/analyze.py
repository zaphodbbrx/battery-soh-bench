"""Перебор коэффициента по сохранённым прогнозам. Файл скрытого теста не нужен."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WEIGHTS = np.arange(151) / 100
KINDS = ["ridge", "en8", "en17"]
CHEMS = ["LCO", "LFP", "NCA", "NMC"]


def get(frame: pl.DataFrame, split: str, label: str | None = None) -> pl.DataFrame:
    """Извлечь проверочные строки и проверить покрытие разбиения."""
    tab = frame.filter(pl.col("split") == split)
    if label is not None:
        tab = tab.filter(pl.col("held") == label)
    if not len(tab):
        raise ValueError(f"Нет разбиения {split} {label}")
    if split not in ("pair", "triple") and tab["fragment_id"].n_unique() != len(tab):
        raise ValueError("Повторная строка")
    return tab


def predictions(
    df: pl.DataFrame, kind: str, weights: np.ndarray = WEIGHTS
) -> tuple[np.ndarray, np.ndarray]:
    """Вычислить сетку прогнозов до и после ограничения SOH."""
    raw = df[kind].to_numpy()[:, None] + df[kind + "_delta"].to_numpy()[:, None] * weights
    return raw, np.clip(raw, 0.45, 1.0)


def scores(df: pl.DataFrame, kind: str) -> dict[str, np.ndarray]:
    """Вернуть метрики для каждого веса на одном наборе проверочных строк."""
    raw, p = predictions(df, kind)
    y = df["soh"].to_numpy()[:, None]
    chem = df["chem"].to_numpy()
    error = (p - y) * 100
    ae = abs(error)
    raw_ae = abs(raw - y) * 100
    masks = {c: chem == c for c in np.unique(chem)}
    metrics = {c: ae[m].mean(axis=0) for c, m in masks.items()}
    offsets = {c: error[m].mean(axis=0) for c, m in masks.items()}
    metrics["macro"] = np.mean(list(metrics.values()), axis=0)
    metrics["raw_macro"] = np.mean([raw_ae[m].mean(axis=0) for m in masks.values()], axis=0)
    metrics["mae"] = ae.mean(axis=0)
    metrics["raw"] = raw_ae.mean(axis=0)
    metrics["p95"] = np.percentile(ae, 95, axis=0)
    metrics["bias"] = error.mean(axis=0)
    metrics["at_one"] = (p == 1).sum(axis=0)
    if (y < 0.9).any():
        metrics["under90"] = ae[y[:, 0] < 0.9].mean(axis=0)
    below = (y[:, 0] < 0.9) & (chem == "NCA")
    if below.any():
        metrics["NCA_under90"] = ae[below].mean(axis=0)
    metrics.update({c + "_bias": v for c, v in offsets.items()})
    return metrics


def position(loss: np.ndarray) -> dict[str, float]:
    """Найти вес с минимальной ошибкой, при равенстве выбрать меньший."""
    best = int(np.argmin(loss))
    return {"k": float(WEIGHTS[best]), "mae": float(loss[best])}


def evaluate_grid(data: pl.DataFrame, kind: str) -> pl.DataFrame:
    """Сравнить коэффициенты по химиям, ячейкам и исходному val."""
    out = {"model": [kind] * len(WEIGHTS), "k": WEIGHTS}
    for split in ["single", "train", "val", "cv"]:
        result = scores(get(data, split), kind)
        out.update({split + "_" + name: x for name, x in result.items()})
    pair_scores = []
    for pair in itertools.combinations(CHEMS, 2):
        label = "+".join(pair)
        both = get(data, "pair", label)
        _raw, p = predictions(both, kind)
        y = both["soh"].to_numpy()[:, None]
        err = abs(p - y) * 100
        out[label] = np.mean([err[both["chem"].to_numpy() == c].mean(0) for c in pair], 0)
        pair_scores.append(out[label])
        if label == "NCA+NMC":
            out.update({"joint_" + key: x for key, x in scores(both, kind).items()})
    out["pairs"] = np.mean(pair_scores, axis=0)
    return pl.DataFrame(out)


def nested(
    data: pl.DataFrame, kind: str, outer: list[str], choose_model: bool = False
) -> dict[str, object]:
    """Исключить внешнюю химию и из подбора. Обучение выполнено в fit_folds.py."""
    assert len(outer) in (1, 2)
    inner = sorted(set(CHEMS) - set(outer))
    pool = {}
    for version in ["en8", "en17"] if choose_model else [kind]:
        loss = []
        for c in inner:
            label = "+".join(sorted([*outer, c]))
            split = "pair" if len(outer) == 1 else "triple"
            tab = get(data, split, label).filter(pl.col("chem") == c)
            assert not set(tab["chem"]) & set(outer)
            _, p = predictions(tab, version)
            loss.append(abs(tab["soh"].to_numpy()[:, None] - p).mean(axis=0) * 100)
        pool[version] = np.mean(loss, axis=0)
    selected = min(pool, key=lambda x: min(pool[x]))
    best = int(np.argmin(pool[selected]))
    outer_tab = get(data, "single" if len(outer) == 1 else "pair", "+".join(outer))
    row = scores(outer_tab, selected)
    return {
        "model": selected,
        "k": float(WEIGHTS[best]),
        "inner": inner,
        "inner_macro": float(pool[selected][best]),
        "mae": float(row["mae"][best]),
        "under90": float(row["under90"][best]) if (outer_tab["soh"] < 0.9).any() else None,
        "without_trees": float(row["mae"][0]),
        "old_k": float(row["mae"][75]),
    }


def stability() -> None:
    """Подготовить значения ошибок для сравнения запусков леса."""
    rows = []
    for seed in [42, 17, 89, 173, 314]:
        path = HERE / f"folds_{seed}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Нет {path.name}. Сначала запустите fit_folds.py.")
        data = pl.read_parquet(path)
        fields = {
            "train": scores(get(data, "train"), "en17")["macro"],
            "macro": scores(get(data, "single"), "en17")["macro"],
            "joint": scores(get(data, "pair", "NCA+NMC"), "en17")["mae"],
            "val": scores(get(data, "val"), "en17")["mae"],
        }
        for k, w in enumerate(WEIGHTS):
            rows.append({"seed": seed, "k": w, **{c: v[k] for c, v in fields.items()}})
    pl.DataFrame(rows).write_csv(HERE / "seeds.csv")


def main() -> None:
    """Сохранить сводную таблицу и результаты вложенной проверки."""
    data = pl.read_parquet(HERE / "folds_42.parquet")
    output, summary = [], {}
    for kind in KINDS:
        table = evaluate_grid(data, kind)
        output.append(table)
        keys = [
            "train_macro",
            "single_macro",
            "single_mae",
            "single_raw_macro",
            "single_under90",
            "val_mae",
            "cv_mae",
            "pairs",
            "joint_mae",
            "joint_under90",
        ]
        best = {key: position(table[key].to_numpy()) for key in keys}
        summary[kind] = {"best": best}
        print(kind, {k: (v["k"], round(v["mae"], 4)) for k, v in best.items()})
        print("k, train macro, macro, val, cv, pairs, joint, joint <90, all <90")
        for r in table.filter((pl.col("k") * 100).round(0).cast(pl.Int32) % 25 == 0).iter_rows(
            named=True
        ):
            print(
                *(
                    round(r[key], 4)
                    for key in [
                        "k",
                        "train_macro",
                        "single_macro",
                        "val_mae",
                        "cv_mae",
                        "pairs",
                        "joint_mae",
                        "joint_under90",
                        "single_under90",
                    ]
                )
            )
    for label in [*KINDS, "joint_model_search"]:
        trials = {g: nested(data, label, [g], label == "joint_model_search") for g in CHEMS}
        result = {
            "by_chemistry": trials,
            "macro": float(np.mean([r["mae"] for r in trials.values()])),
            "joint": nested(data, label, ["NCA", "NMC"], label == "joint_model_search"),
        }
        summary.setdefault(label, {})["nested"] = result
        print(
            label,
            "nested",
            round(result["macro"], 4),
            "joint",
            result["joint"]["k"],
            round(result["joint"]["mae"], 4),
            "weights",
            [trials[c]["k"] for c in CHEMS],
        )
    all_weights = pl.concat(output)
    all_weights.write_csv(HERE / "weights.csv")
    # Компактная таблица для просмотра в PR. Полная сохраняется локально.
    all_weights.select(
        "model",
        "k",
        "train_macro",
        "single_macro",
        "single_raw_macro",
        "single_LCO",
        "single_LFP",
        "single_NCA",
        "single_NMC",
        "pairs",
        "joint_mae",
        "joint_under90",
        "val_mae",
        "cv_mae",
    ).write_csv(HERE / "comparison.csv", float_precision=6)
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    stability()


if __name__ == "__main__":
    main()
