"""Проверка влияния случайности леса и состава ячеек на выбор веса."""

import json

import numpy as np
import polars as pl
from analyze import HERE, get


def bootstrap(df: pl.DataFrame, macro: bool, reps: int = 10000) -> dict[str, list[float]]:
    """Парный бутстрэп по целым ячейкам внутри химий, без переобучения."""
    rng = np.random.default_rng(42)
    weights = np.array([0.0, 0.58, 0.65, 0.75, 0.84, 1.0])
    sums, sizes = [], []
    for group in df.partition_by("chem"):
        _, inv, counts = np.unique(
            group["cell_id"].to_numpy(), return_inverse=True, return_counts=True
        )
        base = group["en17"].to_numpy()[:, None]
        delta = group["en17_delta"].to_numpy()[:, None]
        p = np.clip(base + delta * weights, 0.45, 1.0)
        err = 100 * abs(p - group["soh"].to_numpy()[:, None])
        total = np.stack([np.bincount(inv, weights=col) for col in err.T], axis=1)
        draws = rng.integers(len(counts), size=(reps, len(counts)))
        sums.append(total[draws].sum(axis=1))
        sizes.append(counts[draws].sum(axis=1)[:, None])
    if macro:
        samples = np.mean([x / n for x, n in zip(sums, sizes, strict=True)], axis=0)
    else:
        samples = np.sum(sums, axis=0) / np.sum(sizes, axis=0)
    return {
        str(k): np.percentile(samples[:, h] - samples[:, 1], [2.5, 50, 97.5]).tolist()
        for h, k in enumerate(weights)
        if h != 1
    }


def main() -> None:
    """Сравнить коэффициенты по пяти запускам и повторным выборкам ячеек."""
    raw = pl.read_csv(HERE / "seeds.csv")
    seeds = raw.partition_by("seed", maintain_order=True)
    by_metric = {}
    for key in ["train", "macro", "joint", "val"]:
        means = raw.group_by("k").agg(pl.col(key).mean()).sort("k")
        low = means.filter(pl.col(key) <= means[key].min() + 0.01)
        by_metric[key] = {
            "best_by_seed": {str(s["seed"][0]): s["k"][s[key].arg_min()] for s in seeds},
            "best_k_mean": means["k"][means[key].arg_min()],
            "mean_mae": means[key].min(),
            "range_within_0.01": [low["k"].min(), low["k"].max()],
        }
    data = pl.read_parquet(HERE / "folds_42.parquet")
    output = {
        "seeds": by_metric,
        "bootstrap_mae_k_minus_058_percentiles": {
            "single_macro": bootstrap(get(data, "single"), True),
            "joint_nca_nmc": bootstrap(get(data, "pair", "NCA+NMC"), False),
            "val": bootstrap(get(data, "val"), False),
        },
    }
    text = json.dumps(output, indent=2, allow_nan=False)
    (HERE / "stability.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
