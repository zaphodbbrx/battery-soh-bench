"""CPU/GPU fit benchmark on training data only."""

from __future__ import annotations

import psutil
from run import (
    HERE,
    ROOT,
    dump,
    feature_matrix,
    make_model,
    np,
    pl,
    time,
)


def main() -> None:
    """Benchmark CPU and GPU training on the public data."""
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    results = []
    for name, p in [
        ("catboost", dict(iterations=100, depth=5)),
        ("xgboost", dict(n_estimators=100, max_depth=5)),
    ]:
        for device in ("cpu", "gpu"):
            start = time.perf_counter()
            try:
                model = make_model(name, p, 4, device)
                model.fit(x, y)
                pred = model.predict(x[:100])
                result = dict(
                    model=name,
                    device=device,
                    seconds=time.perf_counter() - start,
                    finite=bool(np.isfinite(pred).all()),
                    rss_mb=psutil.Process().memory_info().rss / 2**20,
                )
            except Exception as exc:
                result = dict(model=name, device=device, error=str(exc)[:1000])
            results.append(result)
            print(result, flush=True)
    dump(HERE / "reports/benchmark.json", results)


if __name__ == "__main__":
    main()
