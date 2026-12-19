"""Warm CPU/GPU comparison with sampled global device memory usage."""

from __future__ import annotations

import subprocess
from threading import Event, Thread

import psutil
from run import (
    HERE,
    ROOT,
    dump,
    feature_matrix,
    make_model,
    np,
    pl,
    threadpool_limits,
    time,
)


def gpu_memory() -> float | None:
    """Read the global GPU memory use reported by nvidia-smi."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return float(raw.splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main() -> None:
    """Measure warmed-up fit, prediction, system memory, and GPU memory."""
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    y = frame["soh"].to_numpy()
    results = []
    for name, p in [
        ("catboost", dict(iterations=100, depth=5)),
        ("xgboost", dict(n_estimators=100, max_depth=5)),
    ]:
        for device in ("cpu", "gpu"):
            record = {"model": name, "device": device, "threads": 2}
            initial = gpu_memory()
            samples = []
            rss = []
            stop = Event()
            proc = psutil.Process()

            def monitor(
                stop: Event, samples: list[float], rss: list[float], proc: psutil.Process
            ) -> None:
                while not stop.wait(0.15):
                    value = gpu_memory()
                    if value is not None:
                        samples.append(value)
                    rss.append(proc.memory_info().rss / 2**20)

            worker = Thread(target=monitor, args=(stop, samples, rss, proc))
            worker.start()
            try:
                with threadpool_limits(limits=2):
                    warm = make_model(name, p, 2, device)
                    warm.fit(x, y)
                    del warm
                    model = make_model(name, p, 2, device)
                    start = time.perf_counter()
                    model.fit(x, y)
                    fit = time.perf_counter() - start
                    start = time.perf_counter()
                    pred = model.predict(x[:100])
                    record.update(
                        train_seconds=fit,
                        predict_seconds=time.perf_counter() - start,
                        finite=bool(np.isfinite(pred).all()),
                    )
            except Exception as exc:
                record["error"] = str(exc)[:500]
            finally:
                stop.set()
                worker.join()
            record.update(
                global_vram_initial_mb=initial,
                global_vram_peak_mb=max(
                    [v for v in [initial, *samples] if v is not None], default=None
                ),
                process_rss_peak_mb=max(rss, default=proc.memory_info().rss / 2**20),
            )
            results.append(record)
            print(record, flush=True)
    dump(HERE / "reports/benchmark_warm_capped.json", results)


if __name__ == "__main__":
    main()
