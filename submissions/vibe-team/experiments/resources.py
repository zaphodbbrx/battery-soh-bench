"""One reproducible fit/predict timing and serialized size for each candidate."""

from __future__ import annotations

import io
from threading import Event, Thread

import psutil
from run import (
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
    threadpool_limits,
    time,
    weights,
)


def main() -> None:
    """Measure model fitting, prediction time, memory, and size."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="quick")
    args = parser.parse_args()
    out = HERE / "reports" / args.mode
    params = json.loads((out / "best_params.json").read_text())
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    v = pl.read_parquet(ROOT / "data/fragments/val.parquet")
    x, shape = feature_matrix(frame)
    xv, _ = feature_matrix(v)
    y = frame["soh"].to_numpy()
    cells, source, chem = groups(frame)
    domains = np.char.add(np.char.add(source, "/"), chem)
    selection = json.loads((TEAM / "selected_model.json").read_text(encoding="utf8"))
    records = []
    for name in [
        "original",
        "elastic",
        "catboost",
        "xgboost",
        "extra",
        "forest",
        "hist",
    ]:
        stop = Event()
        RSS = []
        proc = psutil.Process()

        def measure(stop: Event, RSS: list[float], proc: psutil.Process) -> None:
            while not stop.wait(0.05):
                RSS.append(proc.memory_info().rss / 2**20)

        worker = Thread(target=measure, args=(stop, RSS, proc))
        worker.start()
        start = time.perf_counter()
        with threadpool_limits(limits=2):
            if name == "original":
                model = fit_original(x, y, cells, domains, shape, selection)
            else:
                p = params[name]
                w = weights(y, cells, chem, source, p["balance"], p["power"])
                model = make_model(name, p["params"], 2)
                if name == "elastic":
                    model.fit(
                        x,
                        y,
                        standardscaler__sample_weight=w,
                        elasticnet__sample_weight=w,
                    )
                else:
                    model.fit(x, y, sample_weight=w)
        train_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = predict_original(model, xv) if name == "original" else model.predict(xv)
        predict_seconds = time.perf_counter() - start
        stop.set()
        worker.join()
        b = io.BytesIO()
        joblib.dump(model, b, compress=3)
        records.append(
            dict(
                model=name,
                threads=2,
                train_seconds=train_seconds,
                predict_seconds=predict_seconds,
                serialized_bytes=b.tell(),
                peak_process_rss_mb=max(RSS, default=proc.memory_info().rss / 2**20),
                finite=bool(np.isfinite(pred).all()),
            )
        )
        print(records[-1], flush=True)
    dump(out / "resources.json", records)


if __name__ == "__main__":
    main()
