import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import polars as pl
from run import (
    make_model,
    extended_metrics,
    HERE,
    ROOT,
    weights,
    feature_matrix,
    groups,
    splits,
)


def test_weights():
    y = np.array([0.7, 0.8, 0.9, 1.0])
    cells = np.array(["a", "a", "a", "b"])
    for method in ["none", "cell", "chemistry", "source", "soh", "density", "combined"]:
        w = weights(y, cells, cells, cells, method, 1)
        assert np.all(w > 0) and np.isclose(w.mean(), 1)
    w = weights(y, cells, cells, cells, "cell", 1)
    assert np.isclose(w[:3].sum(), w[3])


def test_real_data_and_folds():
    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, shape = feature_matrix(frame)
    assert x.shape == (frame.height, 67) and shape == 52 and np.isfinite(x).all()
    cells, _, _ = groups(frame)
    for _, tr, te in splits(frame, grouped=True):
        assert not set(cells[tr]) & set(cells[te])


def test_metric():
    result = extended_metrics(
        np.array([0.8, 0.9]), np.array([0.9, 0.9]), np.array(["a", "b"])
    )
    assert np.isclose(result["window_mae"], 5) and np.isclose(
        result["aged_cell_mae"], 10
    )


def test_fit_save_load(tmp_path):
    import joblib

    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 4))
    y = 0.9 + 0.01 * x[:, 0]
    for name, p in [
        ("catboost", {"iterations": 5, "depth": 3}),
        ("xgboost", {"n_estimators": 5, "max_depth": 3}),
    ]:
        model = make_model(name, p, 2).fit(x, y)
        path = tmp_path / f"{name}.joblib"
        joblib.dump(model, path)
        assert np.allclose(model.predict(x), joblib.load(path).predict(x))


def test_augmentation_provenance():
    from augmentation.curves import augment

    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    cells, _, _ = groups(frame)
    _, tr, te = next(splits(frame, grouped=True))
    a = augment(frame[tr], 100, 42)
    b = augment(frame[tr], 100, 42)
    q = np.array(a.frame["q_norm"].to_list())
    assert np.all(np.diff(q, axis=1) >= -1e-12)
    assert a.frame.equals(b.frame)
    assert not set(a.parents) & set(cells[te])
    lookup = dict(zip(frame["fragment_id"], frame["soh"]))
    assert all(
        lookup[parent] == target
        for parent, target in zip(a.frame["parent_fragment_id"], a.frame["soh"])
    )
    x, _ = feature_matrix(a.frame)
    assert np.isfinite(x).all()


def test_physical_curve():
    from augmentation.physical import physical

    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    b = physical(frame, 30, 42)
    q = np.array(b.frame["q_norm"].to_list())
    assert np.all(q >= 0) and np.all(np.diff(q, axis=1) >= 0)
    assert np.all(q[:, -1] <= b.frame["soh"].to_numpy() + 1e-10)
    assert np.isfinite(feature_matrix(b.frame)[0]).all()


def test_resampling_and_interpolation():
    from augmentation.curves import interpolate
    from augmentation.resampling import resample

    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet")
    x, _ = feature_matrix(frame)
    cells, source, chem = groups(frame)
    y = frame["soh"].to_numpy()
    _, tr, te = next(splits(frame, grouped=True))
    domain = np.char.add(np.char.add(source[tr], "/"), chem[tr])
    for method in ("oversample", "undersample", "smoter", "smogn"):
        a, b, i, j = resample(x[tr], y[tr], cells[tr], domain, method, 42, count=40)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert not (set(cells[tr[i]]) | set(cells[tr[j]])) & set(cells[te])
    synthetic = interpolate(frame[tr], 50, 42)
    assert not set(synthetic.parents) & set(cells[te])
    assert np.isfinite(feature_matrix(synthetic.frame)[0]).all()


def test_submission(tmp_path):
    from predict import save_submission
    from bsb.validate_submission import validate_submission

    frame = pl.read_parquet(ROOT / "data/fragments/test_unlabeled.parquet")
    path = tmp_path / "submission.csv"
    save_submission(
        pl.DataFrame(
            {
                "fragment_id": frame["fragment_id"],
                "soh_pred": np.full(frame.height, 0.9),
            }
        ),
        path,
    )
    report = validate_submission(path, expected_ids=frame["fragment_id"].to_list())
    assert report.ok and report.n_rows == 2015


def test_optuna_resume(tmp_path):
    import optuna

    storage = f'sqlite:///{(tmp_path/"resume.db").as_posix()}'
    s = optuna.create_study(study_name="resume", storage=storage)
    s.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)
    t = optuna.create_study(study_name="resume", storage=storage, load_if_exists=True)
    assert len(t.trials) == 2 and t.best_value == s.best_value


def test_early_stop():
    from run import early_stop_fit

    rng = np.random.default_rng(42)
    x = rng.normal(size=(80, 4))
    y = 0.9 + 0.01 * x[:, 0]
    cells = np.repeat(np.arange(20), 4)
    for name, p in [
        ("catboost", {"iterations": 10, "depth": 3}),
        ("xgboost", {"n_estimators": 10, "max_depth": 3}),
    ]:
        model = early_stop_fit(name, p, 2, x, y, cells, np.ones(80))
        assert np.isfinite(model.predict(x)).all()


def test_extra_curve_features():
    from experiments.features.curve_features import extra_features, extra_features_v2

    frame = pl.read_parquet(ROOT / "data/fragments/train.parquet").head(40)
    a = extra_features(frame)
    b = extra_features_v2(frame)
    assert a.shape[0] == b.shape[0] == 40 and b.shape[1] > a.shape[1]
    assert np.isfinite(a).all() and np.isfinite(b).all()


def test_full_transfer_guard_and_objective():
    from copy import deepcopy
    from full_targeted import target_score, transfer_guard

    data = {
        fold: {"cell_mae": 2.0, "aged_cell_mae": 3.0, "p95": 6.0}
        for fold in (
            "chem/NCA",
            "chem/NMC",
            "chem/LFP",
            "source/sandia",
            "cells/1",
            "cells/2",
            "cells/3",
        )
    }
    assert transfer_guard(data, data)
    changed = deepcopy(data)
    changed["chem/NCA"]["aged_cell_mae"] += 0.2
    assert not transfer_guard(changed, data)
    assert target_score(changed, data) > target_score(data, data)


def test_p95_blend_preserves_age_and_guard():
    from copy import deepcopy
    from full_p95 import blend_values, feasible, tail_score

    base = np.array([0.78, 0.99])
    alternative = np.array([0.88, 0.89])
    mixed = blend_values(base, alternative, 0.5, 0.0)
    assert np.isclose(mixed[0], base[0]) and np.isclose(mixed[1], 0.94)
    scores = {
        f: {"cell_mae": 2.0, "aged_cell_mae": 3.0, "p95": 6.0}
        for f in ("chem/NCA", "chem/NMC", "chem/LFP", "source/sandia", "grouped")
    }
    assert feasible(scores, scores)
    new = deepcopy(scores)
    new["grouped"]["p95"] = 5.0
    assert tail_score(new) < tail_score(scores)
    new["chem/NCA"]["aged_cell_mae"] += 0.01
    assert not feasible(new, scores)
