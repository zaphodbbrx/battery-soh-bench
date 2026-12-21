"""Проверка расчётов, независимости прогноза и изоляции химий."""

import json
import unittest

import numpy as np
import polars as pl
from analyze import HERE, WEIGHTS, get
from fit_folds import chemistry, fold_jobs, m
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet


class Tests(unittest.TestCase):
    """Интеграционные проверки после воспроизведения экспериментов."""

    @classmethod
    def setUpClass(cls) -> None:
        """Загрузить данные, промежуточные прогнозы и модели для быстрых проверок."""
        cls.df, cls.n, cls.y, cls.cells = m.labeled()
        cls.chem = np.array([chemistry(c) for c in cls.cells])
        cls.features = m.features(cls.df)
        cls.models = [
            m.fit(cls.features[: cls.n], cls.y[: cls.n], cls.cells[: cls.n], name, trees=24)
            for name in ("en8", "en17")
        ]
        cls.parts = pl.read_parquet(HERE / "folds_42.parquet")
        cls.table = pl.read_csv(HERE / "weights.csv")

    def test_isolated_folds(self) -> None:
        """Сверить состав групп и покрытие строк."""
        for split, name, i, j in fold_jobs(self.chem, self.cells, self.n):
            self.assertFalse(set(self.cells[i]) & set(self.cells[j]))
            if split not in ("val", "cv"):
                self.assertFalse(set(self.chem[i]) & set(self.chem[j]))
                self.assertEqual(set(name.split("+")), set(self.chem[j]))
            held = get(self.parts, split, name)
            self.assertEqual(set(held["fragment_id"]), set(self.df[j]["fragment_id"]))
        self.assertEqual(len(get(self.parts, "single")), len(self.df))
        self.assertEqual(len(get(self.parts, "train")), self.n)

    def test_formula_and_clipping_order(self) -> None:
        """Ограничение применяется после сложения."""
        b = np.array([1.08, 0.83, 0.8])
        d = np.array([-0.10, 0.02, -0.5])
        np.testing.assert_allclose(m.combine(b, d, 0), [1, 0.83, 0.8])
        np.testing.assert_allclose(m.combine(b, d, 1), [0.98, 0.85, 0.45])
        np.testing.assert_allclose(m.combine(b, d, 1.5), [0.93, 0.86, 0.45])
        for bad in [-0.1, 1.51, np.nan]:
            with self.assertRaises(ValueError):
                m.combine(b, d, bad)

    def test_hybrid_residual(self) -> None:
        """Проверить фактическую цель леса на двух вариантах регрессии."""
        for model in self.models:
            self.assertIs(type(model.linear), ElasticNet)
            self.assertIs(type(model.forest), ExtraTreesRegressor)
            a = self.features[: self.n]
            x = m.design(a, model.kind)
            if model.scaler:
                np.testing.assert_allclose(model.scaler.mean_, x.mean(0))
                x = model.scaler.transform(x)
            residual = self.y[: self.n] - m.CEILING * expit(model.linear.predict(x))
            refit = m.make_forest(trees=24).fit(
                a.select(m.FOREST).to_numpy(),
                residual,
                sample_weight=m.cell_weights(self.cells[: self.n]),
            )
            actual = model.parts(self.features[self.n :])[1]
            np.testing.assert_allclose(
                actual,
                refit.predict(self.features[self.n :].select(m.FOREST).to_numpy()),
                atol=1e-10,
                rtol=0,
            )

    def test_batch_and_identifiers(self) -> None:
        """Убедиться, что соседи и идентификаторы не влияют на прогноз."""
        sample = self.df[::347]
        for model in self.models:
            pred = model.predict(sample, 0.58)
            frame = sample.select(m.INPUTS)
            solo = [model.predict(frame.slice(i, 1), 0.58)[0] for i in range(len(frame))]
            extra = pl.concat([frame.reverse(), self.df.head(30).select(m.INPUTS)])
            np.testing.assert_allclose(pred, solo, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                pred, model.predict(extra, 0.58)[: len(frame)][::-1], atol=1e-10, rtol=0
            )

    def test_invalid_input(self) -> None:
        """Отклонить окна с нулевым зарядом и неполным рядом тока."""
        with self.assertRaises(ValueError):
            m.features(self.df.head(1).with_columns(q_norm=pl.lit([0.0] * 128)))
        with self.assertRaises(ValueError):
            m.features(self.df.head(1).with_columns(current=pl.lit([1.0] * 127)))

    def test_weight_selection(self) -> None:
        """Проверить вес по умолчанию и изоляцию внешних химий при подборе."""
        seeds = pl.read_csv(HERE / "seeds.csv")
        scores = seeds.group_by("k").agg(pl.col("train").mean()).sort("train")
        self.assertEqual(scores["k"][0], m.DEFAULT_WEIGHT)
        for group in self.table.partition_by("model"):
            np.testing.assert_allclose(group["k"].to_numpy(), WEIGHTS)
        result = json.loads((HERE / "summary.json").read_text())
        for version in result.values():
            for name, info in version["nested"]["by_chemistry"].items():
                self.assertNotIn(name, info["inner"])
            self.assertEqual(version["nested"]["joint"]["inner"], ["LCO", "LFP"])

    def test_old_checkpoints_and_new_table(self) -> None:
        """Воспроизвести контрольные ошибки из прогнозов по фрагментам."""
        for model, w, expected in [
            ("ridge", 0.75, 2.85592729),
            ("en17", 0.0, 2.33349026),
            ("en17", m.DEFAULT_WEIGHT, 2.2342),
        ]:
            held = get(self.parts, "single")
            p = m.combine(held[model].to_numpy(), held[model + "_delta"].to_numpy(), w)
            e = abs(p - held["soh"].to_numpy()) * 100
            mae = np.mean(
                [e[held["chem"].to_numpy() == group].mean() for group in np.unique(self.chem)]
            )
            row = self.table.filter((pl.col("model") == model) & (pl.col("k") == w))
            self.assertAlmostEqual(mae, row["single_macro"][0], places=9)
            self.assertAlmostEqual(mae, expected, places=4)

    def test_csv_and_val(self) -> None:
        """Сверить валидацию и формат готовых прогнозов."""
        state = json.loads((m.HERE / "results/metrics.json").read_text())
        held = get(self.parts, "val")
        name, k = state["version"], state["correction_weight"]
        vals = m.combine(held[name].to_numpy(), held[name + "_delta"].to_numpy(), k)
        data = pl.read_csv(m.HERE / "results/val_predictions.csv")
        self.assertTrue(data["fragment_id"].equals(held["fragment_id"]))
        np.testing.assert_allclose(vals, data["soh_pred"].to_numpy(), rtol=0, atol=1e-10)
        result = pl.read_csv(m.HERE / "submission.csv")
        ids = pl.read_parquet(m.DATA / "test_unlabeled.parquet", columns=["fragment_id"])
        self.assertTrue(result["fragment_id"].equals(ids["fragment_id"]))
        self.assertEqual(result["fragment_id"].n_unique(), len(result))
        self.assertTrue(result["soh_pred"].is_between(*m.BOUNDS).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
