"""Регрессионные проверки QT20 без промежуточных файлов старых экспериментов."""

import json
import unittest

import numpy as np
import polars as pl
from evaluate_qt20 import partitions
from fit_folds import chemistry, m


class TestQT20(unittest.TestCase):
    """Проверить разбиения, регрессии, смешивание и воспроизводимость файлов."""

    @classmethod
    def setUpClass(cls) -> None:
        """Обучить модель для проверки val, не включая в обучение ячейки из val."""
        cls.pool, cls.n, cls.y, cls.cells = m.labeled()
        cls.f = m.features(cls.pool)
        cls.model = m.QT20.train(cls.f[: cls.n], cls.y[: cls.n], cls.cells[: cls.n])

    def test_splits(self) -> None:
        """Убедиться, что ни одна проверочная ячейка не участвует в обучении."""
        groups = np.array(list(map(chemistry, self.cells)))
        for name, (i, j) in partitions(self.cells, self.n).items():
            self.assertFalse(set(self.cells[i]) & set(self.cells[j]))
            if name != "val":
                self.assertFalse(set(groups[i]) & set(groups[j]))
            if name.startswith("no_") or name == "pair":
                self.assertEqual(len(j), 172)
                self.assertEqual(set(groups[j]), {"NCA", "NMC"})
                self.assertEqual(int((self.y[j] < 0.90).sum()), 8)

    def test_design(self) -> None:
        """Проверить число признаков и сглаживание тока выше обучающего максимума."""
        self.assertEqual(self.model.responsive.linear.n_features_in_, 17)
        self.assertEqual(self.model.extended.linear.n_features_in_, 20)
        cap = self.model.extended.current_limit
        self.assertEqual(cap, self.f[: self.n]["current"].max())
        sample = self.f[:3].with_columns(
            pl.Series("current", [cap / 2, cap, cap * 2]), pl.lit(35.0).alias("temperature")
        )
        x = m.design(sample, "qt20", cap)
        np.testing.assert_allclose(x[:, 3], cap * np.array([0.5, 1.0, 1.0 + np.log(2.0)]))
        np.testing.assert_allclose(x[:, 3], x[:, -1])

    def test_independent_inputs(self) -> None:
        """Перестановка, идентификаторы и другие строки не влияют на прогноз."""
        sample = self.pool[self.n :: 251]
        expected = self.model.predict(sample)
        clean = sample.select(m.INPUTS)
        np.testing.assert_allclose(
            self.model.predict(clean.reverse())[::-1], expected, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(self.model.predict(clean[:1]), expected[:1], atol=1e-10, rtol=0)
        with self.assertRaises(ValueError):
            self.model.predict(clean.with_columns(pl.col("v_end") + 0.1))

    def test_protection(self) -> None:
        """Проверить переход к Responsive и формулу смешивания."""
        w = self.model.calibration.blend_weight(np.array([0, 0.25, 0.5, 1]))
        np.testing.assert_allclose(w, [1, 0.5, 0, 0])
        z = self.model.components(self.f[self.n :])
        np.testing.assert_allclose(
            z["soh_pred"], (1 - z["weight"]) * z["responsive"] + z["weight"] * z["extended"]
        )

    def test_validation(self) -> None:
        """Воспроизвести значения на val и опубликованную локальную метрику."""
        saved = pl.read_csv(m.HERE / "results" / "val_predictions.csv")
        self.assertTrue(saved["fragment_id"].equals(self.pool["fragment_id"][self.n :]))
        values = self.model.predict(self.pool[self.n :])
        np.testing.assert_allclose(values, saved["soh_pred"].to_numpy(), atol=1e-10, rtol=0)
        meta = json.loads((m.HERE / "results" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "qt20")
        self.assertAlmostEqual(meta["val_mae_pp"], 100 * abs(values - self.y[self.n :]).mean())

    def test_submission(self) -> None:
        """Повторно обучить QT20 на открытых метках и сверить каждую строку CSV."""
        final = m.QT20.train(self.f, self.y, self.cells)
        test = pl.read_parquet(
            m.DATA / "test_unlabeled.parquet", columns=["fragment_id", *m.INPUTS]
        )
        csv = pl.read_csv(m.HERE / "submission.csv")
        self.assertTrue(test["fragment_id"].equals(csv["fragment_id"]))
        self.assertEqual(len(csv), csv["fragment_id"].n_unique())
        self.assertTrue(csv["soh_pred"].is_between(*m.BOUNDS).all())
        np.testing.assert_array_equal(csv["soh_pred"].to_numpy(), final.predict(test).round(5))


if __name__ == "__main__":
    unittest.main(verbosity=2)
