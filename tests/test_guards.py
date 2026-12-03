"""Sızıntı korumaları için regresyon testleri.

Çalıştırma (depo kökünden):  python -m unittest discover tests -v
Son test, kaydedilmiş katman dosyası ve işlenmiş veri varsa onları da denetler; yoksa atlanır.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import SPLITS_PATH, attach_splits, check_no_group_leakage, cv_folds  # noqa: E402
from src.features import FEATURES, ablation_inputs, model_inputs  # noqa: E402


def toy_frame(n=20):
    df = pd.DataFrame({c: np.arange(n) for c in FEATURES})
    for c in ["hostName", "timestamp", "eventName", "args", "threadId", "source_row", "evil", "sus",
              "feature_group", "n_events"]:
        df[c] = 0
    return df


class ModelInputsTest(unittest.TestCase):
    def test_default_returns_exactly_features(self):
        self.assertEqual(list(model_inputs(toy_frame()).columns), FEATURES)

    def test_subset_allowed(self):
        self.assertEqual(list(model_inputs(toy_frame(), ["argsNum", "eventId"]).columns), ["argsNum", "eventId"])

    def test_rejects_everything_outside_features(self):
        for col in ["hostName", "timestamp", "eventName", "args", "threadId", "source_row", "evil", "sus",
                    "feature_group", "n_events", "tanimsiz_sutun"]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                model_inputs(toy_frame(), FEATURES + [col])

    def test_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            model_inputs(toy_frame(), ["argsNum", "argsNum"])


class AblationInputsTest(unittest.TestCase):
    def test_drop_and_add(self):
        cols = list(ablation_inputs(toy_frame(), drop=["processName"], add=["hostName"]).columns)
        self.assertNotIn("processName", cols)
        self.assertEqual(cols[-1], "hostName")

    def test_rejects_meta_and_unknown(self):
        for kwargs in [{"add": ["evil"]}, {"add": ["eventName"]}, {"add": ["feature_group"]},
                       {"drop": ["hostName"]}, {"drop": ["yok"]}]:
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                ablation_inputs(toy_frame(), **kwargs)

    def test_missing_column_in_data(self):
        with self.assertRaises(ValueError):
            ablation_inputs(toy_frame().drop(columns="hostName"), add=["hostName"])


class CvFoldsTest(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"set": ["train"] * 10, "cv_fold": np.repeat(np.arange(5), 2)})

    def test_valid_train_frame(self):
        pairs = list(cv_folds(self.frame()))
        self.assertEqual(len(pairs), 5)
        for tr, va in pairs:
            self.assertEqual(len(va), 2)
            self.assertFalse(set(tr) & set(va))

    def test_rejects_test_rows(self):
        df = pd.concat([self.frame(), pd.DataFrame({"set": ["test"] * 3, "cv_fold": [-1] * 3})])
        with self.assertRaises(ValueError):
            list(cv_folds(df))

    def test_rejects_out_of_range_fold(self):
        df = self.frame()
        df.loc[0, "cv_fold"] = -1
        with self.assertRaises(ValueError):
            list(cv_folds(df))
        df.loc[0, "cv_fold"] = 5
        with self.assertRaises(ValueError):
            list(cv_folds(df))

    def test_rejects_empty_fold(self):
        df = self.frame()
        df.loc[df.cv_fold == 4, "cv_fold"] = 3
        with self.assertRaises(ValueError):
            list(cv_folds(df))

    def test_requires_split_columns(self):
        with self.assertRaises(ValueError):
            list(cv_folds(pd.DataFrame({"cv_fold": [0, 1, 2, 3, 4]})))


@unittest.skipUnless(SPLITS_PATH.exists() and (ROOT / "data/processed/main.parquet").exists(),
                     "katman dosyası ya da işlenmiş veri yok")
class SavedSplitsTest(unittest.TestCase):
    def test_no_group_leakage_and_fold_shape(self):
        from src.data import load_main
        m = attach_splits(load_main())
        check_no_group_leakage(m)
        self.assertAlmostEqual((m.set == "test").mean(), 0.20, places=2)
        self.assertEqual(sorted(m.loc[m.set == "train", "cv_fold"].unique()), [0, 1, 2, 3, 4])
        self.assertTrue((m.loc[m.set == "test", "cv_fold"] == -1).all())
        self.assertEqual(len(list(cv_folds(m[m.set == "train"]))), 5)


if __name__ == "__main__":
    unittest.main()
