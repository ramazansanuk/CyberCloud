"""Ön işleyiciler için testler: nadir eşiği, bilinmeyen değerler, yalnızca eğitimden öğrenme, HGB kategori sınırı.

Çalıştırma (depo kökünden):  python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import (FEATURES, HGB_CATEGORICAL, LINEAR_DROPPED, MIN_FREQUENCY,  # noqa: E402
                          PROCESS_ID_FEATURES, make_hgb_preprocessor, make_linear_preprocessor,
                          make_tree_preprocessor, model_inputs)


def frame(process_names):
    n = len(process_names)
    df = pd.DataFrame({c: np.zeros(n, dtype=int) for c in FEATURES})
    df["processName"] = process_names
    df["processId"] = np.arange(n)
    df["argsNum"] = np.arange(n) % 5
    return df


# Eğitim: "sshd" 30 kez (sık), "nadir" 5 kez (< 20)
TRAIN = frame(["sshd"] * 30 + ["nadir"] * 5)
# Doğrulama: eğitimde hiç görülmemiş "yeni" değeri içerir
VALID = frame(["sshd", "nadir", "yeni"])


class LinearPreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.pre = make_linear_preprocessor().fit(TRAIN)
        self.enc = self.pre.named_transformers_["onehot"]
        self.pn = self.enc.categories_[self.enc.feature_names_in_.tolist().index("processName")]

    def test_learns_only_from_training_data(self):
        self.assertNotIn("yeni", self.pn)

    def test_rare_category_goes_to_infrequent(self):
        idx = self.enc.feature_names_in_.tolist().index("processName")
        self.assertIn("nadir", self.enc.infrequent_categories_[idx])

    def test_unseen_and_rare_share_infrequent_column(self):
        names = list(self.pre.get_feature_names_out())
        Z = self.pre.transform(VALID)
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)  # ColumnTransformer yoğunluğa göre seçer
        col = names.index("processName_infrequent_sklearn")
        self.assertEqual(Z[:, col].tolist(), [0.0, 1.0, 1.0])

    def test_unseen_without_infrequent_column_is_all_zero(self):
        # userId eğitimde tek değerli ve sık (nadir değer yok, "infrequent" sütunu yok):
        # görülmemiş bir userId için userId'nin bütün one-hot sütunları 0 olur.
        valid = VALID.copy()
        valid.loc[2, "userId"] = 1001
        names = list(self.pre.get_feature_names_out())
        self.assertNotIn("userId_infrequent_sklearn", names)
        cols = [i for i, n in enumerate(names) if n.startswith("userId_")]
        Z = self.pre.transform(valid)
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        self.assertTrue(cols)
        self.assertEqual(Z[2, cols].tolist(), [0.0] * len(cols))

    def test_high_cardinality_ids_excluded(self):
        names = list(self.pre.get_feature_names_out())
        for c in LINEAR_DROPPED:
            self.assertFalse(any(n == c or n.startswith(c + "_") for n in names))


class TreePreprocessorTest(unittest.TestCase):
    def test_unknown_maps_to_minus_one_and_rare_grouped(self):
        pre = make_tree_preprocessor().fit(TRAIN)
        codes = pre.transform(VALID)["processName"].tolist()
        self.assertEqual(codes[2], -1)          # görülmemiş
        self.assertNotEqual(codes[0], codes[1])  # sık ve nadir farklı kod
        self.assertEqual(len(pre.transform(TRAIN)["processName"].unique()), 2)  # sshd + 'diğer'

    def test_other_categoricals_pass_through_raw(self):
        # Ağaç ön işleyicisi yalnızca processName'i kodlar; userId gibi sütunlar ham değerle geçer (nadir eşiği yok).
        valid = VALID.copy()
        valid.loc[2, "userId"] = 1001
        pre = make_tree_preprocessor().fit(TRAIN)
        self.assertEqual(pre.transform(valid)["userId"].tolist(), [0, 0, 1001])


class MainModelInputsTest(unittest.TestCase):
    """Ana model girdileriyle (12 sütun) üç ön işleyici de çalışır ve çıktıda süreç numarası yoktur."""

    def test_preprocessors_on_model_inputs(self):
        X_tr, X_va = model_inputs(TRAIN), model_inputs(VALID)
        for make in (make_linear_preprocessor, make_tree_preprocessor, make_hgb_preprocessor):
            with self.subTest(pre=make.__name__):
                pre = make().fit(X_tr)
                Z = pre.transform(X_va)
                names = list(Z.columns) if hasattr(Z, "columns") else list(pre.get_feature_names_out())
                for c in PROCESS_ID_FEATURES:
                    self.assertFalse(any(n == c or n.startswith(c + "_") for n in names))


class HgbPreprocessorTest(unittest.TestCase):
    def test_explicit_categorical_columns_and_unknown_as_missing(self):
        pre = make_hgb_preprocessor().fit(TRAIN)
        Z = pre.transform(VALID)
        self.assertEqual(list(Z.columns[:len(HGB_CATEGORICAL)]), HGB_CATEGORICAL)
        self.assertTrue(np.isnan(Z["processName"].iloc[2]))
        self.assertEqual(pre.named_steps["limit"].n_categories_["processName"], 2)

    def test_category_limit_raises(self):
        many = frame([f"p{i}" for i in range(5) for _ in range(MIN_FREQUENCY)])
        with self.assertRaises(ValueError):
            make_hgb_preprocessor(max_categories=4).fit(many)
        make_hgb_preprocessor(max_categories=5).fit(many)  # sınırda geçer


if __name__ == "__main__":
    unittest.main()
