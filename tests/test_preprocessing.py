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
                          BINARY_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, ONEHOT_FEATURES,
                          PROCESS_ID_FEATURES, make_shared_preprocessor, make_hgb_preprocessor, make_linear_preprocessor,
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


class SharedPreprocessorTest(unittest.TestCase):
    def test_schema_matches_team_order_and_drops_extras(self):
        self.assertEqual(ONEHOT_FEATURES, ["userId", "mountNamespace", "processName", "eventId", "returnSign"])
        self.assertCountEqual(ONEHOT_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES, MODEL_FEATURES)
        X = TRAIN.assign(sus=1, evil=1, hostName="test", n_events=100)
        pre = make_shared_preprocessor().fit(X)
        names = list(pre.get_feature_names_out())
        self.assertEqual(names[-7:], ["returnValue__returnValue", "stackDepth__stackDepth", "argsNum__argsNum"]
                         + ["ikili__" + c for c in BINARY_FEATURES])
        self.assertTrue(all(n.startswith("kategorik__") for n in names[:-7]))
        np.testing.assert_allclose(pre.transform(X), pre.transform(X.assign(sus=0, evil=0, processId=999)))

    def test_threshold_is_per_column_and_fit_ignores_validation(self):
        train = model_inputs(frame(["rare"] * 19 + ["common"] * 20))
        valid = model_inputs(frame(["rare", "common", "new"]))
        valid.loc[2, "userId"] = 1234
        pre = make_shared_preprocessor(dense=True).fit(train)
        enc = pre.named_transformers_["kategorik"]
        idx = ONEHOT_FEATURES.index("processName")
        self.assertEqual(enc.infrequent_categories_[idx].tolist(), ["rare"])
        names = list(pre.get_feature_names_out())
        z = pre.transform(valid)
        self.assertNotIn("new", enc.categories_[idx])
        self.assertEqual(z[:, names.index("kategorik__processName_common")].tolist(), [0, 1, 0])
        self.assertEqual(z[:, names.index("kategorik__processName_infrequent_sklearn")].tolist(), [1, 0, 1])
        # userId için eğitimde nadir kategori yok. Yeni bir değer bu bloğu sıfırlar.
        self.assertEqual(z[:, names.index("kategorik__userId_0")].tolist(), [1, 1, 0])

    def test_log_scaling_uses_training_statistics_and_preserves_indicators(self):
        tr = model_inputs(frame(["A"] * 3))
        va = model_inputs(frame(["B"] * 2))
        tr["returnValue"], va["returnValue"] = [-4, 0, 9], [-20, 100]
        tr["stackDepth"], va["stackDepth"] = [0, 3, 9], [1, 15]
        va["isSystemUser"] = [1, 0]
        pre = make_shared_preprocessor(dense=True).fit(tr)
        z = pre.transform(va)
        columns = list(pre.get_feature_names_out())
        for name, func in (("returnValue", lambda v: np.sign(v) * np.log1p(abs(v))),
                           ("stackDepth", np.log1p), ("argsNum", np.asarray)):
            source = func(tr[name].to_numpy())
            expected = (func(va[name].to_numpy()) - source.mean()) / source.std()
            np.testing.assert_allclose(z[:, columns.index(name + "__" + name)], expected)
        np.testing.assert_array_equal(z[:, -4:], va[BINARY_FEATURES].to_numpy())

    def test_sparse_and_dense_outputs_agree(self):
        X = model_inputs(frame([f"p{i}" for i in range(50) for _ in range(20)]))
        normal, dense = make_shared_preprocessor(), make_shared_preprocessor(dense=True)
        a, b = normal.fit_transform(X), dense.fit_transform(X)
        self.assertTrue(hasattr(a, "toarray"))
        self.assertIsInstance(b, np.ndarray)
        np.testing.assert_array_equal(normal.get_feature_names_out(), dense.get_feature_names_out())
        np.testing.assert_allclose(a.toarray(), b)

    def test_missing_required_input_fails(self):
        with self.assertRaises(ValueError):
            make_shared_preprocessor().fit(model_inputs(TRAIN).drop(columns="eventId"))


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
