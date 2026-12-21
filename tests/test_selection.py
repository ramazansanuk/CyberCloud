"""MI seçimi için küçük, yapay eğitim ve doğrulama örnekleri."""

import json
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.features import MODEL_FEATURES, make_shared_preprocessor
from src.selection import MISelector, make_ramazan_features, selection_record, source_feature


def example():
    i = np.arange(100)
    X = pd.DataFrame(0, index=i, columns=MODEL_FEATURES)
    X["processName"] = np.where(i % 2 == 1, "program_a", "program_b")
    X["isSystemUser"] = i % 2
    X["returnValue"] = i % 7 - 3
    # Aynı sayıyı bir normal, bir şüpheli örneğe ver.
    X["argsNum"] = (i // 2) % 4
    return X, i % 2


class SelectionTests(unittest.TestCase):
    def test_all_columns_equal_common_transformation(self):
        X, y = example()
        pipeline = make_ramazan_features()
        all_values = pipeline.fit_transform(X, y)
        common = make_shared_preprocessor(dense=True).fit(X)
        np.testing.assert_allclose(all_values, common.transform(X))
        record = selection_record(pipeline)
        self.assertEqual(record["method"], "none")
        self.assertEqual(record["selected_columns"], common.get_feature_names_out().tolist())
        self.assertEqual(record["represented_features"], MODEL_FEATURES)

    def test_ranking_and_named_outputs_match(self):
        X, y = example()
        pipeline = make_ramazan_features(k=3).fit(X, y)
        record = json.loads(json.dumps(selection_record(pipeline)))
        self.assertEqual(record["k"], 3)
        self.assertEqual(set(record["represented_features"]), {"processName", "isSystemUser"})
        self.assertEqual(len(record["selected_columns"]), 3)
        z = pipeline.named_steps["on_isleme"].transform(X)
        np.testing.assert_array_equal(pipeline.transform(X), z[record["selected_columns"]])

    def test_mask_uses_names_and_constant_gets_zero(self):
        X, y = example()
        z = make_ramazan_features().fit_transform(X, y)
        z = z[z.columns[::-1]]
        selector = MISelector(3).fit(z, y)
        continuous = z.columns[~selector.discrete_mask_].tolist()
        self.assertCountEqual(continuous, ["argsNum__argsNum", "stackDepth__stackDepth",
                                           "returnValue__returnValue"])
        self.assertEqual(selector.scores_[z.columns.get_loc("stackDepth__stackDepth")], 0.0)
        self.assertAlmostEqual(selector.scores_[z.columns.get_loc("ikili__isSystemUser")], np.log(2))

    def test_validation_changes_neither_categories_nor_scores(self):
        X, y = example()
        pipeline = make_ramazan_features(k=4).fit(X, y)
        before = selection_record(pipeline)
        scores = pipeline.named_steps["secim"].scores_.copy()
        valid = X.iloc[:25].copy()
        valid["processName"] = "never_seen_in_training"
        valid["argsNum"] = 999
        self.assertEqual(pipeline.transform(valid).shape, (25, 4))
        self.assertEqual(before, selection_record(pipeline))
        np.testing.assert_array_equal(pipeline.named_steps["secim"].scores_, scores)
        self.assertFalse(any("never_seen" in name for name in pipeline[0].get_feature_names_out()))

    def test_clone_fits_independently_and_reproduces_scores(self):
        X, y = example()
        first = make_ramazan_features(k=5).fit(X, y)
        second = clone(first)
        self.assertFalse(hasattr(second.named_steps["secim"], "scores_"))
        second.fit(X, y)
        self.assertEqual(selection_record(first), selection_record(second))
        np.testing.assert_array_equal(first[1].scores_, second[1].scores_)
        second.fit(X.assign(processName="different"), y)
        self.assertNotEqual(first[0].get_feature_names_out().tolist(), second[0].get_feature_names_out().tolist())

    def test_same_score_uses_column_name(self):
        _, y = example()
        z = pd.DataFrame({"ikili__isSystemUser": y, "ikili__isDefaultMount": y})
        for frame in (z, z[z.columns[::-1]]):
            sel = MISelector(k=1).fit(frame, y)
            self.assertEqual(sel.get_feature_names_out().tolist(), ["ikili__isDefaultMount"])

    def test_invalid_configuration_and_input(self):
        X, y = example()
        z = make_ramazan_features().fit_transform(X, y)
        for k in (0, -1, 1.5, True, z.shape[1] + 1):
            with self.subTest(k=k), self.assertRaises(ValueError):
                MISelector(k).fit(z, y)
        with self.assertRaises(ValueError):
            MISelector(1).fit(z.assign(evil=y), y)
        with self.assertRaises(ValueError):
            MISelector(1).fit(z, np.zeros_like(y))
        with self.assertRaises(ValueError):
            MISelector(1).fit(z.to_numpy(), y)
        with self.assertRaises(ValueError):
            source_feature("kategorik__processId_25")


if __name__ == "__main__":
    unittest.main()
