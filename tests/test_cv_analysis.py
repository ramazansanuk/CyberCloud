"""Katman, permütasyon ve hata oranı kontrolleri. Yalnızca yapay kayıt kullanır."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import unittest
from sklearn.dummy import DummyClassifier

from src.cv_analysis import BLOCKS, PAIRS, error_groups, explain_cv, shuffled_queries
from src.features import MODEL_FEATURES


def example():
    i = np.arange(20)
    table = pd.DataFrame(0, index=i, columns=MODEL_FEATURES)
    table["processName"] = "common"
    table["feature_group"] = table["row_id"] = i
    table["cv_fold"] = i % 5
    table["set"] = "train"
    table["sus"] = (i >= 10).astype(int)
    record = {
        "features": MODEL_FEATURES,
        "per_fold": [{"katman": k, "pr_auc": .5} for k in range(5)],
        "fold_diagnostics": [{"katman": k, "val_satir": 4, "threshold": .5,
                              "counts": dict(tn=2, fp=0, fn=2, tp=0)} for k in range(5)],
    }
    return table, record


class AnalysisTests(unittest.TestCase):
    def test_pair_preserves_dependency_and_order(self):
        x = pd.DataFrame({"userId": [0, 1, 1001], "isSystemUser": [1, 1, 0],
                          "eventId": [2, 5, 6]}, index=[10, 2, 9])
        original = x.copy()
        q = shuffled_queries(x, PAIRS["Kullanıcı"], [np.array([2, 0, 1]), np.array([1, 2, 0])])
        self.assertListEqual(q["userId"].tolist(), [1001, 0, 1, 1, 1001, 0])
        self.assertListEqual(q["eventId"].tolist(), [2, 5, 6] * 2)
        np.testing.assert_array_equal(q["userId"] < 1000, q["isSystemUser"])
        pd.testing.assert_frame_equal(x, original)
        self.assertEqual(set(BLOCKS) - set(PAIRS), set(MODEL_FEATURES))

    def test_input_guards_run_before_fit(self):
        for key, value in [("set", "test"), ("row_id", 1), ("feature_group", 1)]:
            table, record = example()
            table.loc[0, key] = value
            with patch.object(DummyClassifier, "fit") as fit:
                with self.assertRaises((ValueError, AssertionError)):
                    explain_cv(table, DummyClassifier(), record)
                fit.assert_not_called()

    def test_validation_labels_do_not_define_pattern_history(self):
        df, rec = example()
        # p için iki farklı etiket yalnız 0. katmanda. q diğer katmanlarda hep normal.
        df.loc[[0, 10], "processName"] = "p"
        df.loc[[1, 2, 15], "processName"] = "q"
        rows, out = explain_cv(df, DummyClassifier(strategy="most_frequent"), rec, repeats=2)
        self.assertEqual(len(rows), len(BLOCKS) * 5)
        self.assertTrue(all(r["drops"] == [0., 0.] for r in rows))
        self.assertEqual(out.loc[0, "train_labels"], 0)
        self.assertEqual(out.loc[15, "train_labels"], 1)
        self.assertEqual(out.loc[5, "train_labels"], 2)
        self.assertEqual(out["fn"].sum(), 10)

    def test_threshold_is_inclusive_and_stale_counts_are_rejected(self):
        df, rec = example()
        with self.assertRaisesRegex(ValueError, "önceki CV"):
            explain_cv(df, DummyClassifier(strategy="prior"), rec, repeats=1)
        for d in rec["fold_diagnostics"]:
            d["counts"] = dict(tn=0, fp=2, fn=0, tp=2)
        _, out = explain_cv(df, DummyClassifier(strategy="prior"), rec, repeats=1)
        self.assertTrue(out["alarm"].all())

    def test_class_denominators_and_empty_class(self):
        frame = pd.DataFrame(dict(group=[0, 0, 0, 1], sus=[0, 0, 1, 1],
                                  fp=[1, 0, 0, 0], fn=[0, 0, 1, 0]))
        result = error_groups(frame, "group")
        self.assertEqual(result.loc[0, "fp_rate"], .5)
        self.assertEqual(result.loc[0, "fn_rate"], 1.)
        self.assertTrue(pd.isna(result.loc[1, "fp_rate"]))
        self.assertEqual(result.loc[1, "fn_rate"], 0.)


if __name__ == "__main__":
    unittest.main()
