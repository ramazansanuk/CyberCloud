"""Karar ağacı ve diğer modeller için ortak CV kontrolleri. Gerçek test verisi gerekmez."""

import json
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import select_threshold
from src.features import MODEL_FEATURES, model_inputs
from src.model_cv import evaluate_cv, grid_search, inner_folds, prefer_selected
from src.selection import make_ramazan_features


def example():
    i = np.arange(150)
    df = pd.DataFrame(0, index=i, columns=MODEL_FEATURES)
    df["processName"] = np.where(i % 3 == 0, "a", "b")
    df["argsNum"] = i % 4
    df["returnValue"] = i % 7 - 2
    df["sus"] = ((i % 3 == 0) | (i % 7 == 1)).astype(int)
    df["set"] = "train"
    df["feature_group"] = i
    df["cv_fold"] = i % 5
    return df


def tree():
    return Pipeline([("hazirlik", make_ramazan_features()),
                     ("agac", DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=42))])


class ModelCVTests(unittest.TestCase):
    def test_rejects_test_and_split_groups_before_training(self):
        for column, value in [("set", "test"), ("feature_group", 1)]:
            data = example()
            data.loc[0, column] = value
            with self.assertRaises((AssertionError, ValueError)):
                evaluate_cv(data, tree())
            with self.assertRaises((AssertionError, ValueError)):
                grid_search(data, tree(), {"agac__max_depth": [2]})

    def test_inner_indices_cover_only_outer_training_once(self):
        fold = example().cv_fold.to_numpy()
        for k in range(5):
            outer_train = np.where(fold != k)[0]
            inner = list(inner_folds(outer_train, fold))
            self.assertEqual(len(inner), 4)
            self.assertCountEqual(np.concatenate([b for _, b in inner]), outer_train)
            for a, b in inner:
                self.assertCountEqual(np.r_[a, b], outer_train)
                self.assertFalse(set(fold[a]) & set(fold[b]))

    def test_external_labels_do_not_change_own_threshold_or_score_with_fixed_params(self):
        data = example()
        val = data.cv_fold.eq(0)
        a, scores, _, _ = evaluate_cv(data, tree())
        data.loc[val, "sus"] = 1 - data.loc[val, "sus"]
        b, changed, _, _ = evaluate_cv(data, tree())
        self.assertEqual(a["fold_diagnostics"][0]["threshold"], b["fold_diagnostics"][0]["threshold"])
        np.testing.assert_array_equal(scores[val], changed[val])

    def test_scores_aggregation_and_thresholds(self):
        data = example()
        model = tree()
        best, rows = grid_search(data, model, {"agac__max_depth": [1, 3]})
        chosen = max(rows, key=lambda row: row["cv_ap"])
        self.assertEqual(best, chosen["params"])
        model.set_params(**best)
        result, scores, predicted, seen = evaluate_cv(data, model)
        self.assertFalse(hasattr(model[-1], "tree_"))
        X, y = model_inputs(data), data.sus.to_numpy()
        self.assertEqual(result["threshold"], select_threshold(y, scores)[0])
        self.assertAlmostEqual(result["std"]["pr_auc"], np.std(chosen["fold_ap"], ddof=1))
        for k, info in enumerate(result["fold_diagnostics"]):
            val = data.cv_fold.to_numpy() == k
            fitted = clone(model).fit(X.loc[~val], y[~val])
            np.testing.assert_allclose(scores[val], fitted.predict_proba(X.loc[val])[:, 1])
            np.testing.assert_array_equal(predicted[val], scores[val] >= info["threshold"])
            self.assertAlmostEqual(average_precision_score(y[val], scores[val]), chosen["fold_ap"][k])
        self.assertEqual(result["counts_selected"]["fp"], int((predicted & (y == 0)).sum()))
        self.assertEqual(result["subgroups"]["gorulmus"]["rows"], int(seen.sum()))
        for key in ("tn", "fp", "fn", "tp"):
            self.assertEqual(sum(g["counts"][key] for g in result["subgroups"].values()),
                             result["counts_selected"][key])
        json.dumps(result, allow_nan=False)

    def test_selection_rule_includes_boundary(self):
        full = {"mean": {"pr_auc": 0.875}, "std": {"pr_auc": 0.125}}
        self.assertTrue(prefer_selected(full, {"mean": {"pr_auc": 0.75}}))
        self.assertFalse(prefer_selected(full, {"mean": {"pr_auc": 0.7499}}))


if __name__ == "__main__":
    unittest.main()
