"""AdaBoost başlangıç ağırlıkları ve eğitim sınırı için yapay örnekler."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.adaboost import BalancedAdaBoostClassifier
from src.model_cv import evaluate_cv


class AdaBoostTests(unittest.TestCase):
    def test_weights_are_recomputed_on_each_fit(self):
        model = BalancedAdaBoostClassifier(random_state=42)
        with patch.object(AdaBoostClassifier, "fit", autospec=True) as fit:
            for y in (np.array([1, 0, 0, 0, 0]), np.array([1, 1, 1, 0, 0, 0])):
                model.fit(np.arange(len(y)).reshape(-1, 1), y)
                weights = fit.call_args.kwargs["sample_weight"]
                for label in (0, 1):
                    np.testing.assert_allclose(weights[y == label].sum(), len(y) / 2)

    def test_matches_explicitly_weighted_sklearn_on_sparse_data(self):
        X = csr_matrix(np.arange(12).reshape(-1, 1))
        y = np.array([0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1])
        opts = dict(estimator=DecisionTreeClassifier(max_depth=2), n_estimators=10,
                    learning_rate=0.5, random_state=42)
        expected = AdaBoostClassifier(**opts).fit(X, y, sample_weight=np.where(y, 2.0, 2 / 3))
        actual = clone(BalancedAdaBoostClassifier(**opts)).fit(X, y)
        np.testing.assert_allclose(actual.predict_proba(X), expected.predict_proba(X))
        np.testing.assert_allclose(actual.estimator_weights_, expected.estimator_weights_)

    def test_clone_preserves_tree_parameters_and_discards_fit(self):
        model = BalancedAdaBoostClassifier(estimator=DecisionTreeClassifier(), random_state=42)
        model.set_params(estimator__max_depth=2, n_estimators=10)
        model.fit([[0], [1], [2], [3]], [0, 0, 0, 1])
        fresh = clone(model)
        self.assertEqual(fresh.estimator.max_depth, 2)
        self.assertEqual(fresh.n_estimators, 10)
        self.assertFalse(hasattr(fresh, "estimators_"))

    def test_cv_rejects_holdout_before_weighting(self):
        rows = pd.DataFrame({"set": ["train"] * 5 + ["test"], "cv_fold": [0, 1, 2, 3, 4, -1]})
        with patch("src.adaboost.compute_sample_weight") as weights:
            with self.assertRaises(ValueError):
                evaluate_cv(rows, Pipeline([("ada", BalancedAdaBoostClassifier())]))
            weights.assert_not_called()


if __name__ == "__main__":
    unittest.main()
