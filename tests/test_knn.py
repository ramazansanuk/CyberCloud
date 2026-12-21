"""k-NN sorgu sırası, tekrarlar ve eşit uzaklık kontrolü için yapay örnekler."""

import unittest

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import MODEL_FEATURES
from src.knn import RepeatedQueryKNN, UnderSampledKNN, neighbor_order_check


class KNNTests(unittest.TestCase):
    def test_repeated_queries_match_sklearn_in_original_order(self):
        train = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 1.], [2., 0.], [1., 0.]])
        y = [0, 1, 1, 0, 0, 1]
        query = np.array([[1., 0.], [0., 1.], [1., 0.], [.5, .5], [0., 1.], [.5, .5]])
        for weights in ["uniform", "distance"]:
            for frame in [True, False]:
                with self.subTest(weights=weights, frame=frame):
                    a, b = train, query
                    if frame:
                        a = pd.DataFrame(train, columns=["a", "b"])
                        b = pd.DataFrame(query, columns=a.columns, index=[5, 0, 0, 7, 9, 6])
                    opts = dict(n_neighbors=3, algorithm="kd_tree", metric="euclidean", weights=weights)
                    ref = KNeighborsClassifier(**opts).fit(a, y).predict_proba(b)
                    actual = RepeatedQueryKNN(**opts).fit(a, y).predict_proba(b)
                    np.testing.assert_allclose(actual, ref, atol=1e-12)

    def test_all_training_votes_are_retained(self):
        for k, weights in [(3, "uniform"), (5, "distance")]:
            model = RepeatedQueryKNN(n_neighbors=k, weights=weights, algorithm="kd_tree")
            model.fit(np.array([[0.], [0.], [0.], [2.], [3.]]), [0, 1, 1, 0, 0])
            np.testing.assert_allclose(model.predict_proba(np.zeros((4, 1)))[:, 1], 2 / 3)

    def test_training_only_sampling_is_reproducible(self):
        X = pd.DataFrame({"a": np.arange(12)}, index=np.arange(50, 62))
        y = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0])
        for labels in (y, 1 - y):
            fitted = UnderSampledKNN(n_neighbors=1).fit(X, labels)
            keep = fitted.sample_indices_
            refit = UnderSampledKNN(n_neighbors=1).fit(X.to_numpy(), labels)
            np.testing.assert_array_equal(keep, refit.sample_indices_)
            np.testing.assert_array_equal(np.bincount(labels[keep]), [3, 3])
            self.assertTrue((np.diff(keep) > 0).all())
            self.assertTrue({1, 4, 9}.issubset(keep))
            self.assertEqual(fitted.n_samples_fit_, 6)
            self.assertEqual(fitted.predict_proba(X).shape, (12, 2))

    def test_sampling_rejects_invalid_training_labels(self):
        for y in ([0, 0], [1, 2], [0, 1, 0], [[0], [1]]):
            with self.assertRaises(ValueError):
                UnderSampledKNN().fit(np.zeros((2, 1)), y)

    def test_balanced_fold_preserves_every_training_row(self):
        df, pipe = self.example()
        pipe.set_params(knn=UnderSampledKNN(n_neighbors=1))
        fit = df.cv_fold.ne(3)
        pipe.fit(df.loc[fit, MODEL_FEATURES], df.loc[fit, "sus"])
        np.testing.assert_array_equal(pipe["knn"].sample_indices_, np.arange(fit.sum()))
        self.assertEqual(len(pipe.predict_proba(df.loc[~fit, MODEL_FEATURES])), 4)

    def example(self):
        df = pd.DataFrame(0., index=range(20), columns=MODEL_FEATURES)
        df["set"] = "train"
        df["feature_group"] = df.index
        df["cv_fold"] = df.index % 5
        df["sus"] = (df.index >= 10).astype(int)
        pipe = Pipeline([("hazirlik", FunctionTransformer()),
                         ("knn", RepeatedQueryKNN(n_neighbors=1, algorithm="kd_tree"))])
        return df, pipe

    def test_tied_neighbors_change_votes_when_reversed(self):
        df, pipe = self.example()
        # Tüm uzaklıklar sıfır. İlk eğitim kayıtları normal, son kayıtlar şüpheli.
        rows = neighbor_order_check(df, pipe, np.zeros(20), [0.5] * 5)
        self.assertEqual([r["katman"] for r in rows], list(range(5)))
        self.assertEqual([r["score_changes"] for r in rows], [4] * 5)
        self.assertEqual([r["alarm_changes"] for r in rows], [4] * 5)

    def test_order_check_rejects_holdout(self):
        df, pipe = self.example()
        df.loc[0, "set"] = "test"
        with self.assertRaises(ValueError):
            neighbor_order_check(df, pipe, np.zeros(20), [0.5] * 5)

    def test_order_check_rejects_missing_scores_or_thresholds(self):
        df, pipe = self.example()
        for scores, thresholds in [(np.zeros(19), [0.5] * 5), (np.full(20, np.nan), [0.5] * 5),
                                   (np.zeros(20), [0.5] * 4)]:
            with self.assertRaises(ValueError):
                neighbor_order_check(df, pipe, scores, thresholds)


if __name__ == "__main__":
    unittest.main()
