"""Ramazan'ın modelleri için ortak dönüşüm ve katman içinde karşılıklı bilgi seçimi."""

from numbers import Integral

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin, mutual_info_classif
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted, validate_data

from src.evaluate import RANDOM_STATE
from src.features import (
    BINARY_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES, ONEHOT_FEATURES, make_shared_preprocessor,
)


def source_feature(column):
    """Ortak dönüştürücüden gelen sütunu 12 girdiden biriyle eşleştirir."""
    block, _, name = column.partition("__")
    if block == "kategorik":
        for field in ONEHOT_FEATURES:
            if name.startswith(field + "_"):
                return field
    if block == "ikili" and name in BINARY_FEATURES:
        return name
    if block in NUMERIC_FEATURES and name == block:
        return name
    raise ValueError(f"Ortak dönüşümde tanımsız sütun: {column}")


class MISelector(SelectorMixin, BaseEstimator):
    """MI değerine göre k sütun seçer. Eşit puanda sütun adına göre sıralar."""

    def __init__(self, k, *, n_neighbors=3, random_state=RANDOM_STATE):
        self.k = k
        self.n_neighbors = n_neighbors
        self.random_state = random_state

    def fit(self, X, y):
        if not hasattr(X, "columns") or not X.columns.is_unique:
            raise ValueError("Ortak ön işlemden gelen benzersiz sütun adları gerekli.")
        if (isinstance(self.k, bool) or not isinstance(self.k, Integral)
                or not 1 <= self.k <= X.shape[1]):
            raise ValueError(f"k, 1 ile {X.shape[1]} arasında bir tam sayı olmalı.")
        fields = [source_feature(c) for c in X.columns]
        values, labels = validate_data(self, X, y, dtype=np.float64)
        if not np.array_equal(np.unique(labels), [0, 1]):
            raise ValueError("Eğitim parçası her iki sus sınıfını içermeli.")
        # Sayısal sütunları konumlarına göre belirlemiyoruz. One-hot genişliği katmana bağlı.
        discrete = np.array([field not in NUMERIC_FEATURES for field in fields])
        scores = mutual_info_classif(
            values, labels, discrete_features=discrete, n_neighbors=self.n_neighbors,
            random_state=self.random_state,
        )
        # Komşuluk tahmini, sabit bir sayısal alana eklenen küçük gürültüden etkilenebilir.
        scores[np.ptp(values, axis=0) == 0] = 0.0
        order = np.lexsort((self.feature_names_in_, -scores))
        self.scores_ = scores
        self.discrete_mask_ = discrete
        self.support_ = np.zeros(len(scores), dtype=bool)
        self.support_[order[:self.k]] = True
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "support_")
        return self.support_


def make_ramazan_features(k=None):
    """Her çağrıda yeni, eğitilmemiş adımlar döner. k=None bütün sütunları geçirir."""
    # İki kolda da aynı değerler ve sütun adları. Karışık MI tahmini yoğun matris gerektirir.
    pre = make_shared_preprocessor(dense=True).set_params(kategorik__sparse_output=False)
    pre.set_output(transform="pandas")
    return Pipeline([
        ("on_isleme", pre),
        ("secim", "passthrough" if k is None else MISelector(k)),
    ])


def selection_record(steps):
    """Bir eğitim uyumunun params.feature_selection alanı. Başka katmanda tekrar kullanılmaz."""
    columns = steps.get_feature_names_out().tolist()
    fields = {source_feature(c) for c in columns}
    selector = steps.named_steps["secim"]
    record = {
        "method": "none" if selector == "passthrough" else "mutual_info_classif",
        "selected_columns": columns,
        "represented_features": [f for f in MODEL_FEATURES if f in fields],
    }
    if selector != "passthrough":
        record.update(k=int(selector.k), n_neighbors=selector.n_neighbors,
                      random_state=selector.random_state, tie_break="column_name")
    return record
