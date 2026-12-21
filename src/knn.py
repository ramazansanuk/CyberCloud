"""k-NN için yinelenen sorguları hızlandırma ve eşit uzaklık kontrolü."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.neighbors import KNeighborsClassifier

from src.model_cv import _training_data


class RepeatedQueryKNN(KNeighborsClassifier):
    """Aynı sorguyu bir kez puanlar. Eğitim örnekleri ve oy sayıları korunur."""

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            values = X.to_numpy()
        elif isinstance(X, np.ndarray) and X.ndim == 2:
            values = X
        else:
            return super().predict_proba(X)
        # Sadece sorgular için ilk konumu ve orijinal sırayı geri veren indeksleri al.
        _, first, inverse = np.unique(values, axis=0, return_index=True, return_inverse=True)
        queries = X.iloc[first] if isinstance(X, pd.DataFrame) else X[first]
        return super().predict_proba(queries)[inverse.reshape(-1)]


class UnderSampledKNN(RepeatedQueryKNN):
    """Ek deneyde yalnızca fit'e gelen çoğunluk sınıfını yerine koymadan azaltır."""

    def fit(self, X, y):
        from src.evaluate import RANDOM_STATE

        labels = np.asarray(y)
        if labels.ndim != 1 or len(labels) != X.shape[0] or set(labels) != {0, 1}:
            raise ValueError("Her eğitim satırı için bir etiket ve iki sınıf gerekli.")
        groups = [np.flatnonzero(labels == c) for c in (0, 1)]
        size = min(map(len, groups))
        rng = np.random.default_rng(RANDOM_STATE)
        # Eşit uzaklıkta komşu seçimini ayrıca etkilememek için satır sırasını koru.
        keep = np.sort(np.concatenate([
            g if len(g) == size else rng.choice(g, size=size, replace=False)
            for g in groups
        ]))
        sample = X.iloc[keep] if isinstance(X, pd.DataFrame) else X[keep]
        super().fit(sample, labels[keep])
        self.sample_indices_ = keep
        return self


def neighbor_order_check(train, pipeline, scores, fold_thresholds):
    """Aynı eğitim kayıtlarını tersten vererek eşit uzaklıkların etkisini ölçer.

    Doğrulama sırası ve eşikler sabittir. Bu kontrol ayar seçiminde kullanılmaz.
    """
    X, y, folds = _training_data(train)
    scores = np.asarray(scores)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError("Her eğitim satırı için bir doğrulama skoru gerekli.")
    rows = []
    for k, ((fit, val), threshold) in enumerate(zip(folds, fold_thresholds, strict=True)):
        # Dönüşüm ve seçim aynı sırada öğrenilir. Yalnızca komşu aramasındaki sıra değişir.
        prep = clone(pipeline.named_steps["hazirlik"])
        fit_data = prep.fit_transform(X.iloc[fit], y[fit])
        val_data = prep.transform(X.iloc[val])
        reversed_data = fit_data.iloc[::-1] if isinstance(fit_data, pd.DataFrame) else fit_data[::-1]
        model = clone(pipeline.named_steps["knn"]).fit(reversed_data, y[fit][::-1])
        alternate = model.predict_proba(val_data)[:, 1]
        original = scores[val]
        rows.append({
            "katman": k, "rows": len(val),
            "score_changes": int((np.abs(alternate - original) > 1e-10).sum()),
            "alarm_changes": int(((alternate >= threshold) != (original >= threshold)).sum()),
        })
    return rows
