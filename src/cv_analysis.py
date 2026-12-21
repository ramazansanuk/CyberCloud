"""Seçili modeller için doğrulama katmanlarında permütasyon ve hata analizi."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix

from src.evaluate import RANDOM_STATE
from src.features import MODEL_FEATURES
from src.model_cv import _training_data


PAIRS = {
    "Kullanıcı": ("userId", "isSystemUser"),
    "Bağlama alanı": ("mountNamespace", "isDefaultMount"),
    "Dönüş değeri": ("returnValue", "returnSign"),
}
BLOCKS = {**{name: (name,) for name in MODEL_FEATURES}, **PAIRS}


def shuffled_queries(X, columns, orders):
    """Bir tekrarda seçili sütunların hepsine aynı satır sırasını uygula."""
    copies = []
    for order in orders:
        part = X.copy()
        for col in columns:
            part[col] = X[col].array.take(order)
        copies.append(part)
    return pd.concat(copies, ignore_index=True)


def permutation_drops(model, X, y, baseline, fold, repeats=5):
    """Her blokta aynı beş karıştırmayı kullan. AP her tekrarda ayrı hesaplanır."""
    rng = np.random.default_rng([RANDOM_STATE, fold])
    orders = [rng.permutation(len(X)) for _ in range(repeats)]
    rows = []
    for label, columns in BLOCKS.items():
        queries = shuffled_queries(X, columns, orders)
        # Tek çağrı ile yinelenen k-NN sorguları da paylaşılır.
        scores = model.predict_proba(queries)[:, 1].reshape(repeats, len(X))
        drops = [float(baseline - average_precision_score(y, p)) for p in scores]
        rows.append({"block": label, "fold": fold, "drops": drops, "mean": float(np.mean(drops))})
    return rows


def explain_cv(train, pipeline, record, repeats=5):
    """Yalnızca eğitim gruplarını kullan. Yeni ayar veya eşik seçme."""
    X, y, folds = _training_data(train)
    if train["row_id"].duplicated().any() or not train["row_id"].is_monotonic_increasing:
        raise ValueError("Eğitim kayıtları benzersiz row_id ile artan sırada olmalı.")
    if record["features"] != MODEL_FEATURES or repeats < 1:
        raise ValueError("Girdi listesi veya tekrar sayısı geçersiz.")
    scores = np.full(len(y), np.nan)
    thresholds = np.full(len(y), np.nan)
    evidence = np.full(len(y), -1, dtype=int)
    pattern = X.groupby(MODEL_FEATURES, sort=False, dropna=False).ngroup().to_numpy()
    results = []
    for k, ((tr, va), detail, metrics) in enumerate(zip(
            folds, record["fold_diagnostics"], record["per_fold"], strict=True)):
        if k != detail["katman"] or k != metrics["katman"] or len(va) != detail["val_satir"]:
            raise ValueError("Kayıtlı katmanlar uyuşmuyor.")
        # Bir örüntünün kaç farklı etiketi olduğunu yalnızca o turun eğitiminde say.
        counts = pd.Series(y[tr]).groupby(pattern[tr]).nunique()
        evidence[va] = counts.reindex(pattern[va], fill_value=0).to_numpy()
        fitted = clone(pipeline).fit(X.iloc[tr], y[tr])
        val = X.iloc[va]
        scores[va] = fitted.predict_proba(val)[:, 1]
        thresholds[va] = detail["threshold"]
        baseline = average_precision_score(y[va], scores[va])
        cm = confusion_matrix(y[va], scores[va] >= thresholds[va], labels=[0, 1])
        if (not np.isclose(baseline, metrics["pr_auc"], rtol=0, atol=1e-12)
                or dict(zip(("tn", "fp", "fn", "tp"), cm.ravel())) != detail["counts"]):
            raise ValueError(f"{k}. katman puanları veya hataları önceki CV kaydıyla uyuşmuyor.")
        results.extend(permutation_drops(fitted, val, y[va], baseline, k, repeats))
    if not np.isfinite(scores).all() or not np.isin(evidence, [0, 1, 2]).all():
        raise ValueError("Eksik doğrulama sonucu.")
    out = train[["row_id", "cv_fold", "sus", *MODEL_FEATURES]].reset_index(drop=True).copy()
    out["score"], out["threshold"], out["train_labels"] = scores, thresholds, evidence
    out["alarm"] = scores >= thresholds
    out["fp"] = (y == 0) & out["alarm"]
    out["fn"] = (y == 1) & ~out["alarm"]
    return results, out


def error_groups(out, column):
    """Hata oranlarında yalnızca ilgili sınıfı payda olarak kullan."""
    table = out.groupby(column, observed=True, dropna=False).agg(
        rows=("sus", "size"), positives=("sus", "sum"), fp=("fp", "sum"), fn=("fn", "sum")
    )
    table["negatives"] = table["rows"] - table["positives"]
    for error, total in [("fp", "negatives"), ("fn", "positives")]:
        table[error + "_rate"] = table[error] / table[total].replace(0, np.nan)
    return table
