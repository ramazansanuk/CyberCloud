"""Eğitim gruplarında model araması, iç katmanlarla eşik seçimi ve CV özeti."""

from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import GridSearchCV

from src.evaluate import (check_no_group_leakage, compute_metrics, cv_folds, select_threshold,
                          summarize_folds)
from src.features import MODEL_FEATURES, TARGET, model_inputs


def _training_data(train):
    folds = list(cv_folds(train))  # set ve cv_fold denetimi etiketi okumadan önce yapılır.
    check_no_group_leakage(train)
    X, y = model_inputs(train), train[TARGET].to_numpy()
    if any(set(y[val]) != {0, 1} for _, val in folds):
        raise ValueError("Her katmanda iki sınıf da bulunmalı.")
    return X, y, folds


def grid_search(train, pipeline, grid):
    """Ortalama AP'yi en yüksek yapan ayar. Tam eşitlikte ızgaradaki ilk aday."""
    X, y, folds = _training_data(train)
    # Yalnızca aynı eğitim verisi ve dönüşümle yapılan tekrarlı işlemleri paylaş.
    with TemporaryDirectory(prefix="cybercloud_cv_") as cache:
        search = GridSearchCV(
            clone(pipeline).set_params(memory=cache), grid, cv=folds,
            scoring="average_precision", return_train_score=True, refit=False,
            error_score="raise", n_jobs=1,
        ).fit(X, y)
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        scores = [float(results[f"split{k}_test_score"][i]) for k in range(len(folds))]
        rows.append({
            "params": params, "train_ap": float(results["mean_train_score"][i]),
            "cv_ap": float(np.mean(scores)), "std_ap": float(np.std(scores, ddof=1)),
            "fold_ap": scores,
        })
    return search.best_params_, rows


def inner_folds(outer_train, fold_ids):
    """Tüm eğitim kümesindeki konumları koruyarak dış eğitimi iç turlara ayırır."""
    ids = fold_ids[outer_train]
    for k in np.unique(ids):
        yield outer_train[ids != k], outer_train[ids == k]


def _score(estimator, X):
    if list(estimator.classes_) != [0, 1]:
        raise ValueError("Sınıflar 0 ve 1 olmalı.")
    return estimator.predict_proba(X)[:, 1]


def _inner_threshold(pipeline, X, y, outer_train, fold_ids):
    # Dış doğrulama ne bu skorlarda ne de eşiği belirleyen etiketlerde yer alır.
    inner_scores = np.full(len(y), np.nan)
    for fit_idx, val_idx in inner_folds(outer_train, fold_ids):
        fitted = clone(pipeline).fit(X.iloc[fit_idx], y[fit_idx])
        inner_scores[val_idx] = _score(fitted, X.iloc[val_idx])
    scores = inner_scores[outer_train]
    if not np.isfinite(scores).all():
        raise ValueError("Eksik iç doğrulama skoru.")
    return select_threshold(y[outer_train], scores)[0]


def _summary(rows):
    summary = summarize_folds(rows)
    return summary["mean"].to_dict(), summary["std"].to_dict()


def _counts(y, predicted):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate_cv(train, pipeline):
    """Sabit ayarla dış CV. Eşik her dış turun eğitiminde ayrıca seçilir.

    Dönen OOF skorları yalnızca eğitim kayıtlarına aittir. Birleşik OOF eşiği
    gelecekteki kullanım içindir. Raporlanan CV için katmana özgü eşikler kullanılır.
    """
    X, y, folds = _training_data(train)
    fold_ids = train["cv_fold"].to_numpy()
    pattern = X.groupby(MODEL_FEATURES, sort=False, dropna=False).ngroup().to_numpy()
    scores = np.full(len(y), np.nan)
    predicted = np.zeros(len(y), dtype=bool)
    seen = np.zeros(len(y), dtype=bool)
    default, selected, diagnostics = [], [], []
    for k, (fit_idx, val_idx) in enumerate(folds):
        threshold = _inner_threshold(pipeline, X, y, fit_idx, fold_ids)
        fitted = clone(pipeline)
        X_fit, y_fit = X.iloc[fit_idx], y[fit_idx]
        start = perf_counter()
        fitted.fit(X_fit, y_fit)
        duration = perf_counter() - start
        proba = _score(fitted, X.iloc[val_idx])
        scores[val_idx] = proba
        predicted[val_idx] = proba >= threshold
        seen[val_idx] = np.isin(pattern[val_idx], pattern[fit_idx])
        default.append(compute_metrics(y[val_idx], proba))
        selected.append(compute_metrics(y[val_idx], proba, threshold))
        detail = {
            "katman": k, "val_satir": len(val_idx), "val_pozitif_orani": float(y[val_idx].mean()),
            "threshold": threshold, "fit_seconds": duration,
            "train_ap": float(average_precision_score(y_fit, _score(fitted, X_fit))),
            "counts": _counts(y[val_idx], predicted[val_idx]),
        }
        diagnostics.append(detail)
    if not np.isfinite(scores).all():
        raise ValueError("Eksik dış doğrulama skoru.")
    mean, std = _summary(default)
    mean_selected, std_selected = _summary(selected)
    record = {
        "threshold": select_threshold(y, scores)[0],
        "threshold_rule": "Max F1 on pooled training OOF scores. CV uses inner OOF thresholds per fold.",
        "mean": mean, "std": std, "mean_selected_threshold": mean_selected,
        "std_selected_threshold": std_selected,
        "per_fold": [{"katman": k, **row} for k, row in enumerate(default)],
        "per_fold_selected_threshold": [
            {"katman": k, "threshold": diagnostics[k]["threshold"], **row}
            for k, row in enumerate(selected)
        ],
        "fold_diagnostics": diagnostics,
        "mean_fit_seconds": float(np.mean([d["fit_seconds"] for d in diagnostics])),
        "mean_train_ap": float(np.mean([d["train_ap"] for d in diagnostics])),
        "counts_05": _counts(y, scores >= 0.5),
        "counts_selected": _counts(y, predicted),
    }
    # Alt kümelerde AP ve diğer ölçütler yine katman bazında hesaplanır.
    record["subgroups"] = {}
    for name, mask in (("gorulmus", seen), ("gorulmemis", ~seen)):
        rows = []
        for k, (_, val_idx) in enumerate(folds):
            part = val_idx[mask[val_idx]]
            if len(np.unique(y[part])) == 2:
                rows.append(compute_metrics(y[part], scores[part], diagnostics[k]["threshold"]))
        # Bir katmanda sınıf eksikse eksik kapsamı beş katmanlık puan gibi sunma.
        avg, sd = _summary(rows) if len(rows) == len(folds) else (None, None)
        record["subgroups"][name] = {
            "rows": int(mask.sum()), "positives": int(y[mask].sum()),
            "positive_rate": float(y[mask].mean()) if mask.any() else None,
            "mean": avg, "std": sd, "counts": _counts(y[mask], predicted[mask]),
        }
    return record, scores, predicted, seen


def prefer_selected(full, reduced):
    """Aynı algoritmanın iki sürümü için tek standart sapma kuralı."""
    return reduced["mean"]["pr_auc"] >= full["mean"]["pr_auc"] - full["std"]["pr_auc"]
