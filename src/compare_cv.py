"""Ramazan'ın CV dosyalarını doğrula ve ortak model seçim kuralını uygula."""

import json
from math import isclose, isfinite
from statistics import mean, stdev

from src.evaluate import EXPECTED_SPLITS_SHA256, N_FOLDS, file_sha256
from src.features import MIN_FREQUENCY, MODEL_FEATURES
from src.model_cv import prefer_selected


MODELS = {
    "dt": "DecisionTreeClassifier", "knn": "KNeighborsClassifier",
    "hgb": "HistGradientBoostingClassifier", "adaboost": "AdaBoostClassifier",
}
METRICS = ("pr_auc", "f1", "recall", "precision")
SIMPLICITY = {"lr": 1, "nb": 2, "dt": 3, "knn": 4, "rf": 5, "et": 5, "adaboost": 6, "hgb": 7}
TRAIN_DATA = "main (deduplicated) — training set only, shared group folds"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _same(a, b):
    return isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def _check_metrics(rows, avg, sd):
    _check([r["katman"] for r in rows] == list(range(N_FOLDS)), "Katman sırası veya sayısı hatalı.")
    for metric in METRICS:
        values = [r[metric] for r in rows]
        _check(all(0 <= x <= 1 for x in values), f"Geçersiz ölçüt: {metric}")
        _check(_same(mean(values), avg[metric]) and _same(stdev(values), sd[metric]),
               f"Ortalama veya örnek standart sapması tutmuyor: {metric}")


def _check_variant(v, reference):
    _check_metrics(v["per_fold"], v["mean"], v["std"])
    rows = v["per_fold_selected_threshold"]
    _check_metrics(rows, v["mean_selected_threshold"], v["std_selected_threshold"])
    details = v["fold_diagnostics"]
    _check(0 <= v["threshold"] <= 1, "Birleşik OOF eşiği geçersiz.")
    for base, raw, row, d in zip(reference, v["per_fold"], rows, details, strict=True):
        _check(d["katman"] == base["katman"] and d["val_satir"] == base["val_satir"]
               and _same(d["val_pozitif_orani"], base["val_pozitif_orani"]), "Katmanlar uyuşmuyor.")
        _check(_same(raw["pr_auc"], row["pr_auc"]) and 0 <= row["threshold"] <= 1
               and row["threshold"] == d["threshold"], "Katman AP veya eşik bilgisi hatalı.")
        c = d["counts"]
        tp, fp, fn, tn = (c[k] for k in ("tp", "fp", "fn", "tn"))
        _check(min(tp, fp, fn, tn) >= 0 and tp + fp + fn + tn == base["val_satir"]
               and _same((tp + fn) / base["val_satir"], base["val_pozitif_orani"]),
               "Hata sayıları katmanla uyuşmuyor.")
        for key, num, den in (("precision", tp, tp + fp), ("recall", tp, tp + fn),
                              ("f1", 2 * tp, 2 * tp + fp + fn)):
            _check(_same(num / den if den else 0, row[key]), f"Katman hata sayılarıyla uyuşmuyor: {key}")
        _check(isfinite(d["fit_seconds"]) and d["fit_seconds"] >= 0 and 0 <= d["train_ap"] <= 1,
               "Eğitim süresi veya eğitim AP değeri geçersiz.")
    for key in ("tp", "fp", "fn", "tn"):
        _check(v["counts_selected"][key] == sum(d["counts"][key] for d in details)
               == sum(v["subgroups"][g]["counts"][key] for g in ("gorulmus", "gorulmemis")),
               f"Katman ve alt grup toplamları tutmuyor: {key}")
    for key in ("train_ap", "fit_seconds"):
        _check(_same(mean(d[key] for d in details), v["mean_" + key]), f"Ortalama tutmuyor: {key}")


def load_results(cv_dir, splits_path):
    """Yalnızca beklenen beş CV dosyasını oku. Test sonuçlarını ve ek deneyleri aday yapma."""
    _check(file_sha256(splits_path) == EXPECTED_SPLITS_SHA256, "Ortak ayrımın özeti değişmiş.")
    baseline = json.loads((cv_dir / "baseline_dummy.json").read_bytes())
    _check(baseline["model"] == "DummyClassifier(strategy='most_frequent')"
           and baseline["threshold"] == 0.5 and baseline["data"] == TRAIN_DATA, "Kukla model değişmiş.")
    reference = baseline["per_fold"]
    _check_metrics(reference, baseline["mean"], baseline["std"])
    _check(sum(r["val_satir"] for r in reference) == 35374
           and sum(round(r["val_satir"] * r["val_pozitif_orani"]) for r in reference) == 3536
           and all(_same(r["pr_auc"], r["val_pozitif_orani"])
                   and r["f1"] == r["recall"] == r["precision"] == 0 for r in reference),
           "Kukla modelin sınıf oranları veya sonuçları beklenenden farklı.")
    records = {}
    for name, estimator in MODELS.items():
        r = json.loads((cv_dir / f"{name}.json").read_bytes())
        _check(r["model"] == estimator and r["data"] == TRAIN_DATA
               and r["split_sha256"] == EXPECTED_SPLITS_SHA256, f"{name} model veya ayrım farkı.")
        prep = r["preprocessing"]
        _check(r["features"] == MODEL_FEATURES and prep["encoding"] == "one-hot"
               and prep["min_frequency"] == MIN_FREQUENCY, f"{name} farklı girdi veya kodlama.")
        variants = r["variants"]
        for version in ("tumu", "mi"):
            _check_variant(variants[version], reference)
        selected = "mi" if prefer_selected(variants["tumu"], variants["mi"]) else "tumu"
        _check(r["selected_variant"] == selected and all(
            r[k] == v for k, v in variants[selected].items() if k != "grid_params"
        ), f"{name} tercih edilen sürümle uyuşmuyor.")
        fs = r["params"]["feature_selection"]
        _check((fs["method"] == "none" and selected == "tumu") or
               (fs["method"] == "mutual_info_classif" and selected == "mi"
                and fs["k"] == len(fs["selected_columns"]) == 50), f"{name} sütun seçimi uyuşmuyor.")
        records[name] = r
    return baseline, records


def choose_model(records, *, paired_fit_seconds=None):
    """Protokol §2.3. RF ve ET için sadece aynı koşullarda ölçülen katman sürelerini kullan."""
    candidates = list(records)
    _check(bool(candidates), "En az bir aday gerekli.")
    steps = []
    for metric, suffix in (("pr_auc", ""), ("f1", "_selected_threshold")):
        if len(candidates) == 1:
            break
        values = {k: records[k]["mean" + suffix][metric] for k in candidates}
        best = max(values.values())
        leaders = [k for k in candidates if values[k] == best]
        deviations = {records[k]["std" + suffix][metric] for k in leaders}
        _check(len(deviations) == 1, "Eşit liderlerin standart sapmaları farklı. Ekip kararı gerekli.")
        sd = deviations.pop()
        limit = best - sd
        candidates = [k for k, score in values.items() if score >= limit]
        steps.append({"metric": metric, "leaders": leaders, "mean": best, "std": sd,
                      "cutoff": limit, "remaining": candidates})
    if len(candidates) > 1 and all(k in SIMPLICITY for k in candidates):
        ranks = {k: SIMPLICITY[k] for k in candidates}
        simplest = min(ranks.values())
        candidates = [k for k in candidates if ranks[k] == simplest]
        steps.append({"metric": "simplicity", "ranks": ranks, "remaining": candidates})

    if set(candidates) == {"rf", "et"}:
        _check(isinstance(paired_fit_seconds, dict) and set(paired_fit_seconds) == {"rf", "et"},
               "RF ve ET için aynı bilgisayarda ölçülen katman süreleri gerekli.")
        averages = {}
        for k in candidates:
            seconds = paired_fit_seconds[k]
            _check(isinstance(seconds, (list, tuple)) and len(seconds) == N_FOLDS
                   and all(type(t) in (float, int) and isfinite(t) and t > 0 for t in seconds),
                   f"{k} için beş pozitif ve sonlu eğitim süresi gerekli.")
            averages[k] = mean(seconds)
        fastest = min(averages.values())
        candidates = [k for k in candidates if averages[k] == fastest]
        steps.append({"metric": "mean_fit_seconds", "means": averages, "remaining": candidates})

    return {"selected_model": candidates[0] if len(candidates) == 1 else None,
            "needs_simplicity_rule": len(candidates) > 1 and steps[-1]["metric"] == "f1",
            "steps": steps}
