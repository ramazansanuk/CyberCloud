"""Ramazan'ın tek final turu için yapılandırma, sonuç doğrulama ve dosya kaydı."""

from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from sklearn.base import BaseEstimator

from src.compare_cv import MODELS, METRICS, choose_model
from src.evaluate import EXPECTED_SPLITS_SHA256
from src.features import MODEL_FEATURES
from src.team_selection import fingerprint

CODES = {"kukla", *MODELS}
GROUPS = ("gorulmus", "gorulmemis")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _pipeline_spec(value):
    """repr içindeki bellek adreslerini ve kısaltmaları kayda taşımadan ayarları sakla."""
    if isinstance(value, BaseEstimator):
        return {"sinif": _pipeline_spec(type(value)),
                "ayarlar": _pipeline_spec(value.get_params(deep=False))}
    if isinstance(value, (tuple, list)):
        return [_pipeline_spec(item) for item in value]
    if isinstance(value, dict):
        return {key: _pipeline_spec(item) for key, item in value.items()}
    if callable(value):
        return f"{getattr(value, '__module__', type(value).__module__)}.{value.__name__}"
    if isinstance(value, float) and math.isnan(value):
        return {"eksik_deger": "NaN"}
    return value


FREEZE_PATH = Path(__file__).resolve().parents[1] / "results" / "ramazan_model_freeze.json"
FREEZE_SHA256 = "9775a0217cc159d4a1c0544df774ca1f7ebc016faec6fa812123d34c11682f70"


def _decision(record):
    """Sürelerden bağımsız olarak yalnızca seçimi belirleyen bilgileri sakla."""
    variant = record["selected_variant"]
    fields = ("model", "features", "preprocessing", "implementation", "training_order",
              "imbalance", "selection_rule", "selected_variant", "threshold_rule", "threshold")
    decision = {key: record[key] for key in fields if key in record}
    decision["params"] = record["params"]
    decision["grid_params"] = record["variants"][variant]["grid_params"]
    return decision


def verify_frozen_cv(records, thresholds):
    """Sabit kayıt eksikse veya karar değiştiyse dur. Burada yeni kayıt üretilmez."""
    frozen = json.loads(FREEZE_PATH.read_bytes())
    _check(fingerprint(frozen) == FREEZE_SHA256, "Sabit model kaydı değişmiş.")
    _check(set(records) == set(MODELS) and set(thresholds) == CODES, "Model listesi değişmiş.")
    _check(frozen["split_sha256"] == EXPECTED_SPLITS_SHA256 and
           frozen["features"] == MODEL_FEATURES, "Ayrım veya girdi sırası değişmiş.")
    for key, row in records.items():
        _check(row["split_sha256"] == frozen["split_sha256"], f"{key} ayrımı değişmiş.")
        _check(_decision(row) == frozen["models"][key], f"{key} için sabit model kararı değişmiş.")
    _check(thresholds == frozen["thresholds"], "Sabit karar eşikleri değişmiş.")
    _check(choose_model(records)["selected_model"] == frozen["individual_choice"],
           "Bireysel model tercihi değişmiş.")
    return frozen


def verify_frozen_models(models, thresholds, records):
    """Gerçek kurucuları da kontrol et. Bu adım veri yüklemeden önce çalışır."""
    frozen = verify_frozen_cv(records, thresholds)
    _check(set(models) == CODES, "Kurulan modeller eksik veya fazla.")
    for key, model in models.items():
        _check(fingerprint(_pipeline_spec(model)) == frozen["pipeline_sha256"][key],
               f"{key} için kurulan model veya ön işleme değişmiş.")
    _check(f"{sys.version_info.major}.{sys.version_info.minor}" == frozen["python"],
           "Python sürümü sabit kayıttan farklı.")
    for package, expected in frozen["packages"].items():
        _check(version(package) == expected, f"{package} sürümü sabit kayıttan farklı.")
    for filename, expected in frozen["source_sha256"].items():
        code = Path(__file__).with_name(filename).read_text(encoding="utf-8")
        _check(hashlib.sha256(code.encode("utf-8")).hexdigest() == expected,
               f"{filename} sabit kayıt oluşturulduktan sonra değişmiş.")


def configuration(models, thresholds, records, split_hash, data_hash):
    _check(split_hash == EXPECTED_SPLITS_SHA256, "Ortak ayrım değişmiş.")
    _check(re.fullmatch("[a-f0-9]{64}", data_hash), "Veri izi geçersiz.")
    _check(set(models) == set(thresholds) == CODES and set(records) == set(MODELS),
           "Dört aday ve kukla model gerekli.")
    _check(thresholds["kukla"] == 0.5 and models["kukla"].strategy == "most_frequent",
           "Kukla model değişmiş.")
    for key, record in records.items():
        _check(record["split_sha256"] == split_hash and record["features"] == MODEL_FEATURES
               and record["threshold"] == thresholds[key] and 0 <= thresholds[key] <= 1,
               f"{key} için ayrım, girdi veya eşik uyuşmuyor.")
    return {
        "ayrim_sha256": split_hash, "veri_sha256": data_hash,
        "girdiler": list(MODEL_FEATURES),
        "pipeline": _pipeline_spec(models),
        "ayarlar": {k: r["params"] for k, r in records.items()},
        "son_modeller": {k: r["selected_variant"] for k, r in records.items()},
        # Kuklanın sabit 0,5 eşiği yalnızca kendi sonuç satırında yer alır.
        "esikler": {key: thresholds[key] for key in MODELS},
    }


def group_summary(labels, masks):
    """Ekip tablosunun beklediği dört alanı doğrudan sonuç kaydına ekle."""
    labels = np.asarray(labels)
    _check(set(masks) == set(GROUPS), "Görülmüş ve görülmemiş gruplar gerekli.")
    masks = {name: np.asarray(masks[name]) for name in GROUPS}
    _check(labels.ndim == 1 and all(mask.dtype == bool and mask.shape == labels.shape
                                    for mask in masks.values()), "Alt grup maskeleri geçersiz.")
    _check(np.all(masks["gorulmus"] ^ masks["gorulmemis"]),
           "Her satır tam olarak bir alt grupta yer almalı.")
    summary = {}
    for name in GROUPS:
        group = labels[masks[name]]
        summary[f"{name}_satir"] = len(group)
        summary[f"{name}_pozitif_orani"] = float(group.mean()) if len(group) else None
    return summary


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _same(value, target):
    return _number(value) and math.isclose(value, target, abs_tol=1e-9, rel_tol=0)


def _positive_count(n, rate):
    if not n:
        _check(rate is None, "Boş grubun pozitif oranı tanımsız olmalı.")
        return 0
    _check(_number(rate) and 0 <= rate <= 1, "Pozitif oranı geçersiz.")
    # Ekip tablosuyla aynı toleransı şüpheli satır sayısına uygula.
    raw_count = n * rate
    count = round(raw_count)
    _check(abs(raw_count - count) <= 1e-8, "Pozitif oranı satır sayısıyla uyuşmuyor.")
    return count


def _check_rates(label, scores, tn, fp, fn, tp):
    """Payda sıfır olduğunda compute_metrics ile aynı şekilde sıfır bekle."""
    n = tn + fp + fn + tp
    for metric, num, den in (("precision", tp, tp + fp), ("recall", tp, tp + fn),
                             ("f1", 2 * tp, 2 * tp + fp + fn), ("accuracy", tn + tp, n)):
        _check(_same(scores[metric], num / den if den else 0),
               f"{label} matrisi ile {metric} uyuşmuyor.")


def _group_counts(label, scores, n, positives):
    """Recall ve doğruluktan tam sayı adaylarını çıkarıp dört oranı da doğrula."""
    if not n:
        return (0, 0, 0, 0)
    tp = round(positives * scores["recall"])
    tn = round(n * scores["accuracy"]) - tp
    fp, fn = n - positives - tn, positives - tp
    counts = (tn, fp, fn, tp)
    _check(min(counts) >= 0, f"{label} için sınıf sayıları olanaksız.")
    _check_rates(label, scores, *counts)
    return counts


def _validate_model(key, row, threshold, sizes):
    _check(_same(row["esik"], threshold), f"{key} eşiği değişmiş.")
    seconds = row["egitim_suresi_sn"]
    _check(_number(seconds) and seconds >= 0, f"{key} eğitim süresi geçersiz.")
    for group, (n, positives) in sizes.items():
        _check(isinstance(row.get(group), dict), f"{key} / {group} sonuçları eksik.")
        for metric in (*METRICS, "accuracy"):
            _check(metric in row[group], f"{key} / {group} / {metric} eksik.")
            value = row[group][metric]
            undefined = not n or (metric == "pr_auc" and positives in (0, n))
            valid = value is None if undefined else _number(value) and 0 <= value <= 1
            _check(valid, f"{key} / {group} / {metric} geçersiz.")
            if key == "kukla" and not undefined:
                expected = {"pr_auc": positives / n, "accuracy": 1 - positives / n}
                _check(_same(value, expected.get(metric, 0)), f"Kukla model {group} ile uyuşmuyor.")

    matrix = row["karisiklik_matrisi"]
    _check(isinstance(matrix, list) and len(matrix) == 2 and all(
        isinstance(r, list) and len(r) == 2 and all(type(x) is int and x >= 0 for x in r)
        for r in matrix), f"{key} karışıklık matrisi geçersiz.")
    (tn, fp), (fn, tp) = matrix
    n, positives = sizes["tum"]
    _check(tp + fn == positives and tn + fp == n - positives, f"{key} sınıf sayıları uyuşmuyor.")
    _check_rates(key, row["tum"], tn, fp, fn, tp)

    counts = [_group_counts(f"{key} / {g}", row[g], *sizes[g]) for g in GROUPS]
    _check(tuple(map(sum, zip(*counts))) == (tn, fp, fn, tp),
           f"{key} alt grup toplamları genel karışıklık matrisiyle uyuşmuyor.")
    # AP sıralamaya bağlıdır. Yalnızca bütün satırlar aynı gruptaysa doğrudan karşılaştırılır.
    for group in GROUPS:
        if sizes[group][0] == n and 0 < positives < n:
            _check(_same(row[group]["pr_auc"], row["tum"]["pr_auc"]),
                   f"{key} / {group} AP değeri genel sonuçla uyuşmuyor.")


def validate_result(result, config):
    _check(result["yapilandirma"] == config, "Final yapılandırması farklı. Kayıt korunuyor.")
    datetime.fromisoformat(result["tarih"])
    n = result["test_satir"]
    _check(type(n) is int and n == 8843, "Test satır sayısı farklı.")
    sizes = {"tum": (n, _positive_count(n, result["test_pozitif_orani"]))}
    for name in GROUPS:
        _check(f"{name}_satir" in result and f"{name}_pozitif_orani" in result,
               f"{name} için satır sayısı veya şüpheli oranı eksik.")
        size = result[f"{name}_satir"]
        _check(type(size) is int and 0 <= size <= n, f"{name} satır sayısı geçersiz.")
        sizes[name] = size, _positive_count(size, result[f"{name}_pozitif_orani"])
    _check(all(sum(sizes[g][i] for g in GROUPS) == sizes["tum"][i] for i in (0, 1))
           and _same(result["gorulmus_orani"], sizes["gorulmus"][0] / n),
           "Alt grup sayıları veya oranları uyuşmuyor.")
    _check(set(result["modeller"]) == CODES, "Final model listesi farklı.")
    thresholds = config.get("esikler")
    _check(isinstance(thresholds, dict) and set(thresholds) == set(MODELS),
           "Eşik listesinde yalnızca dört aday bulunmalı.")
    for key, row in result["modeller"].items():
        threshold = 0.5 if key == "kukla" else thresholds[key]
        _validate_model(key, row, threshold, sizes)


def load_saved_result(directory, records, thresholds):
    """Tablo 36 için yalnızca mevcut kaydı oku. Veri yükleme veya ölçüm yapma."""
    path = directory / "ramazan.json"
    started = directory / ".ramazan.started.log"
    pending = directory / ".ramazan.pending.log"
    if pending.exists() or (started.exists() and not path.exists()):
        raise ValueError("Final turu başlamış ancak kayıt tamamlanmamış. Dosyaları inceleyin.")
    if not path.exists():
        return None

    frozen = verify_frozen_cv(records, thresholds)
    try:
        result = json.loads(path.read_bytes())
        config = result["yapilandirma"]
        pipelines = config["pipeline"]
        _check(isinstance(pipelines, dict) and
               {k: fingerprint(v) for k, v in pipelines.items()} == frozen["pipeline_sha256"],
               "Kayıtlı modeller veya ön işleme sabit kararla uyuşmuyor.")
        # Ham veriyi açmadan veri izinin biçimini ve varsa yerel başlangıç kaydını denetle.
        data_hash = config["veri_sha256"]
        _check(isinstance(data_hash, str) and re.fullmatch("[a-f0-9]{64}", data_hash),
               "Kayıtlı veri izi geçersiz.")
        if started.exists():
            start = json.loads(started.read_bytes())
            _check(start["yapilandirma"] == config and start["tarih"] == result["tarih"],
                   "Sonuç ve başlangıç kaydı uyuşmuyor.")
        expected = {
            "ayrim_sha256": frozen["split_sha256"], "veri_sha256": data_hash,
            "girdiler": frozen["features"], "pipeline": pipelines,
            "ayarlar": {k: r["params"] for k, r in records.items()},
            "son_modeller": {k: r["selected_variant"] for k, r in records.items()},
            "esikler": {k: thresholds[k] for k in MODELS},
        }
        validate_result(result, expected)
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Final kaydı eksik veya okunamıyor. Tablo oluşturulmadı.") from exc
    return result


def comparison_table(cv_table, names, metrics, result):
    """Doğrulanmış test değerlerini model koduyla eşleştir. ÇD tablosu değişmez."""
    table = cv_table.copy()
    if result is None:
        table.insert(len(table.columns) - 1, "Test", "Bekliyor")
        return table

    rows = result["modeller"]
    labels = {"kukla": "Kukla", **names}
    _check(set(labels) == CODES and set(labels.values()) == set(table.index)
           and table.index.is_unique, "Tablodaki model adları uyuşmuyor.")
    for metric, title in metrics.items():
        values = {label: rows[key]["tum"][metric] for key, label in labels.items()}
        best = max(values.values())
        table[f"Test {title}"] = {name: f"{value:.4f}" + (" ★" if value == best else "")
                                 for name, value in values.items()}
    table["Son eğitim (sn)"] = {
        label: f"{rows[key]['egitim_suresi_sn']:.5f}" for key, label in labels.items()
    }
    return table


def _write_new(path, content):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def record_once(directory, config, measure):
    """Yalnızca yetkilendirilmiş hücreden çağrılır. Geçerli bir sonuç varsa ölçüm yapılmaz."""
    path = directory / "ramazan.json"
    if path.exists():
        result = json.loads(path.read_bytes())
        validate_result(result, config)
        return result

    directory.mkdir(parents=True, exist_ok=True)
    started = directory / ".ramazan.started.log"
    pending = directory / ".ramazan.pending.log"
    if pending.exists():
        raise FileExistsError("Tamamlanmamış sonuç var. Tekrar çalıştırmadan kaydı inceleyin.")
    date = datetime.now().astimezone().isoformat(timespec="seconds")
    # İki çekirdek aynı anda başlasa da yalnızca biri ölçüme geçebilir.
    # Hata veya dosya kaybı durumunda otomatik tekrarı önlemek için işaret kalır.
    try:
        _write_new(started, {"tarih": date, "yapilandirma": config})
    except FileExistsError as exc:
        raise FileExistsError("Final turu daha önce başlatılmış. Tekrar ölçüm yapılmadı.") from exc

    result = {**measure(), "tarih": date, "yapilandirma": config}
    _write_new(pending, result)
    validate_result(result, config)
    # Tamamlanmış dosyayı tek işlemde görünür yap. Var olan bir kaydı asla ezme.
    os.link(pending, path)
    pending.unlink()
    return result
