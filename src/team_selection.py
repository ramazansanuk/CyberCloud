"""Sekiz modelin ÇD kayıtlarından bireysel ve ortak seçimleri hesapla. Test verisi okunmaz."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from src.compare_cv import MODELS, TRAIN_DATA, _check, _check_metrics, _same, choose_model, load_results
from src.evaluate import EXPECTED_SPLITS_SHA256, N_FOLDS, ROOT, SPLITS_PATH, file_sha256
from src.features import MODEL_FEATURES

RESULTS = ROOT / "results"
TIMING = RESULTS / "rf_et_timing.json"
SELECTION = RESULTS / "team_cv_selection.json"
ECE = {"lr": "LogisticRegression", "nb": "GaussianNB",
       "rf": "RandomForestClassifier", "et": "ExtraTreesClassifier"}


def fingerprint(obj):
    """JSON girintisinden ve işletim sisteminin satır sonlarından bağımsız özet."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def model_signature(record):
    return fingerprint({k: record[k] for k in ("model", "features", "params", "preprocessing")})


def paired_times(timing, records):
    """Farklı makinelerdeki CV dosyalarından iki bağımsız süre seçme."""
    _check(timing["split_sha256"] == EXPECTED_SPLITS_SHA256, "Sürelerin ayrımı farklı.")
    _check(timing["fold_ids"] == list(range(N_FOLDS)), "Sürelerin katman sırası hatalı.")
    times = {}
    for key in ("rf", "et"):
        row = timing["models"][key]
        _check(row["model_sha256"] == model_signature(records[key]),
               f"{key} yapılandırması değişmiş. İki süreyi birlikte yeniden ölçün.")
        seconds = row["fit_seconds"]
        _check(len(seconds) == N_FOLDS and _same(mean(seconds), row["mean_fit_seconds"])
               and _same(stdev(seconds), row["std_fit_seconds"]), f"{key} süre özeti tutmuyor.")
        times[key] = seconds
    return times


def validate_cv(key, record, reference, timing):
    _check(record["model"] == ECE[key] and record["data"] == TRAIN_DATA
           and record["features"] == MODEL_FEATURES, f"{key} model veya veri tanımı uyuşmuyor.")
    # İlk PR'da ayrım izi yoktu. Yalnızca ortak katmanlarda doğrulanan kayıtları kabul et.
    if "split_sha256" in record:
        _check(record["split_sha256"] == EXPECTED_SPLITS_SHA256, f"{key} katman dosyası farklı.")
    else:
        _check(fingerprint(record) == timing["verified_cv_sha256"][key],
               f"{key} için doğrulanmış kayıt veya split_sha256 gerekli.")
    for suffix in ("", "_selected_threshold"):
        _check_metrics(record["per_fold" + suffix], record["mean" + suffix], record["std" + suffix])
    for ref, default, selected in zip(reference, record["per_fold"],
                                      record["per_fold_selected_threshold"], strict=True):
        k = ref["katman"]
        sizes = default if "val_satir" in default else record["fold_diagnostics"][k]
        _check(sizes["katman"] == k and sizes["val_satir"] == ref["val_satir"]
               and _same(sizes["val_pozitif_orani"], ref["val_pozitif_orani"]),
               f"{key} doğrulama katmanları uyuşmuyor.")
        _check(_same(default["pr_auc"], selected["pr_auc"])
               and 0 <= selected.get("threshold", selected.get("esik", -1)) <= 1,
               f"{key} eşik veya katman AP değeri hatalı.")


def decisions(models, seconds):
    ramazan = {key: models[key] for key in MODELS}
    ecenur = {key: models[key] for key in ECE}
    return {
        "individual": {"ramazan": choose_model(ramazan),
                       "ecenur": choose_model(ecenur, paired_fit_seconds=seconds)},
        "team": choose_model(models, paired_fit_seconds=seconds),
    }


def verify_saved(result, timing):
    """Ecenur'un dosyaları henüz dalda yokken kayıtlı özetlerden kararı denetle."""
    _check(result["split_sha256"] == timing["split_sha256"] == EXPECTED_SPLITS_SHA256
           == file_sha256(SPLITS_PATH), "Ayrım doğrulanamadı.")
    _check(result["timing_sha256"] == fingerprint(timing), "Ölçüm kaydı değişti.")
    _check(set(result["candidates"]) == set(MODELS) | set(ECE), "Sekiz model gerekli.")
    seconds = {k: timing["models"][k]["fit_seconds"] for k in ("rf", "et")}
    for key, value in decisions(result["candidates"], seconds).items():
        _check(value == result[key], "Kayıtlı karar hesaplanan sonuçla uyuşmuyor.")


def team_result(ece_dir, timing):
    baseline, ramazan = load_results(RESULTS / "cv", SPLITS_PATH)
    ecenur = {}
    for key in ECE:
        path = ece_dir / f"{key}.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path.name} eksik. Ecenur'un dört CV kaydını --ece-cv ile gösterin.")
        record = json.loads(path.read_bytes())
        validate_cv(key, record, baseline["per_fold"], timing)
        ecenur[key] = record

    seconds = paired_times(timing, ecenur)
    models = {**ramazan, **ecenur}
    return {
        "scope": "training CV only", "protocol": "reports/final_test_protokolu.md#2.3",
        "split_sha256": EXPECTED_SPLITS_SHA256, "timing_file": TIMING.name,
        "timing_sha256": fingerprint(timing),
        "candidates": {k: {field: r[field] for field in (
            "model", "mean", "std", "mean_selected_threshold", "std_selected_threshold"
        )} for k, r in models.items()},
        **decisions(models, seconds),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ece-cv", type=Path, help="Ecenur'un CV klasörü")
    parser.add_argument("--saved", action="store_true", help="Yalnızca kayıtlı seçimi doğrula")
    parser.add_argument("--save", action="store_true", help="Ekip seçim kaydını güncelle")
    args = parser.parse_args()
    timing = json.loads(TIMING.read_bytes())
    if args.saved:
        if args.save or args.ece_cv:
            parser.error("--saved yalnızca kayıtlı seçimi okur.")
        result = json.loads(SELECTION.read_bytes())
        verify_saved(result, timing)
    else:
        result = team_result(args.ece_cv or RESULTS / "cv", timing)
    for name, choice in {**result["individual"], "ekip": result["team"]}.items():
        print(name, "→", choice["selected_model"] or "Eşitlik sürüyor")
    if args.save:
        SELECTION.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
