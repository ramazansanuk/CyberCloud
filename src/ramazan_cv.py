"""Ramazan'ın yeniden hesaplanan CV sonuçlarını kayıtlı dosyalara yazmadan denetler."""

import json
from math import isfinite
from pathlib import Path

from src.compare_cv import MODELS
from src.evaluate import file_sha256


def _read(path):
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{path.name} eksik. Depodaki kayıt gerekli.") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path.name} okunamadı. Kayıt değiştirilmedi.") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} bir JSON nesnesi olmalı.")
    return value


def check_cv_sources(results: Path):
    """Uzun hesaplara başlamadan önce model, seçim ve analiz kayıtlarının bağını kontrol et."""
    selection = results / "ramazan_cv_selection.json"
    analysis = results / "ramazan_cv_analysis.json"
    saved = _read(selection)
    details = _read(analysis)
    sources = {}
    for model in ("baseline_dummy", *MODELS):
        path = results / "cv" / f"{model}.json"
        sources[path.name] = file_sha256(path)
    for path, record in ((selection, saved), (analysis, details)):
        if record.get("sources_sha256") != sources:
            raise ValueError(f"{path.name} ile CV dosyalarının SHA-256 özetleri uyuşmuyor.")
    if details.get("selection_sha256") != file_sha256(selection):
        raise ValueError(f"{analysis.name} farklı bir seçim kaydına bağlı.")


def _compare(saved, current, field):
    if isinstance(saved, dict) and isinstance(current, dict):
        different = saved.keys() ^ current.keys()
        if different:
            raise ValueError(f"{field} alanları farklı. Eksik veya fazla alanlar: {sorted(different)}")
        for key, old in saved.items():
            new = current[key]
            name = f"{field}.{key}"
            if key in ("fit_seconds", "mean_fit_seconds"):
                # Süre değişebilir, fakat eksik, negatif veya sonsuz bir ölçümü kabul etme.
                if not all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in (old, new)):
                    raise ValueError(f"{name} için eğitim süresi geçersiz.")
            else:
                _compare(old, new, name)
    elif isinstance(saved, list) and isinstance(current, list):
        if len(saved) != len(current):
            raise ValueError(f"{field} uzunluğu değişti.")
        for i, (old, new) in enumerate(zip(saved, current, strict=True)):
            _compare(old, new, f"{field}[{i}]")
    elif type(saved) is not type(current) or saved != current:
        raise ValueError(f"{field} değişti. Kayıtlı değer {saved!r}, yeni değer {current!r}.")


def verify_cv_record(path: Path, computed: dict):
    """Katmanlar, sürümler ve seçimler dahil tüm sonuçları JSON biçiminde karşılaştır."""
    saved = _read(path)
    try:
        current = json.loads(json.dumps(computed, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path.name} için yeni sonuç geçerli JSON değil.") from exc
    _compare(saved, current, path.name)
