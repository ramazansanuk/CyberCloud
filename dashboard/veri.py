from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

KOK = Path(__file__).resolve().parents[1]

BEKLENEN_AYRIM = "ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f"
TEST_SATIR = 8843
OLCUTLER = ("pr_auc", "f1", "recall", "precision")

MODELLER = {
    "lr": ("Lojistik Regresyon", "Ecenur", "temel"),
    "nb": ("GaussianNB", "Ecenur", "temel"),
    "rf": ("Random Forest", "Ecenur", "topluluk"),
    "et": ("Extra Trees", "Ecenur", "topluluk"),
    "dt": ("Karar Ağacı", "Ramazan", "temel"),
    "knn": ("k-NN", "Ramazan", "temel"),
    "hgb": ("HistGradientBoosting", "Ramazan", "topluluk"),
    "adaboost": ("AdaBoost", "Ramazan", "topluluk"),
}
UYE_MODELLERI = {
    "ecenur": {k for k, v in MODELLER.items() if v[1] == "Ecenur"},
    "ramazan": {k for k, v in MODELLER.items() if v[1] == "Ramazan"},
}

OZNITELIKLER_14 = ["processId", "parentProcessId", "userId", "mountNamespace", "processName", "eventId",
                   "argsNum", "returnValue", "stackDepth", "returnSign", "isOSProcess", "isOSParent",
                   "isSystemUser", "isDefaultMount"]
SUREC_KIMLIKLERI = ["processId", "parentProcessId"]
SAYISAL = ["argsNum", "returnValue", "stackDepth"]
IKILI = ["isOSProcess", "isOSParent", "isSystemUser", "isDefaultMount"]

METRIKLER = (*OLCUTLER, "accuracy")

KARAR_IZI = {"ecenur": "4111122923e623bb6a2e5870af73b4d5ef481e661eed12859f943535e63fc76e",
             "ramazan": "c4d9723ddf261eee85632f809e298225299dec5d921d432071926ac09e7b038b"}
KURULUM_IZI = {"ecenur": "956e917ec402bfaa754268de0d3c408af780ef76b57b00c38c4c859741bc0ddf",
               "ramazan": "640455bd8feee3ba1355ca2d2f5b78fd3e9ecb22178b9aa8dcb64406b9ffbfd3"}

ECE_NOTEBOOK = "EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb"
ECE_TUMU_YEDEK = {
    "lr": {"tumu": "0,930 ± 0,006", "fark": "−0,000"},
    "nb": {"tumu": "0,917 ± 0,005", "fark": "−0,001"},
    "rf": {"tumu": "0,932 ± 0,005", "fark": "−0,001"},
    "et": {"tumu": "0,931 ± 0,006", "fark": "−0,000"},
}
BAGIMSIZLIK = {"satir": 7057, "oran": 0.798, "kaynak": "reports/test_bagimsizligi_denetimi.md"}


class KayitHatasi(ValueError):
    pass


def _kontrol(kosul, mesaj):
    if not kosul:
        raise KayitHatasi(mesaj)


def _sayi(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return None if isinstance(x, float) and not math.isfinite(x) else x
    return None


def _temizle(obj):
    if isinstance(obj, dict):
        return {str(k): _temizle(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_temizle(v) for v in obj]
    if isinstance(obj, float):
        return _sayi(obj)
    return obj


def _json_oku(yol: Path, dosyalar: list, zorunlu=True):
    goreli = yol.relative_to(KOK).as_posix() if yol.is_relative_to(KOK) else str(yol)
    if not yol.is_file():
        dosyalar.append({"yol": goreli, "durum": "yok"})
        return None
    try:
        veri = json.loads(yol.read_bytes())
    except Exception as hata:
        dosyalar.append({"yol": goreli, "durum": "hatalı", "hata": str(hata)[:200]})
        return None
    dosyalar.append({"yol": goreli, "durum": "var"})
    return veri


def _sha256(yol: Path):
    if not yol.is_file():
        return None
    h = hashlib.sha256()
    with yol.open("rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def _ort_ss(r: dict, metrik: str, ek: str = ""):
    ort = _sayi((r.get("mean" + ek) or {}).get(metrik))
    ss = _sayi((r.get("std" + ek) or {}).get(metrik))
    katlar = r.get("per_fold" + ek) or []
    if ss is None and len(katlar) == 5:
        degerler = [k.get(metrik) for k in katlar]
        if all(_sayi(v) is not None for v in degerler):
            ss = stdev(degerler)
            if ort is None:
                ort = mean(degerler)
    return {"ort": ort, "ss": ss}


def _secim(r: dict):
    fs = (r.get("params") or {}).get("feature_selection") or {}
    yontem = fs.get("method")
    if not yontem:
        return {"yontem": None, "girdi": None, "sutun": None, "sutunlar": None, "girdiler": None}
    kisa = "Tümü" if yontem == "none" else "L1" if yontem.startswith("L1") else "MI" if "mutual" in yontem else yontem
    sutunlar = fs.get("selected_columns")
    temiz = [s.split("__", 1)[1] if "__" in s else s for s in sutunlar] if sutunlar else None
    girdiler = fs.get("represented_features")
    return {"yontem": kisa, "girdi": len(girdiler) if girdiler else (12 if kisa == "Tümü" else None),
            "sutun": len(sutunlar) if sutunlar else None, "sutunlar": temiz, "girdiler": girdiler}


def _altgrup(g: dict | None):
    if not g:
        return None
    c = g.get("counts") or {}
    m = g.get("mean") or {}
    return {"satir": g.get("rows"), "pozitif": g.get("positives"), "pozitif_orani": _sayi(g.get("positive_rate")),
            **{k: _sayi(m.get(k)) for k in OLCUTLER}, **{k: c.get(k) for k in ("tn", "fp", "fn", "tp")}}


def _model_kaydi(kod: str, r: dict, onem: dict | None):
    ad, uye, tur = MODELLER[kod]
    secim = _secim(r)
    params = {k: v for k, v in (r.get("params") or {}).items() if k != "feature_selection"}
    on = r.get("preprocessing")
    if isinstance(on, dict):
        on = ", ".join(f"{k}: {v}" for k, v in on.items())
    katlar = []
    pf, pfs = r.get("per_fold") or [], r.get("per_fold_selected_threshold") or []
    for i in range(max(len(pf), len(pfs))):
        a = pf[i] if i < len(pf) else {}
        b = pfs[i] if i < len(pfs) else {}
        katlar.append({"kat": b.get("katman", a.get("katman", i)), "pr_auc": _sayi(a.get("pr_auc", b.get("pr_auc"))),
                       "f1": _sayi(b.get("f1")), "recall": _sayi(b.get("recall")),
                       "precision": _sayi(b.get("precision")), "esik": _sayi(b.get("threshold", b.get("esik")))})
    varyant = None
    if r.get("variants"):
        varyant = {ad_: _ort_ss(v, "pr_auc") for ad_, v in r["variants"].items() if ad_ in ("tumu", "mi")}
    egitim_ap = _sayi(r.get("mean_train_ap"))
    ap = _ort_ss(r, "pr_auc")
    return {
        "id": kod, "ad": ad, "uye": uye, "tur": tur, "sinif": r.get("model"),
        "secim": secim["yontem"], "girdi": secim["girdi"], "sutun": secim["sutun"],
        "esik": _sayi(r.get("threshold")), "esik_kurali": r.get("threshold_rule"),
        "pr_auc": ap,
        **{m: _ort_ss(r, m, "_selected_threshold") for m in ("f1", "recall", "precision")},
        "katlar": katlar, "ayarlar": _temizle(params), "on_isleme": on,
        "sure": _sayi(r.get("mean_fit_seconds")), "egitim_ap": egitim_ap,
        "asiri_uyum": (egitim_ap - ap["ort"]) if egitim_ap is not None and ap["ort"] is not None else None,
        "hata": r.get("counts_selected"),
        "altgrup": {g: _altgrup((r.get("subgroups") or {}).get(g)) for g in ("gorulmus", "gorulmemis")},
        "varyant": varyant, "onem": onem,
    }


def _onem(analiz: dict | None, kod: str):
    if not analiz or kod not in (analiz.get("importance") or {}):
        return None
    bloklar = analiz.get("blocks") or {}
    tek, birlesik = [], []
    for ad, v in analiz["importance"][kod].items():
        satir = {"ad": ad, "ort": _sayi(v.get("mean")), "ss": _sayi(v.get("std")),
                 "girdiler": bloklar.get(ad, [ad])}
        (tek if len(satir["girdiler"]) == 1 else birlesik).append(satir)
    tek.sort(key=lambda s: -(s["ort"] or 0))
    birlesik.sort(key=lambda s: -(s["ort"] or 0))
    return {"tek": tek, "birlesik": birlesik, "olcut": analiz.get("metric"), "tekrar": analiz.get("repeats")}


def _l1_oku(kok: Path, kayitlar: dict):
    try:
        hucreler = json.loads((kok / "notebooks" / ECE_NOTEBOOK).read_bytes())["cells"]
        kayit = next(c["metadata"]["cybercloud_l1"] for h in hucreler for c in h.get("outputs", [])
                     if "cybercloud_l1" in c.get("metadata", {}))
        _kontrol(kayit["ayrim"] == BEKLENEN_AYRIM and set(kayit["modeller"]) == UYE_MODELLERI["ecenur"], "L1 kaydı farklı.")
        sonuc = {}
        for k, v in kayit["modeller"].items():
            (tum, tum_ss), (l1, l1_ss) = v["tumu"], v["l1"]
            _kontrol(_yakin(l1, kayitlar[k]["mean"]["pr_auc"]) and _yakin(l1_ss, kayitlar[k]["std"]["pr_auc"]), "L1 kaydı farklı.")
            fark = l1 - tum
            sonuc[k] = {"tumu": f"{tum:.4f} ± {tum_ss:.4f}".replace(".", ","),
                        "fark": ("+" if fark >= 0 else "−") + f"{abs(fark):.4f}".replace(".", ",")}
        return sonuc
    except Exception:
        return None


def _ozet_izi(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def karar_izi(kayitlar: dict) -> str:
    alanlar = ("model", "features", "preprocessing", "params", "selection_rule", "threshold_rule",
               "threshold", "split_sha256", "selected_variant")
    return _ozet_izi({k: {a: v.get(a) for a in alanlar} for k, v in kayitlar.items()})


def _sabit_mi(kayitlar: dict):
    return {u: None if any(not kayitlar.get(k) for k in kodlar) else
            karar_izi({k: kayitlar[k] for k in kodlar}) == KARAR_IZI[u] for u, kodlar in UYE_MODELLERI.items()}


def _src_dogrula():
    try:
        if str(KOK) not in sys.path:
            sys.path.insert(0, str(KOK))
        from src.compare_cv import _check_variant, load_results
        from src.evaluate import SPLITS_PATH
        from src.team_selection import ECE, SELECTION, TIMING, team_result, verify_saved
    except Exception as hata:
        return {"durum": "atlandi", "mesaj": f"Kontrol kodları yüklenemedi: {hata}"}
    try:
        zamanlama = json.loads(TIMING.read_bytes())
        kukla, _ = load_results(KOK / "results" / "cv", SPLITS_PATH)
        ekip = team_result(KOK / "results" / "cv", zamanlama)
        for k in ECE:
            _check_variant(json.loads((KOK / "results" / "cv" / f"{k}.json").read_bytes()), kukla["per_fold"])
        kayitli = json.loads(SELECTION.read_bytes())
        verify_saved(kayitli, zamanlama)
        _kontrol(ekip == kayitli, "Hesaplanan ekip seçimi kayıtlı seçimden farklı.")
        return {"durum": "tamam", "mesaj": "Sekiz kayıt ve ekip seçimi ortak kontrol kodlarından geçti."}
    except Exception as hata:
        return {"durum": "hata", "mesaj": str(hata)[:300]}


KOD_ADLARI = {k: k for k in MODELLER}
KOD_ADLARI.update({
    "logistic regression": "lr", "lojistik regresyon": "lr", "gaussiannb": "nb", "random forest": "rf",
    "extra trees": "et", "decision tree": "dt", "karar ağacı": "dt", "k-nn": "knn",
    "histgradientboosting": "hgb", "adaboost": "adaboost", "logisticregression": "lr",
    "randomforestclassifier": "rf", "extratreesclassifier": "et", "decisiontreeclassifier": "dt",
    "kneighborsclassifier": "knn", "histgradientboostingclassifier": "hgb", "adaboostclassifier": "adaboost",
    "kukla": "kukla", "dummy": "kukla", "dummyclassifier": "kukla",
})


def _kod_bul(ad: str):
    ad = ad.strip().lower()
    for etiket in sorted(KOD_ADLARI, key=len, reverse=True):
        if ad == etiket or ad.startswith((etiket + " ", etiket + "(")):
            return KOD_ADLARI[etiket]
    raise KayitHatasi(f"Tanınmayan model adı: {ad}")


def _sayi_mi(x):
    return type(x) in (int, float) and math.isfinite(x)


def _yakin(a, b, tol=1e-9):
    return _sayi_mi(a) and _sayi_mi(b) and abs(a - b) <= tol


def _ayni(a, b):
    return a is b if a is None or b is None else _yakin(a, b)


def _gecersiz_sayi(x):
    raise KayitHatasi(f"geçersiz JSON sayısı: {x}")


def _supheli_sayisi(satir, oran, ad):
    if satir == 0:
        _kontrol(oran is None, f"{ad}: boş grubun şüpheli oranı null olmalı.")
        return 0
    _kontrol(_sayi_mi(oran) and 0 <= oran <= 1, f"{ad}: şüpheli oranı geçersiz.")
    _kontrol(abs(oran * satir - round(oran * satir)) <= 1e-8, f"{ad}: şüpheli oranı satır sayısıyla uyuşmuyor.")
    return round(oran * satir)


def _yapilandirma_kontrol(uye, ayar, modeller, kayit):
    son = {k: f"{k.upper()} + L1 seçimi" if uye == "ecenur" else r["selected_variant"] for k, r in kayit.items()}
    _kontrol(ayar.get("son_modeller") == son, f"{uye}: model seçimi farklı.")
    adlar = set(son.values()) | {"Kukla model (Dummy)"} if uye == "ecenur" else set(son) | {"kukla"}
    _kontrol(set(modeller) == adlar, f"{uye}: sonuç adları farklı.")
    girdiler = [c for c in OZNITELIKLER_14 if c not in SUREC_KIMLIKLERI]
    _kontrol(ayar.get("girdiler") == girdiler, f"{uye}: özellik listesi farklı.")
    boru, ayarlar, esikler = (ayar.get(a) for a in ("pipeline", "ayarlar", "esikler"))
    _kontrol(isinstance(boru, dict) and set(boru) == set(kayit) | {"kukla"}, f"{uye}: pipeline listesi farklı.")
    _kontrol(_ozet_izi({k: _ozet_izi(v) for k, v in boru.items()}) == KURULUM_IZI[uye],
             f"{uye}: model kurulumu veya ön işleme değişmiş.")
    _kontrol(_ozet_izi(ayarlar) == _ozet_izi({k: r["params"] for k, r in kayit.items()}), f"{uye}: model ayarları farklı.")
    adaylar = {ad for ad in modeller if _kod_bul(ad) != "kukla"}
    _kontrol(isinstance(esikler, dict) and set(esikler) == adaylar, f"{uye}: yapılandırmadaki eşik listesi farklı.")
    _kontrol(all(_yakin(esikler[ad], kayit[_kod_bul(ad)]["threshold"]) for ad in adaylar),
             f"{uye}: yapılandırmadaki eşik farklı.")


def _model_kontrol(ad, k, r, gruplar, kayit):
    _kontrol(_yakin(r["esik"], 0.5 if k == "kukla" else kayit[k]["threshold"]), f"{ad}: test eşiği farklı.")
    _kontrol(_sayi_mi(r["egitim_suresi_sn"]) and r["egitim_suresi_sn"] >= 0, f"{ad}: eğitim süresi geçersiz.")
    for g, (satir, supheli) in gruplar.items():
        for m in METRIKLER:
            tanimsiz = satir == 0 or (m == "pr_auc" and supheli in (0, satir))
            deger = r[g][m]
            _kontrol(deger is None if tanimsiz else _sayi_mi(deger) and 0 <= deger <= 1, f"{ad}: {g} / {m} geçersiz.")
            if k == "kukla" and not tanimsiz:
                hedef = {"pr_auc": supheli / satir, "accuracy": 1 - supheli / satir}.get(m, 0)
                _kontrol(_yakin(deger, hedef), f"Kukla model: {g} / {m} beklenenden farklı.")
    mat = r["karisiklik_matrisi"]
    _kontrol(isinstance(mat, list) and len(mat) == 2 and all(isinstance(x, list) and len(x) == 2 for x in mat)
             and all(type(x) is int and x >= 0 for y in mat for x in y), f"{ad}: matris geçersiz.")
    (tn, fp), (fn, tp) = mat
    satir, supheli = gruplar["tum"]
    _kontrol(tp + fn == supheli and tn + fp == satir - supheli, f"{ad}: matristeki sınıf sayıları farklı.")
    for m, pay, payda in (("f1", 2 * tp, 2 * tp + fp + fn), ("precision", tp, tp + fp), ("recall", tp, tp + fn),
                          ("accuracy", tn + tp, satir)):
        _kontrol(_yakin(r["tum"][m], pay / payda if payda else 0), f"{ad}: matris ile {m} uyuşmuyor.")


def test_oku(klasor: Path, kayitlar: dict):
    durum = {"durum": "bekliyor", "dosyalar": {}, "eksik": [], "hata": None, "kontroller": [],
             "ozet": None, "sonuc": None}
    yollar = {u: klasor / f"{u}.json" for u in UYE_MODELLERI}
    for uye, yol in yollar.items():
        durum["dosyalar"][uye] = {"yol": f"results/test/{yol.name}", "var": yol.is_file(), "tarih": None}
    durum["eksik"] = [f"results/test/{y.name}" for y in yollar.values() if not y.is_file()]
    if durum["eksik"]:
        return durum

    @contextmanager
    def adim(ad):
        satir = {"ad": ad, "tamam": False}
        durum["kontroller"].append(satir)
        yield
        satir["tamam"] = True

    sonuc, izler, grup_bilgisi, n = {}, [], [], None
    try:
        for uye, yol in yollar.items():
            etiket = uye.capitalize()
            with adim(f"{etiket}: dosya okundu"):
                try:
                    dosya = json.loads(yol.read_bytes(), parse_constant=_gecersiz_sayi)
                except Exception as hata:
                    raise KayitHatasi(f"{yol.name} okunamadı: {hata}")
                durum["dosyalar"][uye]["tarih"] = dosya.get("tarih")
                ayar, modeller = dosya["yapilandirma"], dosya["modeller"]
            with adim(f"{etiket}: ÇD kararları sabitlenen hâliyle aynı"):
                _kontrol(all(kayitlar.get(k) for k in UYE_MODELLERI[uye]), f"{uye}: ÇD kayıtları eksik.")
                kayit = {k: kayitlar[k] for k in UYE_MODELLERI[uye]}
                _kontrol(karar_izi(kayit) == KARAR_IZI[uye], f"{uye}: ÇD kararları değişmiş.")
            with adim(f"{etiket}: veri ayrımı ve veri izi"):
                _kontrol(ayar["ayrim_sha256"] == BEKLENEN_AYRIM, f"{uye}: veri ayrımı farklı.")
                iz = ayar["veri_sha256"]
                _kontrol(isinstance(iz, str) and re.fullmatch(r"[0-9a-f]{64}", iz), f"{uye}: veri izi geçersiz.")
                izler.append(iz)
            with adim(f"{etiket}: satır ve şüpheli sayıları"):
                n = dosya["test_satir"]
                _kontrol(type(n) is int and n == TEST_SATIR, f"{uye}: test satır sayısı farklı.")
                gruplar = {"tum": (n, _supheli_sayisi(n, dosya["test_pozitif_orani"], uye))}
                for g in ("gorulmus", "gorulmemis"):
                    satir = dosya[f"{g}_satir"]
                    _kontrol(type(satir) is int and 0 <= satir <= n, f"{uye}: {g} satır sayısı geçersiz.")
                    gruplar[g] = satir, _supheli_sayisi(satir, dosya[f"{g}_pozitif_orani"], f"{uye} / {g}")
                _kontrol(all(gruplar["gorulmus"][i] + gruplar["gorulmemis"][i] == gruplar["tum"][i] for i in (0, 1))
                         and _yakin(dosya["gorulmus_orani"], gruplar["gorulmus"][0] / n), f"{uye}: alt grup toplamları tutmuyor.")
                grup_bilgisi.append(gruplar)
            with adim(f"{etiket}: model listesi, ayarlar ve eşikler"):
                _kontrol(sorted(map(_kod_bul, modeller)) == sorted(UYE_MODELLERI[uye] | {"kukla"}), f"{uye}: model listesi farklı.")
                _yapilandirma_kontrol(uye, ayar, modeller, kayit)
            with adim(f"{etiket}: ölçütler ve karışıklık matrisleri"):
                for ad, r in modeller.items():
                    k = _kod_bul(ad)
                    _model_kontrol(ad, k, r, gruplar, kayit)
                    if k == "kukla" and k in sonuc:
                        _kontrol(all(_ayni(r[g][m], sonuc[k][g][m]) for g in gruplar for m in METRIKLER),
                                 "Kukla model sonuçları uyuşmuyor.")
                    else:
                        sonuc[k] = r
        with adim("İki dosyada aynı veri izi ve alt grup sayıları"):
            _kontrol(izler[0] == izler[1] and grup_bilgisi[0] == grup_bilgisi[1],
                     "Üyelerin veri izleri veya alt grup sayıları farklı.")
    except KayitHatasi as hata:
        durum.update(durum="gecersiz", hata=str(hata))
        return durum
    except Exception as hata:
        durum.update(durum="gecersiz", hata=f"Dosya yapısı beklenenden farklı: {type(hata).__name__}: {hata}")
        return durum

    oran = lambda g: grup_bilgisi[0][g][1] / grup_bilgisi[0][g][0] if grup_bilgisi[0][g][0] else None
    durum["durum"] = "gecerli"
    durum["ozet"] = {"satir": n, "pozitif_orani": oran("tum"), "gorulmus_orani": grup_bilgisi[0]["gorulmus"][0] / n,
                     **{f"{g}_satir": grup_bilgisi[0][g][0] for g in ("gorulmus", "gorulmemis")},
                     **{f"{g}_pozitif_orani": oran(g) for g in ("gorulmus", "gorulmemis")}}
    durum["sonuc"] = {k: {"esik": r["esik"], "sure": r["egitim_suresi_sn"],
                          **{g: {m: r[g][m] for m in OLCUTLER} for g in ("tum", "gorulmus", "gorulmemis")},
                          "matris": r["karisiklik_matrisi"]} for k, r in sonuc.items()}
    return durum


def yukle(kok: Path = KOK, src_kontrol: bool = True) -> dict:
    sonuclar = kok / "results"
    dosyalar, uyarilar = [], []
    denetim = _json_oku(sonuclar / "data_audit.json", dosyalar)
    kukla_r = _json_oku(sonuclar / "cv" / "baseline_dummy.json", dosyalar)
    kayitlar = {k: _json_oku(sonuclar / "cv" / f"{k}.json", dosyalar) for k in MODELLER}
    secim = _json_oku(sonuclar / "team_cv_selection.json", dosyalar)
    zaman = _json_oku(sonuclar / "rf_et_timing.json", dosyalar)
    analiz = _json_oku(sonuclar / "ramazan_cv_analysis.json", dosyalar)

    ayrim_izi = _sha256(sonuclar / "group_splits.parquet")
    dosyalar.append({"yol": "results/group_splits.parquet", "durum": "var" if ayrim_izi else "yok"})
    if ayrim_izi and ayrim_izi != BEKLENEN_AYRIM:
        uyarilar.append("Ortak ayrım dosyasının SHA-256 özeti beklenenden farklı.")
    for k, r in kayitlar.items():
        if r and r.get("split_sha256") not in (None, BEKLENEN_AYRIM):
            uyarilar.append(f"{k}.json farklı bir veri ayrımıyla üretilmiş.")

    modeller = [_model_kaydi(k, r, _onem(analiz, k)) for k, r in kayitlar.items() if r]
    eksik_modeller = [MODELLER[k][0] for k, r in kayitlar.items() if not r]

    kukla = None
    if kukla_r:
        kukla = {"id": "kukla", "ad": "Kukla model", "uye": "Ortak", "sinif": kukla_r.get("model"),
                 "esik": _sayi(kukla_r.get("threshold")),
                 **{m: _ort_ss(kukla_r, m) for m in OLCUTLER},
                 "katlar": [{"kat": f.get("katman"), **{m: _sayi(f.get(m)) for m in OLCUTLER}}
                            for f in kukla_r.get("per_fold", [])]}

    egitim = egitim_sus = None
    if kukla_r and len(kukla_r.get("per_fold", [])) == 5:
        egitim = sum(f["val_satir"] for f in kukla_r["per_fold"])
        egitim_sus = sum(round(f["val_satir"] * f["val_pozitif_orani"]) for f in kukla_r["per_fold"])

    veri = None
    if denetim:
        ham_dosyalar = denetim.get("files") or {}
        tekil = denetim.get("main_rows")
        veri = {
            "ham_kayit": denetim.get("raw_rows"), "ham_supheli": denetim.get("raw_sus"),
            "ham_evil": sum(v.get("evil", 0) for v in ham_dosyalar.values()) if ham_dosyalar else None,
            "sunucu": sum(v.get("hosts", 0) for v in ham_dosyalar.values()) if ham_dosyalar else None,
            "ham_dosyalar": ham_dosyalar,
            "tekil_kayit": tekil, "tekil_supheli": denetim.get("main_sus"),
            "grup": denetim.get("feature_groups"), "cakisan_grup": denetim.get("conflicting_groups"),
            "cakisan_satir": denetim.get("rows_in_conflicting_groups"),
            "egitim_kayit": egitim, "egitim_supheli": egitim_sus,
            "test_kayit": (tekil - egitim) if tekil is not None and egitim is not None else None,
            "eksik_hucre": denetim.get("missing_cells"),
            "evil_sus_olmadan": denetim.get("evil_without_sus"),
        }
    else:
        uyarilar.append("results/data_audit.json bulunamadı; veri özetleri gösterilemiyor.")

    gorulme = None
    ornek = next((m for m in modeller if m["altgrup"]["gorulmus"]), None)
    if ornek:
        g, gm = ornek["altgrup"]["gorulmus"], ornek["altgrup"]["gorulmemis"]
        toplam = (g["satir"] or 0) + (gm["satir"] or 0)
        gorulme = {"gorulmus": g["satir"], "gorulmemis": gm["satir"], "toplam": toplam,
                   "gorulmus_supheli_orani": g["pozitif_orani"], "gorulmemis_supheli_orani": gm["pozitif_orani"]}

    ekip = None
    if secim:
        ekip = {"secilen": (secim.get("team") or {}).get("selected_model"),
                "adimlar": (secim.get("team") or {}).get("steps", []),
                "bireysel": {u: {"secilen": v.get("selected_model"), "adimlar": v.get("steps", [])}
                             for u, v in (secim.get("individual") or {}).items()},
                "protokol": secim.get("protocol"),
                "dogrulama": _src_dogrula() if src_kontrol else {"durum": "atlandi", "mesaj": "Kontrol kapalı."}}

    zamanlama = None
    if zaman:
        ortam = zaman.get("environment") or {}
        zamanlama = {"makine": ortam.get("machine"),
                     **{k: {"ort": _sayi(v.get("mean_fit_seconds")), "ss": _sayi(v.get("std_fit_seconds"))}
                        for k, v in (zaman.get("models") or {}).items()}}

    l1 = next((m for m in (kayitlar.get("et"), kayitlar.get("lr")) if m), None)
    mi = next((m for m in (kayitlar.get("dt"), kayitlar.get("knn"), kayitlar.get("adaboost")) if m), None)
    tum = next((r for r in (kayitlar.get("hgb"),) if r and _secim(r)["yontem"] == "Tümü"), None)
    s_l1, s_mi = (_secim(l1) if l1 else None), (_secim(mi) if mi else None)
    model_girdileri = [c for c in OZNITELIKLER_14 if c not in SUREC_KIMLIKLERI]

    def sayilar(s):
        if not s or not s["sutunlar"]:
            return None
        out = {c: 0 for c in model_girdileri}
        for sutun in s["sutunlar"]:
            ad = sutun if sutun in IKILI else sutun.split("_")[0]
            if ad in out:
                out[ad] += 1
        return out

    l1_tablo = _l1_oku(kok, kayitlar)
    ozellik = {
        "on14": OZNITELIKLER_14, "surec": SUREC_KIMLIKLERI, "girdiler": model_girdileri,
        "sayisal": SAYISAL, "ikili": IKILI,
        "kategorik": [c for c in model_girdileri if c not in SAYISAL + IKILI],
        "tumu_sutun": _secim(tum)["sutun"] if tum else None,
        "l1": None if not s_l1 else {"sutun": s_l1["sutun"], "girdi": s_l1["girdi"],
                                     "disarida": sorted(set(model_girdileri) - set(s_l1["girdiler"] or model_girdileri)),
                                     "sayilar": sayilar(s_l1),
                                     "C": ((l1.get("params") or {}).get("feature_selection") or {}).get("C")},
        "mi": None if not s_mi else {"sutun": s_mi["sutun"], "girdi": s_mi["girdi"],
                                     "disarida": sorted(set(model_girdileri) - set(s_mi["girdiler"] or model_girdileri)),
                                     "sayilar": sayilar(s_mi),
                                     "k": ((mi.get("params") or {}).get("feature_selection") or {}).get("k")},
        "ortak_sutun": len(set(s_l1["sutunlar"]) & set(s_mi["sutunlar"])) if s_l1 and s_mi and s_l1["sutunlar"] and s_mi["sutunlar"] else None,
        "ece_tumu": l1_tablo or ECE_TUMU_YEDEK, "ece_tumu_tam": bool(l1_tablo),
        "ece_tumu_kaynak": f"{ECE_NOTEBOOK}, §7.2",
        "onem_kaynak": "results/ramazan_cv_analysis.json" if analiz else None,
    }

    sabit = _sabit_mi(kayitlar)
    for u, ayni in sabit.items():
        if ayni is False:
            uyarilar.append(f"{u.capitalize()}: ÇD kayıtları sabitlenen model kararlarından farklı.")
    test = test_oku(sonuclar / "test", kayitlar)
    if eksik_modeller:
        uyarilar.append("Eksik ÇD kayıtları: " + ", ".join(eksik_modeller))

    return _temizle({
        "mod": "gercek", "olusturma": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "dosyalar": dosyalar, "uyarilar": uyarilar, "veri": veri, "gorulme": gorulme,
        "modeller": modeller, "kukla": kukla, "ekip": ekip, "zamanlama": zamanlama,
        "ozellik": ozellik, "test": test, "sabit": sabit, "bagimsizlik": BAGIMSIZLIK,
        "ayrim": {"izi": ayrim_izi, "beklenen": BEKLENEN_AYRIM, "kat": 5},
    })


if __name__ == "__main__":
    print(json.dumps(yukle(), ensure_ascii=False, indent=1)[:4000])
