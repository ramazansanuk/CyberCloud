from __future__ import annotations

import base64
import binascii
import gzip
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

KOK = Path(__file__).resolve().parents[1]
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.adaboost import BalancedAdaBoostClassifier
from src.features import (
    BINARY_FEATURES, DEFAULT_MOUNT_NS, MIN_FREQUENCY, MODEL_FEATURES, ONEHOT_FEATURES, OS_PIDS, stack_depth,
)
from src.knn import RepeatedQueryKNN
from src.selection import make_ramazan_features
from src.team_selection import fingerprint

import veri

MODEL_DOSYASI = Path(__file__).resolve().parent / "model" / "cybercloud.joblib"
CV = KOK / "results" / "cv"
TOHUM = 42
EN_COK_SATIR = 300_000
EN_COK_BOYUT = 150_000_000
EN_COK_LISTE = 1200

SAYISAL = ["processId", "parentProcessId", "userId", "mountNamespace", "argsNum", "returnValue"]
OLAY_ALANLARI = ["userId", "mountNamespace", "processName", "eventId", "argsNum", "returnValue", "stackDepth",
                 "isOSProcess", "isOSParent"]
GRUPLAR = {
    "Kullanıcı hesabı": ["userId", "isSystemUser"],
    "Süreç adı": ["processName"],
    "Olay türü": ["eventId"],
    "Dönüş değeri": ["returnValue", "returnSign"],
    "Argüman sayısı": ["argsNum"],
    "Çağrı derinliği": ["stackDepth"],
    "Çalışma alanı": ["mountNamespace", "isDefaultMount"],
    "Üst süreç": ["isOSParent"],
    "Süreç kimliği": ["isOSProcess"],
}


class KullaniciHatasi(ValueError):
    pass


def isaretli_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _ece(model, C, yogun=False):
    on_isleme = ColumnTransformer([
        ("kategorik", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQUENCY),
         list(ONEHOT_FEATURES)),
        ("returnValue", Pipeline([("log", FunctionTransformer(isaretli_log, feature_names_out="one-to-one")),
                                  ("olcek", StandardScaler())]), ["returnValue"]),
        ("stackDepth", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                 ("olcek", StandardScaler())]), ["stackDepth"]),
        ("argsNum", StandardScaler(), ["argsNum"]),
        ("ikili", "passthrough", list(BINARY_FEATURES)),
    ], sparse_threshold=0 if yogun else 0.3)
    secici = SelectFromModel(LogisticRegression(C=C, l1_ratio=1, solver="liblinear", class_weight="balanced",
                                                max_iter=2000, random_state=TOHUM), threshold=1e-5)
    return Pipeline([("on_isleme", on_isleme), ("secim", secici), ("model", model)])


def _ramazan(kayit, *adimlar):
    surum = kayit["selected_variant"]
    k = kayit["params"]["feature_selection"].get("k") if surum == "mi" else None
    boru = Pipeline([("hazirlik", make_ramazan_features(k=k)), *adimlar])
    return boru.set_params(**kayit["variants"][surum]["grid_params"])


def _ozet(x):
    if isinstance(x, BaseEstimator):
        return {"sinif": _ozet(type(x)), "ayarlar": _ozet(x.get_params(deep=False))}
    if isinstance(x, (tuple, list)):
        return [_ozet(i) for i in x]
    if isinstance(x, dict):
        return {k: _ozet(v) for k, v in x.items()}
    if callable(x):
        if x.__name__ == "isaretli_log":
            return "__main__.isaretli_log"
        return f"{getattr(x, '__module__', type(x).__module__)}.{x.__name__}"
    if isinstance(x, float) and np.isnan(x):
        return {"eksik_deger": "NaN"}
    return x


def kur():
    from scipy.sparse import csr_matrix

    kayit = {k: json.loads((CV / f"{k}.json").read_text(encoding="utf-8")) for k in veri.MODELLER}
    p = {k: {a: v for a, v in kayit[k]["params"].items() if a != "feature_selection"} for k in kayit}
    C = {k: kayit[k]["params"]["feature_selection"].get("C") for k in kayit}
    orman = {"class_weight": "balanced", "random_state": TOHUM, "n_jobs": -1}
    modeller = {
        "lr": _ece(LogisticRegression(**p["lr"]), C["lr"]),
        "nb": _ece(GaussianNB(**p["nb"]), C["nb"], yogun=True),
        "rf": _ece(RandomForestClassifier(**{**p["rf"], **orman}), C["rf"]),
        "et": _ece(ExtraTreesClassifier(**{**p["et"], **orman}), C["et"]),
        "dt": _ramazan(kayit["dt"], ("agac", DecisionTreeClassifier(criterion="gini", class_weight="balanced",
                                                                   random_state=TOHUM))),
        "knn": _ramazan(kayit["knn"], ("knn", RepeatedQueryKNN(algorithm="kd_tree", metric="euclidean", n_jobs=1))),
        "hgb": _ramazan(kayit["hgb"], ("hgb", HistGradientBoostingClassifier(
            loss="log_loss", class_weight="balanced", categorical_features=None, early_stopping=False,
            random_state=TOHUM))),
        "adaboost": _ramazan(kayit["adaboost"], ("seyrek", FunctionTransformer(csr_matrix)),
                             ("ada", BalancedAdaBoostClassifier(
                                 estimator=DecisionTreeClassifier(max_depth=1, random_state=TOHUM),
                                 random_state=TOHUM))),
    }
    kukla = DummyClassifier(strategy="most_frequent")
    for uye, kodlar in veri.UYE_MODELLERI.items():
        iz = fingerprint({k: fingerprint(_ozet(m)) for k, m in {"kukla": kukla, **{k: modeller[k] for k in kodlar}}.items()})
        if iz != veri.KURULUM_IZI[uye]:
            raise KullaniciHatasi("Model ayarları projede sabitlenen ayarlardan farklı. Modeller hazırlanmadı.")
    return modeller, {k: float(r["threshold"]) for k, r in kayit.items()}, kayit


def _secilen_sutunlar(kod, model):
    if "hazirlik" in model.named_steps:
        return list(model.named_steps["hazirlik"].get_feature_names_out())
    adlar = model.named_steps["on_isleme"].get_feature_names_out()
    return [a.split("__", 1)[1] for a in adlar[model.named_steps["secim"].get_support()]]


def hazirla(yol: Path = MODEL_DOSYASI) -> dict:
    from src.data import load_main
    from src.evaluate import attach_splits, load_verified_splits

    modeller, esikler, kayit = kur()
    try:
        ana = load_main()
    except FileNotFoundError:
        raise KullaniciHatasi("Eğitim verisi bulunamadı (data/processed/main.parquet).") from None
    try:
        ana = attach_splits(ana, load_verified_splits(ana))
    except ValueError:
        raise KullaniciHatasi("Bilgisayarındaki veri projenin ortak ayrımıyla eşleşmiyor. Modeller hazırlanmadı.") from None
    egitim = ana[ana["set"] == "train"].reset_index(drop=True)
    X, y = egitim[MODEL_FEATURES], egitim["sus"].to_numpy()
    for kod, model in modeller.items():
        model.fit(X, y)
        beklenen = kayit[kod]["params"]["feature_selection"].get("selected_columns")
        if beklenen and _secilen_sutunlar(kod, model) != beklenen:
            raise KullaniciHatasi(f"{veri.MODELLER[kod][0]} kayıttakinden farklı sütunlar seçti. Modeller kaydedilmedi.")
    for kod in ("rf", "et"):
        modeller[kod].set_params(model__n_jobs=1)

    if "eventName" not in egitim:
        egitim["eventName"] = "olay " + egitim["eventId"].astype(str)
    say = lambda s: [[k.item() if hasattr(k, "item") else k, int(n)] for k, n in egitim[s].value_counts().items()]
    ornek = pd.concat([g.sample(min(len(g), n), random_state=TOHUM) for (_, g), n in
                       zip(egitim.groupby("sus"), (450, 50))]).sample(frac=1, random_state=TOHUM)
    bilgi = {
        "secilen": json.loads((KOK / "results" / "team_cv_selection.json").read_text(encoding="utf-8"))["team"]["selected_model"],
        "esikler": esikler, "sklearn": sklearn.__version__, "egitim_satir": len(egitim),
        "olaylar": [[int(i), str(a), int(n)] for (i, a), n in egitim.groupby(["eventId", "eventName"]).size()
                    .sort_values(ascending=False).items()],
        "surecler": say("processName"), "kullanicilar": say("userId"), "alanlar": say("mountNamespace"),
        "birlesimler": sorted({f"{a}|{b}|{c}" for a, b, c in zip(egitim["processName"], egitim["eventId"], egitim["userId"])}),
    }
    paket = {"modeller": modeller, "bilgi": bilgi,
             "ornek": ornek[["processId", "parentProcessId", *OLAY_ALANLARI[:4], "eventName", *OLAY_ALANLARI[4:7]]]
             .reset_index(drop=True),
             "arka": X.sample(min(80, len(X)), random_state=TOHUM).reset_index(drop=True)}
    yol.parent.mkdir(parents=True, exist_ok=True)
    gecici = yol.with_suffix(".tmp")
    joblib.dump(paket, gecici, compress=("lzma", 4))
    gecici.replace(yol)
    return paket


def yukle(yol: Path = MODEL_DOSYASI) -> dict | None:
    if not yol.is_file():
        return None
    paket = joblib.load(yol)
    paket["birlesim"] = set(paket["bilgi"]["birlesimler"])
    paket["surec"] = {a for a, _ in paket["bilgi"]["surecler"]}
    return paket


def acilis_bilgisi(paket: dict) -> dict:
    return {k: v for k, v in paket["bilgi"].items() if k != "birlesimler"}


def _turet(df):
    df = df.copy()
    df["returnSign"] = np.sign(df["returnValue"]).astype("int8")
    df["isSystemUser"] = (df["userId"] < 1000).astype("int8")
    df["isDefaultMount"] = (df["mountNamespace"] == DEFAULT_MOUNT_NS).astype("int8")
    return df


def _puan(paket, kod, X):
    return paket["modeller"][kod].predict_proba(X[MODEL_FEATURES])[:, 1]


def _dosya_oku(ham: bytes, paket) -> tuple[pd.DataFrame, int, bool]:
    ilk = ham[:20000].split(b"\n", 1)[0]
    ayrac = max((b",", b";", b"\t"), key=ilk.count).decode()
    gerekli = {*SAYISAL, "processName", "eventId", "eventName", "stackAddresses", "stackDepth"}
    kucuk = {a.lower(): a for a in gerekli}
    try:
        df = pd.read_csv(io.BytesIO(ham), sep=ayrac, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                         encoding_errors="replace", nrows=EN_COK_SATIR + 1, on_bad_lines="skip",
                         usecols=lambda c: c.strip().lower() in kucuk)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
        raise KullaniciHatasi("Dosya okunamadı. Virgülle ayrılmış bir CSV dosyası seç.") from None
    df = df.rename(columns=lambda c: kucuk[c.strip().lower()])
    eksik = [a for a in (*SAYISAL, "processName") if a not in df]
    if "eventId" not in df and "eventName" not in df:
        eksik.append("eventId")
    if "stackDepth" not in df and "stackAddresses" not in df:
        eksik.append("stackAddresses")
    if eksik:
        raise KullaniciHatasi("Dosyada şu sütunlar eksik: " + ", ".join(eksik) + ". Örnek dosyayı indirip karşılaştırabilirsin.")
    if df.empty:
        raise KullaniciHatasi("Dosyada hiç olay yok.")
    kesildi = len(df) > EN_COK_SATIR
    df = df.iloc[:EN_COK_SATIR].copy()
    if "eventId" not in df:
        df["eventId"] = df["eventName"].map({a: str(i) for i, a, _ in paket["bilgi"]["olaylar"]})
    if "stackDepth" not in df:
        def derinlik(s):
            try:
                return int(stack_depth(pd.Series([s])).iloc[0])
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return np.nan
        df["stackDepth"] = df["stackAddresses"].map({s: derinlik(s) for s in df["stackAddresses"].unique()})
    sayilar = [*SAYISAL, "eventId", "stackDepth"]
    for s in sayilar:
        df[s] = pd.to_numeric(df[s], errors="coerce")
    df["processName"] = df["processName"].str.strip()
    gecerli = (df[sayilar].abs() < 2**62).all(axis=1) & (df["stackDepth"] >= 0) & (df["processName"] != "")
    atlanan = int((~gecerli).sum())
    df = df[gecerli]
    if df.empty:
        raise KullaniciHatasi("Dosyadaki hiçbir satır okunamadı. Sayı olması gereken sütunları kontrol et.")
    df[sayilar] = df[sayilar].astype("int64")
    return df, atlanan, kesildi


def _tara(df, paket, ad, atlanan=0, kesildi=False):
    bilgi = paket["bilgi"]
    adlar = {i: a for i, a, _ in bilgi["olaylar"]}
    df = df.copy()
    df["isOSProcess"] = df["processId"].isin(OS_PIDS).astype("int8")
    df["isOSParent"] = df["parentProcessId"].isin(OS_PIDS).astype("int8")
    gr = df.groupby(OLAY_ALANLARI, sort=False)
    liste = gr.size().rename("n").reset_index()
    if "eventName" in df:
        liste["eventName"] = gr["eventName"].first().to_numpy()
    else:
        liste["eventName"] = liste["eventId"].map(adlar)
    liste["eventName"] = liste["eventName"].replace("", np.nan).fillna("olay " + liste["eventId"].astype(str))
    X = _turet(liste)
    kod, esik = bilgi["secilen"], bilgi["esikler"][bilgi["secilen"]]
    liste["p"] = _puan(paket, kod, X)
    supheli = liste["p"] >= esik
    ozet = {"ad": ad, "toplam": int(liste["n"].sum()), "supheli": int(liste.loc[supheli, "n"].sum()),
            "farkli": len(liste), "atlanan": atlanan, "kesildi": kesildi,
            "yeni_surec": sorted(set(liste["processName"]) - paket["surec"])[:8]}
    if len(liste) > EN_COK_LISTE:
        ust = liste[supheli].nlargest(EN_COK_LISTE * 2 // 3, "p")
        kalan = liste.drop(ust.index)
        liste = pd.concat([ust, kalan.sample(EN_COK_LISTE - len(ust), random_state=TOHUM)])
    X = X.loc[liste.index]
    liste["oy"] = sum((_puan(paket, k, X) >= e).astype(int) for k, e in bilgi["esikler"].items())
    liste = liste.sort_values("p", ascending=False, kind="stable")
    liste["p"] = liste["p"].round(6)
    return {**ozet, "olaylar": json.loads(liste.to_json(orient="records", force_ascii=False))}


def ornek_tara(paket):
    return _tara(paket["ornek"], paket, "Örnek kayıt")


def dosya_tara(icerik: str, ad: str, paket):
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(icerik, validate=True))) as f:
            ham = f.read(EN_COK_BOYUT + 1)
    except (binascii.Error, OSError, EOFError):
        raise KullaniciHatasi("Dosya aktarılamadı. Tekrar dene.") from None
    if len(ham) > EN_COK_BOYUT:
        raise KullaniciHatasi("Dosya çok büyük. En fazla 150 MB yükleyebilirsin.")
    return _tara(*(lambda d, a, k: (d, paket, str(ad)[:120], a, k))(*_dosya_oku(ham, paket)))


def olay_incele(olay: dict, paket):
    try:
        satir = {a: str(olay["processName"]).strip()[:64] if a == "processName" else int(olay[a]) for a in OLAY_ALANLARI}
    except (KeyError, TypeError, ValueError):
        raise KullaniciHatasi("Bilgilerden biri eksik ya da sayı değil.") from None
    if not satir["processName"]:
        raise KullaniciHatasi("Süreç adı boş olamaz.")
    if satir["stackDepth"] < 0 or satir["argsNum"] < 0 or any(abs(v) > 2**62 for v in satir.values() if isinstance(v, int)):
        raise KullaniciHatasi("Sayılardan biri geçerli aralıkta değil.")
    satir["isOSProcess"], satir["isOSParent"] = int(bool(satir["isOSProcess"])), int(bool(satir["isOSParent"]))
    X = _turet(pd.DataFrame([satir]))[MODEL_FEATURES]
    bilgi, arka = paket["bilgi"], paket["arka"]
    puanlar = {k: round(float(_puan(paket, k, X)[0]), 6) for k in bilgi["esikler"]}
    kopyalar = pd.concat([pd.concat([X] * len(arka), ignore_index=True).assign(**{s: arka[s] for s in sutunlar})
                          for sutunlar in GRUPLAR.values()], ignore_index=True)
    ort = _puan(paket, bilgi["secilen"], kopyalar).reshape(len(GRUPLAR), len(arka)).mean(axis=1)
    etki = sorted(([a, round(puanlar[bilgi["secilen"]] - float(o), 4)] for a, o in zip(GRUPLAR, ort)), key=lambda e: -abs(e[1]))
    return {"puanlar": puanlar, "etkiler": etki,
            "yeni_surec": satir["processName"] not in paket["surec"],
            "yeni_birlesim": f"{satir['processName']}|{satir['eventId']}|{satir['userId']}" not in paket["birlesim"]}
