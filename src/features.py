"""Öznitelik tanımları ve türetilmiş 6 öznitelik (Proje Önerisi §3.1).

İki liste vardır:
- `FEATURES` (14): verinin tanımı. Tekilleştirme anahtarı ve grup numaraları (`feature_group`) bununla üretilir;
  katman dosyası buna bağlıdır, değiştirilmez.
- `MODEL_FEATURES` (12): ana model girdileri. Süreç numaraları (`processId`, `parentProcessId`) ana modele girmez
  (karar 12.12.2026); bu numaralar yalnızca `ablation_inputs(add=...)` ile denenebilir.
`META_COLUMNS` içindekiler (etiket, sunucu kimliği, zaman damgası, tekrar sayıları, `evil` vb.) hiçbir zaman model
girdisi değildir.
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET = "sus"

# Ham sütunlardan modele girenler (eventName, eventId ile birebir eşleştiği için girmez)
RAW_FEATURES = [
    "processId", "parentProcessId", "userId", "mountNamespace", "processName",
    "eventId", "argsNum", "returnValue",
]
DERIVED_FEATURES = [
    "stackDepth", "returnSign", "isOSProcess", "isOSParent", "isSystemUser", "isDefaultMount",
]
FEATURES = RAW_FEATURES + DERIVED_FEATURES  # 14 öznitelik: tekilleştirme ve grup anahtarı (değişmez)

# Karar (12.12.2026; Ece'nin önerisi, ekipçe kesinleşti): süreç numaraları ana modele GİRMEZ.
# Gerekçe: işletim sistemi bu numaraları (0, 1, 2 dışında) süreç açılırken sırayla/rastgele verir; olayın bir
# özelliği değil, o oturumdaki sürecin etiketidir. Anlamlı kısmı (0, 1, 2) isOSProcess / isOSParent ile modelde.
# Numaralar yalnızca ablation'da denenir. (Karar ön denemede doğdu; bkz. reports/test_bagimsizligi_denetimi.md.)
PROCESS_ID_FEATURES = ["processId", "parentProcessId"]
MODEL_FEATURES = [c for c in FEATURES if c not in PROCESS_ID_FEATURES]  # 12 ana model girdisi

# Bu listeler verinin türlerini anlatır; CATEGORICAL_FEATURES süreç numaralarını da içerir (betimleme için).
NUMERIC_FEATURES = ["argsNum", "returnValue", "stackDepth"]
CATEGORICAL_FEATURES = ["processId", "parentProcessId", "userId", "mountNamespace",
                        "processName", "eventId", "returnSign"]
BINARY_FEATURES = ["isOSProcess", "isOSParent", "isSystemUser", "isDefaultMount"]

# Yalnızca ablation için (ana modele girmez): süreç numaraları ve sunucu kimliği taşıyan sütunlar
ABLATION_ONLY = PROCESS_ID_FEATURES + ["hostName", "timestamp"]

# Hiçbir zaman model girdisi olmayan sütunlar
META_COLUMNS = [
    "row_id", "feature_group", "sus", "evil", "eventName", "hostName", "timestamp", "source_file",
    "n_events", "n_evil", "n_hosts", "n_source_files", "group_size", "label_conflict",
]

OS_PIDS = (0, 1, 2)
DEFAULT_MOUNT_NS = 4026531840


def stack_depth(stack_addresses: pd.Series) -> pd.Series:
    """stackAddresses listesinin uzunluğu. Her farklı değer bir kez ayrıştırılır.

    Not: virgül saymak boş listeyi ("[]") yanlışlıkla 1 sayar; bu yüzden liste gerçekten ayrıştırılır.
    """
    def _len(value: str) -> int:
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, list):
            raise ValueError(f"stackAddresses liste değil: {value[:50]!r}")
        return len(parsed)

    lookup = {v: _len(v) for v in stack_addresses.unique()}
    return stack_addresses.map(lookup).astype("int16")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Makaledeki eşlemelerle 6 türetilmiş özniteliği ekler. Veriden bir şey öğrenmez (sızıntı yok)."""
    out = df.copy()
    out["stackDepth"] = stack_depth(out["stackAddresses"])
    out["returnSign"] = ((out["returnValue"] > 0).astype("int8") - (out["returnValue"] < 0).astype("int8"))
    out["isOSProcess"] = out["processId"].isin(OS_PIDS).astype("int8")
    out["isOSParent"] = out["parentProcessId"].isin(OS_PIDS).astype("int8")
    out["isSystemUser"] = (out["userId"] < 1000).astype("int8")
    out["isDefaultMount"] = (out["mountNamespace"] == DEFAULT_MOUNT_NS).astype("int8")
    return out


def model_inputs(df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """Ana model girdileri (varsayılan: `MODEL_FEATURES`, 12 sütun). İzin listesiyle çalışır: `MODEL_FEATURES`
    dışındaki HER sütun reddedilir (süreç numaraları, meta, `evil`, `hostName`, `timestamp`, `eventName`, tanımsız
    sütunlar...). Alt küme verilebilir. Ablation için `ablation_inputs()` kullanılır.
    """
    features = list(MODEL_FEATURES) if features is None else list(features)
    not_allowed = [c for c in features if c not in MODEL_FEATURES]
    if not_allowed:
        raise ValueError(f"Ana model girdisi olamaz (MODEL_FEATURES dışında): {not_allowed}. "
                         "Süreç numaraları, hostName ve timestamp yalnızca ablation_inputs(add=...) ile denenir.")
    if len(set(features)) != len(features):
        raise ValueError("Öznitelik listesinde tekrar var.")
    return df[features]


def ablation_inputs(df: pd.DataFrame, drop: list[str] = (), add: list[str] = ()) -> pd.DataFrame:
    """Ablation girdileri: `MODEL_FEATURES` listesinden `drop` çıkarılır, `add` eklenir.

    `drop` yalnızca `MODEL_FEATURES` içinden, `add` yalnızca `ABLATION_ONLY` (processId, parentProcessId, hostName,
    timestamp) içinden olabilir. Örnek: süreç numaralı deneme `ablation_inputs(df, add=PROCESS_ID_FEATURES)`.
    Böylece ablation dışında süreç numarası, sunucu kimliği ya da meta sütun modele giremez.
    """
    bad_drop = [c for c in drop if c not in MODEL_FEATURES]
    bad_add = [c for c in add if c not in ABLATION_ONLY]
    if bad_drop or bad_add:
        raise ValueError(f"Geçersiz ablation: drop {bad_drop} (MODEL_FEATURES içinde olmalı), "
                         f"add {bad_add} (yalnızca {ABLATION_ONLY}).")
    if len(set(add)) != len(add):
        raise ValueError("add listesinde tekrar var.")
    missing = [c for c in add if c not in df.columns]
    if missing:
        raise ValueError(f"Ablation sütunu veride yok: {missing} (ana veride hostName/timestamp bulunmaz).")
    cols = [c for c in MODEL_FEATURES if c not in drop] + list(add)
    return df[cols]


# ----------------------------------------------------------------------------------------------------------------
# Ana deneyler: Ecenur Ünlü'nün model notebook'undaki on_isleme_kur ile aynı sıra ve dönüşümler.
MIN_FREQUENCY = 20
ONEHOT_FEATURES = ["userId", "mountNamespace", "processName", "eventId", "returnSign"]


def _signed_log1p(x):
    """Negatif dönüş kodlarının işaretini korur ve sıfırı sıfıra eşler."""
    return np.sign(x) * np.log1p(np.abs(x))


def _onehot(min_frequency):
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency)


def make_shared_preprocessor(*, dense: bool = False) -> ColumnTransformer:
    """Ortak 12 girdiyi modelin Pipeline'ı içinde dönüştürür.

    Her katmanda fit yalnızca eğitim satırlarıyla yapılır. 20'den az görülen
    değerler ilgili alanın nadir grubuna gider. Yeni bir değer için böyle bir
    grup yoksa yalnızca o alanın one-hot bloğu sıfır olur.
    dense=True, HGB ve GaussianNB için aynı değerleri yoğun matris olarak verir.
    Diğer modellerde ColumnTransformer yoğunluğa göre çıktı biçimini seçer.
    """
    def log_scale(func):
        return Pipeline([
            ("log", FunctionTransformer(func, feature_names_out="one-to-one")),
            ("olcek", StandardScaler()),
        ])

    return ColumnTransformer([
        ("kategorik", _onehot(MIN_FREQUENCY), ONEHOT_FEATURES),
        ("returnValue", log_scale(_signed_log1p), ["returnValue"]),
        ("stackDepth", log_scale(np.log1p), ["stackDepth"]),
        ("argsNum", StandardScaler(), ["argsNum"]),
        ("ikili", "passthrough", BINARY_FEATURES),
    ], remainder="drop", sparse_threshold=0.0 if dense else 0.3)


# Önceki ön işleyiciler, eski çalışmaları tekrarlamak ve ek deneyler için korunur.
# Ana karşılaştırmada tüm modeller yukarıdaki ortak one-hot yöntemini kullanır.
# Lojistik regresyon: düşük/orta kardinaliteli kategorikler one-hot. Süreç numaraları ana modelde zaten yok; ablation
# girdisinde bulunsalar bile LR ön işleyicisi onları atar (yüzlerce seyrek one-hot sütunu olurdu). Bu yüzden LR için
# süreç numaralı bir ablation ayrı bir kodlama kararı gerektirir.
LINEAR_ONEHOT = ["userId", "mountNamespace", "eventId", "returnSign", "processName"]
LINEAR_DROPPED = PROCESS_ID_FEATURES

# Sıralı kodlama ek deneyi: sayısal kimlikler ham değeriyle, processName (metin) sıra koduyla girer. Süreç numaraları ana
# modelde yok; ablation girdisinde varsa ham değerle geçer.
# UYARI: kimlik numaraları (userId, eventId, mountNamespace; ablation'da süreç numaraları) ve processName sıra
# kodları gerçek bir büyüklük ya da sıra taşımaz. Ağaç "eventId <= 250" gibi eşiklerle böldüğünde bu YAPAY bir sıralamadır: komşu
# kodlar anlamca benzer değildir. Ağaç bunu birkaç bölmeyle telafi edebilir ama bölmeler yorumlanırken kodların
# sırası anlamlı kabul edilmemelidir (rapor §6.3 ve §9.3).
TREE_ORDINAL = ["processName"]

# HGB ek deneyi: kategorik sütunlar AÇIKÇA belirtilir ve doğal kategorik bölme kullanılır (yapay sıra yok).
# Süreç numaraları ana modelde yok; ablation girdisinde varsa sayısal geçer (kategori sınırını aşarlar).
HGB_CATEGORICAL = ["userId", "mountNamespace", "eventId", "returnSign", "processName"]
HGB_MAX_CATEGORIES = 254  # HGB: max_bins=255 → kategori kodları 0..253 (+ eksik/bilinmeyen için ayrı kutu)


def make_linear_preprocessor(min_frequency: int = MIN_FREQUENCY) -> ColumnTransformer:
    """Önceki LR deneyi: one-hot (nadir → 'infrequent' sütunu; bilinmeyen → o sütun varsa ona, yoksa hepsi 0),
    sayısallar ölçeklenir, ikililer olduğu gibi."""
    return ColumnTransformer(
        [("onehot", _onehot(min_frequency), LINEAR_ONEHOT),
         ("scale", StandardScaler(), NUMERIC_FEATURES),
         ("binary", "passthrough", BINARY_FEATURES)],
        remainder="drop",  # LINEAR_DROPPED bilerek dışarıda
        verbose_feature_names_out=False,
    )


def make_tree_preprocessor(min_frequency: int = MIN_FREQUENCY) -> ColumnTransformer:
    """Ek deney için: processName sıra kodu (nadir → tek kod, bilinmeyen → -1), diğerleri ham değer (nadir eşiği yok).
    Sıra kodlarının yapay bir sıralama oluşturduğu modül başındaki uyarıda belgelenmiştir."""
    return ColumnTransformer(
        [("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                    min_frequency=min_frequency), TREE_ORDINAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


class CategoryLimitCheck(BaseEstimator, TransformerMixin):
    """Eğitimde (fit) kategorik sütunların kategori sayısını denetler; sınır aşılırsa hata verir.
    Dönüştürmede veriyi değiştirmez. `n_categories_` her katmanda ne öğrenildiğini kaydeder."""

    def __init__(self, columns, max_categories: int = HGB_MAX_CATEGORIES):
        self.columns = columns
        self.max_categories = max_categories

    def fit(self, X, y=None):
        self.n_categories_ = {c: int(pd.Series(X[c]).dropna().nunique()) for c in self.columns}
        over = {c: n for c, n in self.n_categories_.items() if n > self.max_categories}
        if over:
            raise ValueError(f"HGB kategori sınırı ({self.max_categories}) aşıldı: {over}")
        return self

    def transform(self, X):
        return X


def make_hgb_preprocessor(min_frequency: int = MIN_FREQUENCY,
                          max_categories: int = HGB_MAX_CATEGORIES) -> Pipeline:
    """Doğal kategorik HGB ek deneyi için: HGB_CATEGORICAL sütunları 0..k-1 kodlarına çevrilir (nadir → tek kod, bilinmeyen → NaN, HGB'de
    'eksik' kutusu); ardından kategori sınırı denetlenir. Çıktı pandas olduğundan HGB'ye
    `categorical_features=HGB_CATEGORICAL` adlarla açıkça verilebilir."""
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                encoded_missing_value=np.nan, min_frequency=min_frequency,
                                dtype=np.float64), HGB_CATEGORICAL)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline([("encode", encode),
                     ("limit", CategoryLimitCheck(HGB_CATEGORICAL, max_categories))])
