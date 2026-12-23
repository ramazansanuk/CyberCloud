"""Ortak değerlendirme altyapısı: grup bütünlüğünü koruyan %80/%20 ayrım, kaydedilmiş 5 katlı CV katmanları,
metrikler ve OOF tahminlerinden eşik seçimi.

Protokol uyarlaması (proje_kararlari.md §3.5): Ana veride etiketi çelişen gruplar iki satırla temsil edildiği ve
duyarlılık analizinde aynı öznitelik grubu binlerce kez tekrarlandığı için ayrım satır bazında değil
`feature_group` bazında yapılır (StratifiedGroupKFold). Aynı öznitelik grubu asla eğitim/test ya da
CV'nin iki tarafına birden düşmez. Katmanlar bir kez üretilir ve `results/group_splits.parquet` dosyasına
kaydedilir; bütün modeller bu dosyayı kullanır.

Koruma (12.12.2026): Ortak ayrım 02.12.2026'da bir kez üretildi. Aynı kod farklı scikit-learn sürümlerinde farklı
ayrım verebildiği için (1.8 öncesi `StratifiedGroupKFold(shuffle=True)`; bkz. reports/test_bagimsizligi_denetimi.md)
ayrım bir daha ÜRETİLMEZ: dosya okunur ve parmak iziyle doğrulanır. Dosya eksikse ya da doğrulama başarısızsa
açık hata verilir; `save_splits` var olan dosyanın üzerine yazmaz.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

from src.features import FEATURES, TARGET

RANDOM_STATE = 42
N_FOLDS = 5
ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "results" / "group_splits.parquet"

# Ortak katman dosyasının parmak izleri. Değişirlerse dosya ya da grup numaralandırması değişmiş demektir:
# yeni ayrım üretilmez, hata verilir. Dosya izi 03.12.2026'da kaydedildi (denetim kaydı); grup eşlemesi izi
# 12.12.2026'da ana veriden hesaplandı (yalnızca `feature_group` + 14 öznitelik; etiket kullanılmaz).
EXPECTED_SPLITS_SHA256 = "ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f"
EXPECTED_GROUP_MAPPING_SHA256 = "c53f6059d7e978d4a3905539dbd7e9c3ec9af79beffa36af0a62bc59e4febd1e"
SPLIT_COLUMNS = ["feature_group", "set", "cv_fold"]


def make_group_splits(main: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Her `feature_group` için `set` (train/test) ve `cv_fold` (0–4; test için -1) üretir.

    Test kümesi: 5 katlı StratifiedGroupKFold'un ilk katmanı (≈ %20). CV: eğitim kısmında ikinci bir
    5 katlı StratifiedGroupKFold. İkisi de `sus` oranını korumaya çalışır ve grupları bölmez.

    YALNIZCA ilk kurulum içindi (02.12.2026, scikit-learn 1.9.1). Notebook'lar bu fonksiyonu çağırmaz; ortak
    ayrımı `load_verified_splits` ile okur. Sonuç scikit-learn sürümüne bağlıdır.
    """
    y, groups = main[TARGET].to_numpy(), main["feature_group"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(outer.split(np.zeros(len(main)), y, groups))

    assign = pd.DataFrame({"feature_group": np.unique(groups)}).set_index("feature_group")
    assign["set"] = "train"
    assign.loc[np.unique(groups[test_idx]), "set"] = "test"
    assign["cv_fold"] = -1

    inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)
    for fold, (_, val_idx) in enumerate(inner.split(np.zeros(len(train_idx)), y[train_idx], groups[train_idx])):
        assign.loc[np.unique(groups[train_idx][val_idx]), "cv_fold"] = fold
    out = assign.reset_index()
    out["cv_fold"] = out["cv_fold"].astype("int8")
    return out


def save_splits(splits: pd.DataFrame, path: Path = SPLITS_PATH) -> None:
    """Yalnızca ilk kurulum için. Var olan bir katman dosyasının üzerine ASLA yazmaz."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} zaten var; ortak ayrımın üzerine yazılmaz. "
                              "Mevcut dosyayı load_verified_splits() ile okuyun.")
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(path, index=False)


def file_sha256(path: Path) -> str:
    """Dosyanın SHA-256 parmak izi."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_mapping_sha256(df: pd.DataFrame) -> str:
    """`feature_group` numarası → 14 öznitelik eşlemesinin parmak izi (etiket kullanmaz).

    Katman dosyası yalnızca grup numaralarını içerir. Veri başka bir yolla üretilip numaralar kayarsa satırlar
    sessizce yanlış tarafa düşerdi; bu iz, numaralandırmanın ayrımın üretildiği veriyle aynı olduğunu doğrular.
    Ana veri ya da tam veri verilebilir; veri türlerinden bağımsızdır (tamsayılar int64'e, metin str'ye çevrilir).
    """
    cols = ["feature_group"] + FEATURES
    table = df[cols].drop_duplicates()
    if table["feature_group"].duplicated().any():
        raise ValueError("Bir feature_group birden fazla öznitelik birleşimine karşılık geliyor.")
    if table.duplicated(FEATURES).any():
        raise ValueError("Aynı öznitelik birleşimi birden fazla feature_group numarası almış.")
    table = table.sort_values("feature_group")
    parts = [table[c].astype(str) if c == "processName" else table[c].astype("int64").astype(str) for c in cols]
    lines = parts[0].str.cat(parts[1:], sep="\t")
    return hashlib.sha256("\n".join(lines.tolist()).encode("utf-8")).hexdigest()


def _check_split_table(splits: pd.DataFrame) -> None:
    """Katman tablosunun biçimini denetler (etiket kullanmaz)."""
    if list(splits.columns) != SPLIT_COLUMNS:
        raise ValueError(f"Katman dosyasının sütunları {SPLIT_COLUMNS} olmalı; bulunan: {list(splits.columns)}")
    if splits["feature_group"].duplicated().any():
        raise ValueError("Katman dosyasında bir grup birden fazla kez geçiyor.")
    if not splits["set"].isin(["train", "test"]).all():
        raise ValueError("Katman dosyasında train/test dışında bir 'set' değeri var.")
    is_test = splits["set"] == "test"
    if not (splits.loc[is_test, "cv_fold"] == -1).all() or \
            not splits.loc[~is_test, "cv_fold"].isin(range(N_FOLDS)).all():
        raise ValueError("Katman dosyasında set ile cv_fold tutarsız (test → -1, train → 0–4 olmalı).")


def load_splits(path: Path = SPLITS_PATH, expected_sha256: str = EXPECTED_SPLITS_SHA256) -> pd.DataFrame:
    """Kaydedilmiş ortak ayrımı okur ve dosyanın parmak izini doğrular.

    Dosya yoksa ya da parmak izi beklenenden farklıysa açık hata verir. Hiçbir durumda yeni ayrım üretmez
    ve dosyaya yazmaz.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Katman dosyası bulunamadı: {path}. Yeni ayrım üretilmez; dosyayı depodan geri alın "
            "(git checkout -- results/group_splits.parquet).")
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(
            f"Katman dosyasının parmak izi beklenenden farklı.\n  beklenen: {expected_sha256}\n  bulunan:  {actual}\n"
            "Yeni ayrım üretilmez; dosyayı depodaki sürümle karşılaştırın (git diff / git checkout).")
    splits = pd.read_parquet(path)
    _check_split_table(splits)
    return splits


def load_verified_splits(df: pd.DataFrame, path: Path = SPLITS_PATH,
                         expected_sha256: str = EXPECTED_SPLITS_SHA256,
                         expected_mapping_sha256: str = EXPECTED_GROUP_MAPPING_SHA256) -> pd.DataFrame:
    """Hazırlık notebook'unun kullandığı yol: ortak ayrımı okur ve veriyle eşleştiğini doğrular.

    1. Dosya var ve parmak izi beklenen değer (`load_splits`).
    2. Dosyadaki grup kümesi, verideki grup kümesiyle aynı.
    3. Verideki `feature_group` → 14 öznitelik eşlemesinin izi beklenen değer.
    Herhangi bir uyuşmazlıkta açık hata verir; yeni ayrım üretmez, dosyaya yazmaz.
    """
    splits = load_splits(path, expected_sha256)
    data_groups = set(pd.unique(df["feature_group"]).tolist())
    file_groups = set(splits["feature_group"].tolist())
    if data_groups != file_groups:
        raise ValueError(
            f"Veri ile katman dosyasının grupları uyuşmuyor: yalnızca veride {len(data_groups - file_groups)}, "
            f"yalnızca dosyada {len(file_groups - data_groups)} grup. Yeni ayrım üretilmez.")
    actual = group_mapping_sha256(df)
    if actual != expected_mapping_sha256:
        raise ValueError(
            f"Grup numaralandırması ayrımın üretildiği veriyle aynı değil (eşleme izi farklı).\n"
            f"  beklenen: {expected_mapping_sha256}\n  bulunan:  {actual}\n"
            "Yeni ayrım üretilmez; veri hazırlığının (öznitelikler, tekilleştirme, sıralama) değişip değişmediğini kontrol edin.")
    return splits


def attach_splits(df: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """`feature_group` üzerinden `set` ve `cv_fold` sütunlarını ekler (ana veri ya da tam veri için).

    `splits` verilmezse ortak dosya `load_splits()` ile okunur (parmak izi doğrulanır)."""
    splits = load_splits() if splits is None else splits
    out = df.merge(splits, on="feature_group", how="left", validate="many_to_one")
    if out["set"].isna().any():
        raise ValueError("Bazı satırların ayrım bilgisi yok: veri ve katman dosyası uyuşmuyor.")
    return out


def check_no_group_leakage(df: pd.DataFrame) -> None:
    """Hiçbir öznitelik grubunun eğitim/test ya da farklı CV katmanlarına bölünmediğini doğrular."""
    per_group = df.groupby("feature_group").agg(n_set=("set", "nunique"), n_fold=("cv_fold", "nunique"))
    if (per_group["n_set"] > 1).any() or (per_group["n_fold"] > 1).any():
        raise AssertionError("Bir öznitelik grubu birden fazla tarafa düşmüş!")


def cv_folds(train_df: pd.DataFrame):
    """Eğitim kümesi için (eğitim_indeksleri, doğrulama_indeksleri) çiftleri; pozisyonel indeksler.

    Korumalar: girdide test satırı (set != "train" ya da cv_fold = -1) varsa, katman değeri 0–4 dışındaysa ya da
    5 katmandan biri boşsa hata verir. Böylece test satırları yanlışlıkla CV eğitimine giremez.
    """
    if "set" not in train_df.columns or "cv_fold" not in train_df.columns:
        raise ValueError("cv_folds için 'set' ve 'cv_fold' sütunları gerekli (attach_splits kullanın).")
    if (train_df["set"] != "train").any():
        raise ValueError(f"cv_folds yalnızca eğitim satırlarını kabul eder; "
                         f"{int((train_df['set'] != 'train').sum())} test satırı var.")
    fold = train_df["cv_fold"].to_numpy()
    if not np.isin(fold, np.arange(N_FOLDS)).all():
        raise ValueError(f"cv_fold değerleri 0–{N_FOLDS - 1} aralığında olmalı; bulunan: {sorted(set(fold))}")
    missing = sorted(set(range(N_FOLDS)) - set(fold.tolist()))
    if missing:
        raise ValueError(f"Boş katman(lar): {missing}")
    for k in range(N_FOLDS):
        yield np.flatnonzero(fold != k), np.flatnonzero(fold == k)


def compute_metrics(y_true, y_score, threshold: float = 0.5) -> dict:
    """Şüpheli sınıf (sus = 1) için metrikler. PR-AUC birincil metriktir."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def summarize_folds(fold_metrics: list[dict]) -> pd.DataFrame:
    """Katman metriklerini ortalama ± standart sapma tablosuna çevirir."""
    df = pd.DataFrame(fold_metrics)
    return pd.DataFrame({"mean": df.mean(), "std": df.std(ddof=1)})


def select_threshold(y_true, oof_score) -> tuple[float, float]:
    """Out-of-fold skorlardan F1'i en büyük yapan eşik. Test kümesinde değiştirilmez."""
    precision, recall, thresholds = precision_recall_curve(y_true, oof_score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])
