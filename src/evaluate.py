"""Ortak değerlendirme altyapısı: grup bütünlüğünü koruyan %80/%20 ayrım, kaydedilmiş 5 katlı CV katmanları,
metrikler ve OOF tahminlerinden eşik seçimi.

Protokol uyarlaması (CLAUDE.md §3.5): Ana veride etiketi çelişen gruplar iki satırla temsil edildiği ve
duyarlılık analizinde aynı öznitelik grubu binlerce kez tekrarlandığı için ayrım satır bazında değil
`feature_group` bazında yapılır (StratifiedGroupKFold). Aynı öznitelik grubu asla eğitim/test ya da
CV'nin iki tarafına birden düşmez. Katmanlar bir kez üretilir ve `results/group_splits.parquet` dosyasına
kaydedilir; bütün modeller bu dosyayı kullanır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold

from src.features import TARGET

RANDOM_STATE = 42
N_FOLDS = 5
ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = ROOT / "results" / "group_splits.parquet"


def make_group_splits(main: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Her `feature_group` için `set` (train/test) ve `cv_fold` (0–4; test için -1) üretir.

    Test kümesi: 5 katlı StratifiedGroupKFold'un ilk katmanı (≈ %20). CV: eğitim kısmında ikinci bir
    5 katlı StratifiedGroupKFold. İkisi de `sus` oranını korumaya çalışır ve grupları bölmez.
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
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(path, index=False)


def load_splits(path: Path = SPLITS_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def attach_splits(df: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """`feature_group` üzerinden `set` ve `cv_fold` sütunlarını ekler (ana veri ya da tam veri için)."""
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
