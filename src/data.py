"""Ham BETH dosyalarının yüklenmesi, birleştirilmesi ve tekilleştirilmesi.

Ana analiz (karar 02.12.2026): 14 model özniteliğine göre tekilleştirme. Etiketi çelişen öznitelik
gruplarında iki etiket de korunur, yani her (öznitelikler, sus) birleşimi bir satırdır; keyfi etiket seçilmez.
Tekilleştirilmemiş veri (`full.parquet`) tekrar sıklığını ve sunucu dağılımını betimlemek için saklanır. Ham CSV'ler değiştirilmez.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.features import FEATURES, TARGET, add_derived_features

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

RAW_FILES = {
    "training": "labelled_training_data.csv",
    "validation": "labelled_validation_data.csv",
    "testing": "labelled_testing_data.csv",
}
RAW_COLUMNS = ["timestamp", "processId", "threadId", "parentProcessId", "userId", "mountNamespace",
               "processName", "hostName", "eventId", "eventName", "stackAddresses", "argsNum",
               "returnValue", "args", "sus", "evil"]
# args (büyük, yapılandırılmamış metin) ve threadId (rastgele kimlik) projede kullanılmaz
USE_COLUMNS = [c for c in RAW_COLUMNS if c not in ("args", "threadId")]
DTYPES = {
    "timestamp": "float64", "processId": "int32", "parentProcessId": "int32", "userId": "int32",
    "mountNamespace": "int64", "processName": "string", "hostName": "string", "eventId": "int32",
    "eventName": "string", "stackAddresses": "string", "argsNum": "int16", "returnValue": "int64",
    "sus": "int8", "evil": "int8",
}


def load_raw(raw_dir: Path = RAW_DIR, usecols: list[str] | None = None) -> pd.DataFrame:
    """Üç etiketli dosyayı birleştirir; `source_file` ve dosya içi `source_row` ekler."""
    usecols = USE_COLUMNS if usecols is None else usecols
    frames = []
    for short, name in RAW_FILES.items():
        df = pd.read_csv(raw_dir / name, usecols=usecols,
                         dtype={k: v for k, v in DTYPES.items() if k in usecols})
        df.insert(0, "source_file", short)
        df.insert(1, "source_row", range(len(df)))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["source_file"] = out["source_file"].astype("category")
    return out


def build_full(raw: pd.DataFrame) -> pd.DataFrame:
    """Türetilmiş öznitelikleri ekler ve her satıra deterministik bir `feature_group` kimliği verir.

    `feature_group`: 14 model özniteliği aynı olan satırlar aynı gruptur (sıralı ngroup -> her çalıştırmada aynı).
    """
    full = add_derived_features(raw)
    full["feature_group"] = full.groupby(FEATURES, sort=True, dropna=False).ngroup().astype("int32")
    return full.drop(columns=["stackAddresses"])


def build_main(full: pd.DataFrame) -> pd.DataFrame:
    """Her (14 öznitelik, sus) birleşimini tek satıra indirir. Keyfi 'ilk satır' değeri tutulmaz:
    sunucu, dosya ve evil bilgisi yalnızca açıkça toplanmış sayılar olarak saklanır (model girdisi değildir).
    """
    main = (
        full.groupby(FEATURES + [TARGET], sort=True, dropna=False, observed=True)
        .agg(feature_group=("feature_group", "first"),     # grup içinde sabit
             eventName=("eventName", "first"),             # eventId ile birebir, okunabilirlik için
             n_events=("source_row", "size"),              # bu birleşimin ham veride kaç kez geçtiği
             n_evil=("evil", "sum"),
             n_hosts=("hostName", "nunique"),
             n_source_files=("source_file", "nunique"))
        .reset_index()
    )
    group_size = full.groupby("feature_group").size()
    labels_per_group = main.groupby("feature_group")[TARGET].nunique()
    main["group_size"] = main["feature_group"].map(group_size).astype("int32")
    main["label_conflict"] = main["feature_group"].map(labels_per_group > 1)
    main.insert(0, "row_id", range(len(main)))
    return main


def audit(raw: pd.DataFrame, full: pd.DataFrame, main: pd.DataFrame) -> dict:
    """Rapor §4–§6 için veri kalitesi ve tekilleştirme sayıları (hepsi koddan üretilir)."""
    raw_cols = [c for c in raw.columns if c not in ("source_file", "source_row")]
    per_file = {
        f: {"rows": int(len(g)), "hosts": int(g["hostName"].nunique()),
            "sus": int(g["sus"].sum()), "evil": int(g["evil"].sum())}
        for f, g in raw.groupby("source_file", observed=True)
    }
    groups = full.groupby("feature_group")[TARGET].agg(["size", "nunique"])
    conflicts = groups[groups["nunique"] > 1]
    return {
        "files": per_file,
        "raw_rows": int(len(raw)),
        "raw_sus": int(raw["sus"].sum()),
        "raw_sus_rate": float(raw["sus"].mean()),
        "missing_cells": int(raw[raw_cols].isna().sum().sum()),
        "blank_string_cells": int(sum(raw[c].str.fullmatch(r"\s*").fillna(False).sum()
                                      for c in raw_cols if raw[c].dtype == "string")),
        "exact_duplicate_rows_all_used_columns": int(raw.duplicated(raw_cols).sum()),
        "eventId_eventName_one_to_one": bool(raw.groupby("eventId")["eventName"].nunique().max() == 1
                                             and raw.groupby("eventName")["eventId"].nunique().max() == 1),
        "evil_without_sus": int(((raw["evil"] == 1) & (raw["sus"] == 0)).sum()),
        "empty_stack_rows": int((full["stackDepth"] == 0).sum()),
        "feature_columns": FEATURES,
        "feature_groups": int(len(groups)),
        "feature_duplicate_rows": int(len(full) - len(groups)),
        "conflicting_groups": int(len(conflicts)),
        "rows_in_conflicting_groups": int(conflicts["size"].sum()),
        "main_rows": int(len(main)),
        "main_sus": int(main[TARGET].sum()),
        "main_sus_rate": float(main[TARGET].mean()),
        "dedup_policy": "unique (14 features, sus); conflicting labels kept; split/CV grouped by feature_group",
    }


def load_main() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "main.parquet")


def load_full() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / "full.parquet")
