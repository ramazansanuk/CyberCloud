"""Veri sözlüğündeki (data_dictionary.md) aralık, farklı değer sayısı ve örnek değerleri üretir.

    python scripts/data_dictionary_values.py      # -> results/data_dictionary_values.json

Kapsam: YALNIZCA eğitim grupları (results/group_splits.parquet, set == "train"). Test gruplarının satırları
okunduktan hemen sonra ayıklanır; onlardan özet, dağılım ya da örnek üretilmez. Hedef etiketiyle ilişki
(şüpheli oranı vb.) hesaplanmaz: yalnızca sütunların değer aralıkları ve tek bir örnek satır.

Örnek satır kuralı: eğitim gruplarında, stackAddresses listesi boş olmayan (stackDepth > 0) satırlardan
training dosyasındaki ilki (en küçük source_row). Ham dosyada okunmayan sütunlar (threadId, args,
stackAddresses) bu satırın ham CSV'deki karşılığından alınır. Katman dosyası değiştirilmez.
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import RAW_DIR, RAW_FILES, load_full, load_main  # noqa: E402
from src.evaluate import attach_splits  # noqa: E402

OUT = ROOT / "results" / "data_dictionary_values.json"
LIST_VALUES_UP_TO = 12  # bu kadar ya da daha az farklı değeri olan sütunlarda değerler tek tek listelenir


def to_py(v):
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v


def column_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for c in df.columns:
        s = df[c]
        entry = {"dtype": str(s.dtype), "n_unique": int(s.nunique())}
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            entry["min"], entry["max"] = to_py(s.min()), to_py(s.max())
        if entry["n_unique"] <= LIST_VALUES_UP_TO:
            entry["values"] = sorted(to_py(v) for v in s.dropna().unique())
        stats[c] = entry
    return stats


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    full = attach_splits(load_full())
    full_train = full[full["set"] == "train"].drop(columns=["set", "cv_fold"]).reset_index(drop=True)
    del full
    main_df = attach_splits(load_main())
    main_train = main_df[main_df["set"] == "train"].reset_index(drop=True)
    del main_df

    candidates = full_train[(full_train["source_file"] == "training") & (full_train["stackDepth"] > 0)]
    ex = candidates.sort_values("source_row").iloc[0]
    r = int(ex["source_row"])
    raw_row = pd.read_csv(RAW_DIR / RAW_FILES["training"], skiprows=range(1, r + 1), nrows=1).iloc[0]
    for c in ["timestamp", "processId", "parentProcessId", "userId", "eventId", "returnValue", "sus"]:
        assert raw_row[c] == ex[c], f"Ham satır eşleşmedi: {c}"

    ex_main = main_train[(main_train["feature_group"] == ex["feature_group"]) & (main_train["sus"] == ex["sus"])]
    assert len(ex_main) == 1

    record = {
        "scope": "training groups only (set == 'train'); no target-related statistics",
        "rows": {"full_train": int(len(full_train)), "main_train": int(len(main_train))},
        "example_rule": "first row of labelled_training_data.csv (smallest source_row) in a training group "
                        "with stackDepth > 0",
        "example_source": {"file": RAW_FILES["training"], "source_row": r},
        "example_raw": {c: to_py(v) for c, v in raw_row.items()},
        "example_derived": {c: to_py(ex[c]) for c in ["stackDepth", "returnSign", "isOSProcess", "isOSParent",
                                                       "isSystemUser", "isDefaultMount", "feature_group",
                                                       "source_file", "source_row"]},
        "example_main": {c: to_py(v) for c, v in ex_main.iloc[0].items()},
        "full_train": column_stats(full_train),
        "main_train": column_stats(main_train),
    }
    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("yazıldı:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
