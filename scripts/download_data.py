"""BETH veri setinin üç etiketli süreç dosyasını Kaggle'dan indirir ve satır sayılarını doğrular.

Kullanım (depo kök klasöründen):
    python scripts/download_data.py            # indir + doğrula
    python scripts/download_data.py --check    # yalnızca data/raw/ içindeki dosyaları doğrula

Gereken: Kaggle hesabı ve kimlik doğrulama. En kolayı bir kez `kaggle auth login` çalıştırmak; ya da
https://www.kaggle.com/settings/api adresinden alınan anahtarı ~/.kaggle/access_token dosyasına koymak
(README'ye bakın).
Lisans: CC0: Public Domain — https://www.kaggle.com/datasets/katehighnam/beth-dataset
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import pandas as pd

DATASET = "katehighnam/beth-dataset"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# Highnam vd. 2021 (CAMLIS), Tablo 2 ve 6: kayıt, sunucu, sus = 1, evil = 1
EXPECTED = {
    "labelled_training_data.csv": (763_144, 8, 1_269, 0),
    "labelled_validation_data.csv": (188_967, 4, 786, 0),
    "labelled_testing_data.csv": (188_967, 1, 171_459, 158_432),
}


def download() -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
    except (Exception, SystemExit) as exc:  # kaggle, kimlik yoksa SystemExit fırlatabilir
        print(f"\nKaggle kimlik doğrulaması başarısız: {exc}\n"
              "Önce `kaggle auth login` çalıştırın ya da README'deki 'Verinin indirilmesi' adımlarını izleyin.")
        sys.exit(2)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED:
        if (RAW_DIR / name).exists():
            print(f"[var]     {name}")
            continue
        print(f"[indir]   {name}")
        api.dataset_download_file(DATASET, name, path=str(RAW_DIR), quiet=False)
        # Kaggle büyük dosyaları .zip olarak gönderebilir
        for zipped in (RAW_DIR / f"{name}.zip", RAW_DIR / f"{Path(name).stem}.zip"):
            if zipped.exists():
                with zipfile.ZipFile(zipped) as zf:
                    zf.extractall(RAW_DIR)
                zipped.unlink()


def check() -> bool:
    ok = True
    total = [0, 0, 0]
    print(f"\n{'Dosya':32} {'Kayıt':>9} {'Sunucu':>7} {'sus=1':>8} {'evil=1':>8}  Sonuç")
    for name, expected in EXPECTED.items():
        path = RAW_DIR / name
        if not path.exists():
            print(f"{name:32} {'dosya yok':>36}  HATA")
            ok = False
            continue
        df = pd.read_csv(path, usecols=["hostName", "sus", "evil"])
        got = (len(df), df["hostName"].nunique(), int(df["sus"].sum()), int(df["evil"].sum()))
        match = got == expected
        ok &= match
        total[0] += got[0]
        total[1] += got[2]
        total[2] += got[3]
        print(f"{name:32} {got[0]:>9,} {got[1]:>7} {got[2]:>8,} {got[3]:>8,}  "
              f"{'OK' if match else f'BEKLENEN {expected}'}")
    print(f"{'Toplam':32} {total[0]:>9,} {'':>7} {total[1]:>8,} {total[2]:>8,}")
    print("\nTüm sayılar makaleyle eşleşiyor." if ok else "\nUYARI: en az bir sayı makaleyle eşleşmiyor.")
    return ok


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="indirmeden yalnızca doğrula")
    args = parser.parse_args()
    if not args.check:
        download()
    sys.exit(0 if check() else 1)


if __name__ == "__main__":
    main()
