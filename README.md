# CyberCloud — Bulut sunucularında hangi süreç olayları şüphelidir?

FET445 Veri Madenciliği (Güz 2026) final projesi. Bulut sunucularından toplanan çekirdek düzeyindeki süreç
kayıtlarında, bir olayın şüpheli (`sus = 1`) olup olmadığını olayın kendi öznitelikleriyle tahmin etmeye
çalışıyoruz. Rota: **ikili sınıflandırma**. Karşılaştırılan modeller: temel model (çoğunluk sınıfı), lojistik
regresyon, karar ağacı, random forest ve histogram tabanlı gradient boosting.

## Ekip

| Üye | Öğrenci no | Sorumlu olduğu modeller |
|---|---|---|
| Ecenur Ünlü | 25040301008 | Lojistik regresyon, Random forest |
| Ramazan Sanuk | 21040301028 | Karar ağacı, Gradient boosting |

## Veri

**BETH Dataset** — K. Highnam, K. Arulkumaran, Z. Hanif, N. R. Jennings (2021).
Kaynak: <https://www.kaggle.com/datasets/katehighnam/beth-dataset> · Lisans: **CC0: Public Domain**.

Yalnızca üç etiketli süreç dosyası kullanılır (toplam 1.141.078 kayıt):
`labelled_training_data.csv`, `labelled_validation_data.csv`, `labelled_testing_data.csv`.
Ham veri GitHub'a yüklenmez; aşağıdaki adımlarla indirilir.

Bütün sütunların anlamı, türü, ölçüm düzeyi ve projedeki rolü: [`data_dictionary.md`](data_dictionary.md).

## Kurulum

Python 3.13 ile test edildi. venv ya da Anaconda kullanılabilir; **paket sürümleri `requirements.txt` ile aynı
olmalıdır.** Farklı sürümler farklı sonuç verebilir (ör. scikit-learn 1.6.1 aynı girdiyle farklı bir ayrım üretti).

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Anaconda ile:

```powershell
conda create -n cybercloud python=3.13
conda activate cybercloud
pip install -r requirements.txt
```

Kurulumdan sonra testleri çalıştırın: `python -m unittest discover tests`.

## Verinin indirilmesi

1. Kaggle'da kimlik doğrulayın (bir kez yeterli). İki yol var:
   - **Önerilen:** sanal ortam etkinken `kaggle auth login` çalıştırın ve tarayıcıda açılan sayfadan giriş yapın.
   - **Anahtarla:** <https://www.kaggle.com/settings/api> sayfasında **Generate New Token** ile anahtar alın ve
     `C:\Users\<kullanıcı>\.kaggle\access_token` (Linux/macOS: `~/.kaggle/access_token`) dosyasına yapıştırın.
2. Depo kök klasöründen çalıştırın:

```powershell
python scripts/download_data.py
```

Betik dosyaları `data/raw/` klasörüne indirir ve kayıt, sunucu, `sus` ve `evil` sayılarını makaledeki
değerlerle karşılaştırır. Kaggle API kullanmadan, dosyaları Kaggle sayfasından elle indirip `data/raw/`
klasörüne koyabilir, ardından `python scripts/download_data.py --check` ile doğrulayabilirsiniz.

## Depo yapısı

```
├── data_dictionary.md         # veri sözlüğü: ham, türetilmiş ve yardımcı sütunlar
├── scripts/download_data.py   # veriyi indirir ve satır sayılarını doğrular
├── scripts/build_notebooks.py # ortak notebook'ların (1, 2, 3) içeriğini üretir
├── scripts/data_dictionary_values.py # veri sözlüğündeki aralık ve örnekleri üretir (yalnızca eğitim grupları)
├── src/data.py                # yükleme, birleştirme, tekilleştirme, veri denetimi
├── src/features.py            # öznitelik listeleri ve 6 türetilmiş öznitelik
├── src/evaluate.py            # grup bazlı ayrım, CV katmanları, metrikler, eşik seçimi
├── tests/                     # sızıntı korumaları ve ön işleyiciler için testler
├── notebooks/                 # numaralı notebook'lar (adlandırma aşağıda)
├── results/                   # CV katmanları, ÇD skorları, seçilen hiperparametreler
├── reports/                   # Proje Önerisi ve final raporu (PDF), şekiller
└── data/raw, data/processed   # git'e girmez
```

Notebook'lar yazan üyenin adıyla adlandırılır:
`<ÖğrenciAdı>_<ÖğrenciNo>_CyberCloud_FET445_<n>.ipynb`.

## Sonuçların yeniden üretilmesi

Tüm rastgelelik `random_state = 42` ile sabittir. Sırayla çalıştırın:

| # | Notebook | Ne yapar | Süre* |
|---|---|---|---|
| 1 | `RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb` | Veri hazırlığı: doğrulama, kalite kontrolü, türetilmiş öznitelikler, tekilleştirme, grup bazlı ayrım ve CV katmanları | ~1 dk |
| 2 | `RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb` | EDA (hedefle ilişkiler yalnızca eğitim kümesinde) | ~30 sn |
| 3 | `RamazanSanuk_21040301028_CyberCloud_FET445_3.ipynb` | Ortak ön işleme (kategorik kodlama, katman bazlı kontrol) ve temel model (DummyClassifier) | ~5 sn |

\*Sıradan bir dizüstü bilgisayarda. Model notebook'ları eklendikçe tablo güncellenecek.

Notebook'ları komut satırından baştan çalıştırmak için:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_3.ipynb
python scripts/data_dictionary_values.py
```

### Veri hazırlığının özeti

- Ham veri: 1.141.078 kayıt, %15,21 şüpheli; eksik değer ve birebir tekrar yok.
- Satırların %96'sı, 14 öznitelik açısından tekrar. **Ana veri** her (öznitelikler, `sus`)
  birleşimini bir kez içerir: **44.217 satır, %10,00 şüpheli.** Etiketi çelişen 16 grupta iki etiket de korunur.
  Tekilleştirilmemiş veri duyarlılık analizi için saklanır.
- Ayrım ve çapraz doğrulama **öznitelik grubu bazında** yapılır (`StratifiedGroupKFold`); aynı grup asla eğitim ve
  test tarafına birlikte düşmez. Katmanlar `results/group_splits.parquet` dosyasında, bütün modeller bunu kullanır.
- Ana model girdileri 12 sütundur (`MODEL_FEATURES`). `evil`, `hostName`, `timestamp` ve meta sütunlar model girdisi
  değildir; süreç numaraları (`processId`, `parentProcessId`) yalnızca ablation'da denenir (`src/features.py`).
  Sızıntı korumalarının testleri: `python -m unittest discover tests`.
- Katman dosyası notebook'larda yeniden üretilmez: `load_verified_splits()` / `attach_splits()` dosyayı okur ve
  parmak izini doğrular; dosya eksik ya da farklıysa açık hata verir.
- Kategorik kodlama: nadir eşiği en az 20 kayıt; kodlayıcılar her CV katmanında yalnızca eğitim kısmından öğrenir
  (`src/features.py`). Temel model (en sık sınıf) CV PR-AUC ≈ 0,10.
- Tüm sayılar: `results/data_audit.json`, `results/cv/`.

## Ekip çalışma düzeni (GitHub)

- `main` dalı ortak tabandır ve pull request (PR) ile değişir.
- Her üye kendi dalında çalışır (ör. `ece/lr-rf`, `ramazan/dt-hgb`) ve **kendi GitHub hesabından** commit eder.
- PR açıldığında GitHub Actions testleri otomatik çalıştırır (`.github/workflows/tests.yml`). Testler geçmeden PR
  birleştirilmez. PR şablonundaki kontrol listesi doldurulur.
- Ortak katman dosyası (`results/group_splits.parquet`) hiçbir zaman yeniden üretilmez ya da değiştirilmez.
- Final test kümesi yalnızca seçilen modelin son değerlendirmesinde, bir kez kullanılır.

İlk kez başlarken:

```powershell
git clone https://github.com/ramazansanuk/CyberCloud.git
cd CyberCloud
git switch -c ece/lr-rf
```

Çalıştıktan sonra:

```powershell
git add notebooks/<dosya>.ipynb
git commit -m "Kısa açıklama"
git push -u origin ece/lr-rf
```

Ardından GitHub'da **Compare & pull request** düğmesiyle PR açılır. Başkasının değişikliklerini almak için:
`git switch main` ve `git pull`, sonra kendi dalınızda `git merge main`.

## Teslimler

- Proje Önerisi (PDF): `reports/`
- Final raporu (PDF): _hazırlanıyor_
- Sunum videosu: _hazırlanıyor_ (YouTube bağlantısı ve `.mp4`)
