# CyberCloud — Bulut sunucularında hangi süreç olayları şüphelidir?

FET445 Veri Madenciliği (Güz 2026) final projesi. Bulut sunucularından toplanan çekirdek düzeyindeki süreç
kayıtlarında, bir olayın şüpheli (`sus = 1`) olup olmadığını olayın kendi öznitelikleriyle tahmin etmeye
çalışıyoruz. Bu bir **ikili sınıflandırma** problemi. Bir olayın şüpheli olması,
kötü amaçlı olduğunun kesinleştiği anlamına gelmez. Hedefimiz `sus`. `evil` model girdilerine girmez.

## Ekip ve karşılaştırma planı

| Üye | Öğrenci no | İki temel model | İki topluluk modeli | Öznitelik seçimi |
|---|---|---|---|---|
| Ecenur Ünlü | 25040301008 | Lojistik regresyon, GaussianNB | Random Forest, Extra Trees | L1 |
| Ramazan Sanuk | 21040301028 | Karar ağacı, k-NN | HistGradientBoosting (HGB), AdaBoost | Karşılıklı bilgi (MI) |

Her algoritmada önce 12 girdinin tamamını, sonra aynı girdilerden seçilen sütunları karşılaştırıyoruz.
Ortak kukla model `DummyClassifier(strategy="most_frequent")` her olaya en sık sınıfı atıyor.

## Veri

**BETH Dataset** — K. Highnam, K. Arulkumaran, Z. Hanif, N. R. Jennings (2021).
Kaynak: <https://www.kaggle.com/datasets/katehighnam/beth-dataset> · Lisans: **CC0: Public Domain**.

Yalnızca üç etiketli süreç dosyası kullanılır (toplam 1.141.078 kayıt):
`labelled_training_data.csv`, `labelled_validation_data.csv`, `labelled_testing_data.csv`.
Ham veri GitHub'a yüklenmez; aşağıdaki adımlarla indirilir.

Bütün sütunların anlamı, türü, ölçüm düzeyi, eksik değer yüzdesi ve projedeki rolü için bkz. [`data_dictionary.md`](data_dictionary.md).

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
├── scripts/build_notebooks.py # ortak hazırlık notebook'unun içeriğini üretir
├── scripts/data_dictionary_values.py # veri sözlüğündeki aralık ve örnekleri üretir (yalnızca eğitim grupları)
├── src/data.py                # yükleme, birleştirme, tekilleştirme, veri denetimi
├── src/features.py            # girdi kontrolleri, 6 türetilmiş öznitelik, ortak ön işleme
├── src/evaluate.py            # grup bazlı ayrım, CV katmanları, metrikler, eşik seçimi
├── src/selection.py           # katman içinde karşılıklı bilgiyle sütun seçimi
├── src/model_cv.py            # ayar araması, iç doğrulamayla eşik seçimi ve ölçüm
├── src/knn.py, src/adaboost.py # komşu araması, alt örnekleme ve başlangıç ağırlıkları
├── src/compare_cv.py          # kayıt kontrolü ve ortak model seçim kuralı
├── src/team_selection.py      # sekiz modelden bireysel ve ortak seçimlerin hesaplanması
├── src/cv_analysis.py         # permütasyon önemi ve hata incelemesi
├── tests/                     # veri ayrımı, ön işleme, model ve karşılaştırma kontrolleri
├── notebooks/                 # dört notebook (adlandırma ve sıra aşağıda)
├── results/                   # ortak katmanlar, CV kayıtları ve final turundan sonra üye sonuçları
├── reports/                   # Proje Önerisi ve final raporu (PDF), şekiller, denetim kaydı, final test protokolü
└── data/raw, data/processed   # git'e girmez
```

Notebook'lar yazan üyenin adıyla adlandırılır:
`<ÖğrenciAdı>_<ÖğrenciNo>_CyberCloud_FET445_<n>.ipynb`.

## Sonuçların yeniden üretilmesi

Aşağıdaki tablo dört notebook'un çalışma planıdır. Rastgelelik kullanan adımların tohumu 42.
Önce ortak hazırlığı çalıştırın. İki üye daha sonra aynı veriler üzerinde birbirinden bağımsız çalışabilir.

| Sıra | Notebook | Sorumlu | İşlev |
|---|---|---|---|
| 1 | `RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb` | Ramazan, Ece'nin katkısıyla | Veri sözlüğü, kalite, tekilleştirme, katman kontrolü, eğitimde EDA, ortak kodlama kontrolü ve kukla model |
| 2a | `RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb` | Ramazan | MI, DT, k-NN, HGB ve AdaBoost |
| 2b | `EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb` | Ecenur | L1, lojistik regresyon, GaussianNB, Random Forest ve Extra Trees |
| 3 | `EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb` | Ecenur | Yalnızca kayıtlı JSON sonuçlarını okuyarak ekip tablosunu oluşturma |

**Normal çalıştırmada final testi kapalı kalır** (`FINAL_TEST = False`). Üyeler kendi sonuçlarını
ayrı ayrı kaydeder. Ekip notebook'u final tablosu için bu kayıtları okur ve eksik sonuçları belirtir.

### Ramazan'ın sonuçlarını yeniden üretme

Depo kökünde, kurulumda seçtiğiniz Python ortamını etkinleştirin. Jupyter çekirdeğinin de
bu ortamı kullandığını ilk hücrelerdeki sürüm tablosundan kontrol edin. Ham dosyalar ve
`results/group_splits.parquet` hazır olmalı. Aşağıdaki komutlar notebook çıktılarını yerinde
günceller. Ortak hazırlık, işlenmiş veriyi ve kukla model kaydını üretir. İkinci notebook
depodaki dört model kaydını, seçim ve analiz dosyalarını doğrular. Bu altı dosyayı koruyun.

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb
python scripts/data_dictionary_values.py
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb
python -m unittest discover tests -v
```

İkinci notebook'ta arama ve öznitelik önemi hesapları birkaç dakika sürebilir.
Zaman sınırı hücre başınadır. Notebook önce kayıtların aynı çalışmaya ait olduğunu SHA-256
özetleriyle denetler. Eksik dosya veya uyuşmazlık varsa durur. Önce doğru depo sürümünü,
paketleri ve hata mesajında belirtilen dosyayı kontrol edin.

- **§5–6** dört modelin tüm sütunlarla ve MI ile çapraz doğrulama (ÇD) sonuçlarını yeniden
  hesaplar ve `results/cv/` kayıtlarıyla karşılaştırır. Eğitim süreleri çalıştırmalar arasında değişebilir.
- **§7–8** bireysel tercihi [seçim kaydıyla](results/ramazan_cv_selection.json), permütasyon
  önemini ve hata analizini [analiz kaydıyla](results/ramazan_cv_analysis.json) karşılaştırır.
  Tablo 35'teki ek k-NN dengeleme denemesi model seçimine katılmaz.
- **§9** Tablo 36'da ÇD sonuçlarını gösterir. Henüz final kaydı yoksa “Bekliyor” yazar.
  Geçerli bir `results/test/ramazan.json` varsa dört test ölçütünü ve son eğitim süresini
  dosyadan okur. Eksik kalmış bir tur veya tutarsız kayıt varsa uyarıp durur.
- **§10** model kurucularını, ayarları ve eşikleri [sabit kararla](results/ramazan_model_freeze.json)
  karşılaştırır. Baştan sona çalıştırmak final ölçümünü başlatmaz. İki üye de
  [ortak kontrol listesini](reports/final_test_protokolu.md) tamamladıktan sonra Ramazan
  tek seferlik ölçüm için §10.4'teki ayrı onay adımını kullanır.

### Bireysel sonuçlar ve ekip tercihi

Ramazan'ın dört modeli arasında HGB, Ecenur'un dört modeli arasında Extra Trees (ET) seçildi.
Sekiz modelin karşılaştırmasında **ekip tercihi ET** oldu. HGB en yüksek ortalama AP ve F1'i aldı.
Bir standart sapma sınırları uygulandığında RF ve ET de aday kaldı. Sadelik sırasına göre bu iki
model öne çıktı. Aynı bilgisayarda katman başına eğitim süresi ET'de 2,275 sn, RF'de 2,486 sn oldu.
Sonuçlar yalnızca çapraz doğrulamaya aittir. Final testi kapalıdır.

- [Ekip seçim kaydı](results/team_cv_selection.json) her adımın sonucunu ve sekiz modelin ölçütlerini içerir.
- [RF ve ET süreleri](results/rf_et_timing.json) ortak tablo için `models.rf.mean_fit_seconds`
  ve `models.et.mean_fit_seconds` alanlarından okunur. Beş ham süre `fit_seconds` dizisindedir.
- [Bireysel kontrol](reports/ramazan_modelleme_kontrolu.md) ve [protokol §2.3](reports/final_test_protokolu.md)
  kararın gerekçesini ve ölçüm sınırlarını açıklar.

Kayıtlı özetlerden kararı yeniden hesaplamak için `python -m src.team_selection --saved` çalıştırın.
Bu komut Ecenur'un dalına ihtiyaç duymaz. Her iki üyenin CV dosyaları `results/cv/` içinde olduğunda
`python -m src.team_selection` sekiz kaydı doğrulayıp kararları yeniden hesaplar. Ecenur'un dosyaları
ayrıysa `--ece-cv` ile o klasörü gösterin. Yalnızca `--save` eklenirse ekip seçim dosyası güncellenir.
Bu komutlar model eğitmez ve test verisini okumaz.

### Veri hazırlığının özeti

- Ham veri: 1.141.078 kayıt, %15,21 şüpheli; eksik değer ve birebir tekrar yok.
- Satırların %96,13'ü, 14 öznitelik açısından tekrar. **Ana veri** her (14 öznitelik, `sus`)
  birleşimini bir kez içerir: **44.217 satır** (eğitim kümesinde %10,00 şüpheli). Etiketi çelişen 16 grupta iki etiket de korunur.
  Tekilleştirilmemiş veri, ham tekrar sıklıklarını ve sunucu dağılımlarını incelemek için saklanır.
  `n_events` ağırlıklı değerlendirme ve grup bazlı bootstrap [kapsam dışı bırakıldı](reports/final_test_protokolu.md).
- Ayrım ve çapraz doğrulama **öznitelik grubu bazında** yapılır (`StratifiedGroupKFold`); aynı grup asla eğitim ve
  test tarafına birlikte düşmez. Katmanlar `results/group_splits.parquet` dosyasında, bütün modeller bunu kullanır.
- Bu güvence 14 sütun içindir. Model 12 sütun gördüğü için, yalnızca süreç numaralarında ayrışan satırlar modele
  aynı girdi olarak görünür: ana veri 12 sütunda 5.077 farklı girdi; her CV katmanında doğrulama satırlarının ≈ %91'inin
  birebir aynı girdisi eğitimde var. CV sonuçları eşi olan ve olmayan satırlar için ayrıca raporlanır.
- Ana model girdileri 12 sütundur (`MODEL_FEATURES`). `evil`, `hostName`, `timestamp` ve meta sütunlar model girdisi
  değildir; süreç numaraları (`processId`, `parentProcessId`) yalnızca ablation'da denenir (`src/features.py`).
  Sızıntı korumalarının testleri: `python -m unittest discover tests`.
- Katman dosyası notebook'larda yeniden üretilmez: `load_verified_splits()` / `attach_splits()` dosyayı okur ve
  parmak izini doğrular; dosya eksik ya da farklıysa açık hata verir.
- Eğitimde dağılımlar, tekrarlar, Tukey sınırları ve Spearman korelasyonları incelendi.
  Sınırların dışında kalan 5.091 olayın 1.096'sı şüpheli. Bu satırları otomatik silmek eğitimdeki
  şüpheli olayların yaklaşık %31'ini kaybettirecekti. Kayıtlar korundu.
- Veri kalitesi ve sınıf sayıları `results/data_audit.json` dosyasında, kukla model sonuçları
  `results/cv/baseline_dummy.json` dosyasındadır.

### Modelleri nasıl karşılaştıracağız?

1. Aynı beş katmanda her eğitim parçası için ortak ön işlemeyi yeniden öğrenin
   (`make_shared_preprocessor()`). Beş alanda one-hot kodlama ve 20 kayıt eşiği kullanılır.
   `returnValue` için işaretli log ve `stackDepth` için `log1p` uygulanır. Bu ikisiyle `argsNum`
   standartlaştırılır. Dört ikili gösterge korunur. Seçim yapılacaksa ilgili `Pipeline` içinde
   öğrenilir. Sınıf dengesizliği işlemleri yalnızca eğitim parçasında yapılır.
2. Birincil ölçüt **PR-AUC** (Average Precision). Diğer üç ölçüt **F1, recall ve precision**.
   Beş katmanın ortalamasını ve örnek standart sapmasını (`ddof=1`) raporlayın. Karar eşiği,
   değerlendirilen katman dışındaki eğitim skorlarıyla seçilir. Kukla modelde eşik 0,5'tir.
   Bu modelin AP'si 0,09996 ± 0,00005. F1, recall ve precision sıfır.
3. AP ve F1 için sırasıyla birer SS sınırı uygulayın. Birden fazla aday kalırsa
   [protokoldeki](reports/final_test_protokolu.md) sadelik sırasını kullanın.
   RF ile ET son iki adaysa aynı makinedeki ortalama eğitim sürelerini karşılaştırın.
4. Her iki üye de seçimlerini sabitleyip protokolü onayladıktan sonra **tek final turunda**
   kendi dört modelini ve kukla modeli birer kez değerlendirir. Çıktılar
   `results/test/ramazan.json` ve `results/test/ecenur.json` dosyalarına gider.
   Ekip tablosu bu dosyalarla `results/cv/` kayıtlarını okur. Test sonucu seçimi değiştirmez.

Ön denemede farklı bir ayrım kullanıldı. Bugünkü final test satırlarının %79,8'i o denemede
eğitim tarafındaydı. Tasarım kararları üzerindeki olası etki [denetim kaydında](reports/test_bagimsizligi_denetimi.md)
açıklanıyor. Ön deneme puanları ortak tabloya girmez.

## Ekip çalışma düzeni (GitHub)

- `main` dalı ortak tabandır ve pull request (PR) ile değişir.
- Her üye kendi dalında çalışır (ör. `ece/lr-rf`, `ramazan/dt-hgb`) ve **kendi GitHub hesabından** commit eder.
- PR açıldığında GitHub Actions testleri otomatik çalıştırır (`.github/workflows/tests.yml`). Testler geçmeden PR
  birleştirilmez. PR şablonundaki kontrol listesi doldurulur.
- Ortak katman dosyası (`results/group_splits.parquet`) hiçbir zaman yeniden üretilmez ya da değiştirilmez.
- Birleştirme öncesinde [final test protokolünün](reports/final_test_protokolu.md) kontrol listesini
  gözden geçirin. Olağan geliştirme sırasında yalnızca eğitim katmanlarıyla çalışın.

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
