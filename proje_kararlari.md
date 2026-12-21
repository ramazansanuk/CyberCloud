# CLAUDE.md — CyberCloud · FET445 Veri Madenciliği Final Projesi

Bu dosya projenin tek doğruluk kaynağıdır. Kararlar, Ece'nin hazırladığı ve teslim edilen **Proje Önerisi**ne
(`CyberCloud_FET445_ProjectOutline`) dayanır. Daha önce hazırlanan alternatif taslak
(`Veri_Madenciligi_Final_Projesi_BETH.docx`: Decision Tree + Random Forest, "Senaryo A/B") **iptal edilmiştir,
kullanma.** Yalnızca aşağıda "doğrulanmış" diye işaretlenen sayı ve kaynaklar o çalışmadan alınmıştır.

---

## 1. Proje kimliği

| Alan | Değer |
|---|---|
| Ders | Veri Madenciliği (FET445), Güz 2026 |
| Ekip adı | CyberCloud |
| Üye 1 | Ecenur Ünlü — 25040301008 |
| Üye 2 | Ramazan Sanuk — 21040301028 |
| GitHub | https://github.com/ramazansanuk/CyberCloud (public, README + Python .gitignore ile açıldı) |
| Veri seti | BETH Dataset — https://www.kaggle.com/datasets/katehighnam/beth-dataset — Lisans: **CC0: Public Domain** (Kaggle'da kullanıcı doğruladı) |
| Rota | Sınıflandırma (ikili) |
| Proje başlığı | Bulut sunucularında hangi süreç olayları şüphelidir? |

**Araştırma sorusu (öneriden):** Bulut sunucularından toplanan çekirdek düzeyindeki süreç kayıtlarında, bir olayın
şüpheli olup olmadığı olayın kendi öznitelikleriyle tahmin edilebilir mi? Yanıt, güvenlik ekiplerinin (SOC) hangi
alarmları önce inceleyeceğine karar vermesinde kullanılabilir.

---

## 2. Veri — doğrulanmış bilgiler

Kaynak: Highnam vd. 2021 (CAMLIS, Tablo 2 ve 6) + Kaggle sayfası. Satır sayılarını indirmeden sonra **kodla yeniden doğrula**.

| Dosya | Kayıt | Sunucu | sus = 1 | evil = 1 |
|---|---|---|---|---|
| `labelled_training_data.csv` | 763.144 | 8 | 1.269 (%0,17) | 0 |
| `labelled_validation_data.csv` | 188.967 | 4 | 786 (%0,42) | 0 |
| `labelled_testing_data.csv` | 188.967 | 1 | 171.459 (%90,73) | 158.432 (%83,84) |
| **Toplam** | **1.141.078** | **13** | **173.514 (%15,21)** | 158.432 |

- **Kodla doğrulandı (02.12.2026):** dosya bazındaki tüm sayılar eşleşiyor. Birleşik veride **12 farklı `hostName`
  değeri** var: `ubuntu` adı hem training hem validation dosyasında geçiyor. Bu, iki dosyadaki kayıtların aynı
  fiziksel/sanal sunucudan geldiğini kanıtlamaz; makaledeki 13 sunucu sayısıyla çelişki olarak yorumlanmaz.
- Tüm veri setinde 8.004.918 olay ve 23 honeypot var. Projede yalnızca yukarıdaki üç etiketli **süreç** dosyası kullanılır; DNS dosyaları kapsam dışıdır.
- Test dosyası, saldırıya uğramış **tek bir sunucudan** gelir. Şüpheli kayıtların %98,8'i bu sunucudadır.
- `evil = 1` olan her kayıt aynı zamanda `sus = 1`'dir (sus = 0 ve evil = 1 kombinasyonu yoktur).
- Hedef: `sus` (1 = şüpheli, pozitif sınıf). Birleşik veride oran ≈ %15,2 → çoğunluk sınıfı ≈ %84,8.
- PR-AUC'nin "beceri yok" referansı, pozitif oranına eşittir: ≈ 0,15.

**16 sütun (dosya sırası):** `timestamp, processId, threadId, parentProcessId, userId, mountNamespace, processName,
hostName, eventId, eventName, stackAddresses, argsNum, returnValue, args, sus, evil`

- `userId` < 1000: işletim sistemi kullanıcısı; ≥ 1000: harici kullanıcı.
- `returnValue`: negatif = hata, 0 = başarı, pozitif = başarı + ek bilgi.
- `eventName`, `eventId` ile birebir eşleşir; ikisinden yalnızca biri modele girer.
- `userId` ≥ 1000 olan tüm kayıtlarda `mountNamespace` = 4026531840'tır.

**Veri edinme:** `python scripts/download_data.py` (yalnızca üç etiketli dosyayı indirir ve sayıları doğrular).
kaggle 2.x kullanılır: kimlik için `kaggle auth login` ya da `~/.kaggle/access_token` (eski `kaggle.json` değil).
Dosyalar `data/raw/` klasörüne açılır. Ham CSV'ler **GitHub'a yüklenmez**:
GitHub 100 MB üstü dosyaları reddeder; README'de indirme talimatı yeterlidir.

---

## 3. Kesinleşmiş kararlar (Proje Önerisi)

### 3.1 Öznitelikler: 14 ham + 6 türetilmiş
| Tür | Sayı | Sütunlar |
|---|---|---|
| Sayısal | 2 + 1 | argsNum, returnValue; türetilmiş: **stackDepth** (= stackAddresses listesinin uzunluğu) |
| Kategorik | 9 + 1 | processId, threadId, parentProcessId, userId, mountNamespace, processName, hostName, eventId, eventName; türetilmiş: **returnSign** (returnValue'nun işareti: −1 / 0 / 1) |
| İkili | 0 + 4 | türetilmiş: **isOSProcess** (processId ∈ {0,1,2}), **isOSParent** (parentProcessId ∈ {0,1,2}), **isSystemUser** (userId < 1000), **isDefaultMount** (mountNamespace == 4026531840) |
| Tarih / metin / diğer | 3 | timestamp, args, stackAddresses |
| Hedef | 1 | sus |

**Karar (12.12.2026; Ece önerdi, Ramazan onayladı):** `processId` ve `parentProcessId` **ana modele girmez.** 14 sütun
(`FEATURES`) tekilleştirme ve grup anahtarı olarak kalır (katman dosyası buna bağlı); ana model girdileri
`MODEL_FEATURES` = 12 sütun. Gerekçe: 0, 1, 2 dışındaki numaralar süreç açılırken verilir; olayın değil oturumun
etiketidir. Anlamlı kısmı `isOSProcess` / `isOSParent` ile modelde. Numaralı modeller yalnızca ablation. Öneriden
sapma olarak raporlanır; karar Ece'nin ön denemesinde doğdu (denetim kaydı) ve yeni skorlara bakılarak geri alınmaz.
**Sonucu (ölçüm 12.12.2026, notebook §2.5 ve §3.2):** tekilleştirme ve grup ayrımı 14 sütunla, model 12 sütunla
çalışır. Ana verinin 44.217 satırı 12 sütunda yalnızca 5.077 farklı girdi; her CV katmanında doğrulama satırlarının
≈ %91'inin birebir aynı girdisi eğitimde var (etiketsiz sayım). Eğitimde 128 girdi (10.781 satır, %30,5) iki etiketle
görülüyor. Grup ayrımı aynı **model girdisinin** iki tarafa düşmesini engellemez → CV sonuçları eşi olan / olmayan
satırlar için ayrıca raporlanır; sınırlılık (rapor §8.1, §10.2). Ayrım ve karar değişmez.

### 3.2 Dışarıda bırakılacak sütunlar
- **evil: hiçbir zaman kullanılmaz.** Doğrudan sızıntıdır; evil = 1 olan her kayıt sus = 1'dir.
- **threadId** (rastgele kimlik) ve **args** (yapılandırılmamış liste) kullanılmaz. stackAddresses yalnızca stackDepth türetmek için kullanılır.
- **hostName ve timestamp ana modele girmez.** Sunucu kimliği taşırlar: şüphelilerin %98,8'i tek sunucudan (testing
  dosyası) gelir. Bu iki sütun yalnızca **ek deneme (ablation)** olarak raporlanır.
  ⚠ Öneri metnindeki "yalnızca hostName ile F1 ≈ 0,95 (precision ≈ 0,907, recall ≈ 0,988)" sayısının kaynağı
  **belirsiz**; doğrulanmış bulgu olarak **kullanılmaz** (bkz. `reports/test_bagimsizligi_denetimi.md`).
- **processName** eklenip çıkarılarak denenir (ablation).
- **processId / parentProcessId** ana modele girmez (§3.1 kararı); yalnızca ablation (`ablation_inputs(add=PROCESS_ID_FEATURES)`).

### 3.3 Modeller ve sorumlular
| Model | sklearn | Neden | Sorumlu |
|---|---|---|---|
| Temel model | `DummyClassifier(strategy="prior")` (ekip kararı 12.12.2026; önceki `most_frequent` ile skorlar aynı) | Referans noktası | Ortak |
| Lojistik regresyon | `LogisticRegression` | Doğrusal, hızlı, yorumlanabilir | **Ece** |
| Karar ağacı | `DecisionTreeClassifier` | Okunabilir kurallar | **Ramazan** |
| Random forest | `RandomForestClassifier` | Doğrusal olmayan ilişkiler; öznitelik önemi | **Ece** |
| Gradient boosting | `HistGradientBoostingClassifier` | Tablo verisinde genelde en güçlü; hızlı | **Ramazan** |

Ortak işler: veri hazırlığı ve EDA. Yönerge, sınıflandırmada **k-NN, lojistik regresyon ve karar ağacından en az
ikisinin** karşılaştırılmasını ister. LR ve DT bu şartı karşılar; RF ve HGB ek modellerdir. **LR ya da DT'yi çıkarma.**

### 3.4 Veri hazırlığı
- Üç CSV birleştirilir (kaynak dosya sütunu eklenir). Gerekçe: şüpheli olaylar neredeyse yalnızca test dosyasındadır.
- Yinelenen kayıtlar **ayrımdan önce** tekilleştirilir. **Karar (02.12.2026, Ramazan):** ana veri = 14 model
  özniteliği + `sus` birleşimine göre tekilleştirme; etiketi çelişen gruplarda iki etiket de korunur (keyfi seçim yok);
  tekilleştirilmemiş veri (`full.parquet`) duyarlılık analizi için saklanır. Sayılar: §7 ve `results/data_audit.json`.
- İkili öznitelikler makaledeki eşlemelerle türetilir (§3.1).
- Sık kategoriler one-hot kodlanır (nadir olanlar "diğer" grubuna toplanır); sayısal öznitelikler ölçeklenir.
  **Karar (12.12.2026, Ece onayladı):** modele özel ön işleme (kodlama, ölçekleme, dönüşüm) ortak değildir; model
  sahiplerinin notebook'larında yapılır. Ortak olanlar: veri hazırlığı, tekilleştirme, katmanlar ve nadir eşiği
  (`MIN_FREQUENCY = 20`). `src/features.py` içindeki kodlayıcılar kullanılabilir.
- Dengesizlik için `class_weight` kullanılır.
- **Veriden öğrenilen her adım** (kodlama, ölçekleme, atama) bir `Pipeline` / `ColumnTransformer` içinde olur ve her çapraz doğrulama katmanında yalnızca eğitim kısmından öğrenilir.

### 3.5 Değerlendirme protokolü
1. Veri tabakalı olarak **%80 eğitim / %20 test** ayrılır (`stratify=sus`).
   **Protokol uyarlaması (02.12.2026):** ayrım ve CV satır bazında değil **`feature_group` bazında** yapılır
   (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`; ilk katman = test, eğitimde ikinci bir 5 katlı
   StratifiedGroupKFold = CV). Gerekçe: çelişkili etiketli grupların iki satırı ve tam verideki tekrarlar asla iki
   tarafa bölünmesin. Katmanlar `results/group_splits.parquet` dosyasında (depoya girer); `src/evaluate.py`
   üzerinden okunur. Ana veride test 8.843 satır, eğitim 35.374 (3.536 sus); her CV katmanında oran ≈ %10,0. (12.12.2026'dan beri
   notebook final test için yalnızca satır sayısı yazdırır.)
   Ana verideki pozitif oran ≈ %10 olduğu için PR-AUC "beceri yok" referansı ≈ **0,10**'dur (önerideki 0,15 değil).
2. Test kümesi **en sonda, bir kez** kullanılır. Öneri: yalnızca seçilen model. **Ekip kararı (12.12.2026):** dört
   model ve temel model aynı tek değerlendirmede raporlanır; seçim önceden CV ile yapılır ve test sonucuna göre
   değişmez. Öneriden değişiklik olduğu için **hocanın teyidi bekleniyor**; protokol: `reports/final_test_protokolu.md`.
3. Hiperparametreler eğitim kümesinde **5 katlı tabakalı çapraz doğrulama** ile seçilir. Süre uzarsa arama bir alt örneklem üzerinde yapılır, seçilen ayarlarla tüm eğitim kümesinde yeniden eğitilir.
4. **Bütün modeller aynı katmanları** kullanır: katman indekslerini bir kez üret ve kaydet.
5. Metrikler: **PR-AUC (birincil)**, F1 ve recall; şüpheli sınıf için, **ortalama ± standart sapma** olarak raporlanır. Accuracy tek başına başarı ölçütü değildir.
6. Karar eşiği, çapraz doğrulama (out-of-fold) tahminlerinden seçilir ve test kümesinde değiştirilmez.

### 3.6 Başarı ölçütü (modellemeden önce sabitlendi)
- PR-AUC temel modelin (≈ 0,15) açıkça üzerinde olmalı. (Ölçüt değişmedi; tekilleştirme sonrası temel modelin
  gerçek değeri ≈ 0,10, raporda bu sayı kodla hesaplanıp verilir.)
- Şüpheli sınıfta F1 ≥ 0,80.

### 3.7 Riskler ve planlanan önlemler
| Risk | Önlem |
|---|---|
| Saldırılar tek sunucudan geliyor; skorlar iyimser olabilir | hostName'li / hostName'siz karşılaştırma; sınırlılık olarak raporlama |
| Yinelenen satırlar skorları şişirebilir; büyük veri yavaş | Ayrımdan önce tekilleştirme; hiperparametre aramasını örneklem üzerinde yapma |
| Sınıf dengesizliği (%15,2) | class_weight; PR-AUC ve F1 |

---

## 4. Yönerge ve şablon kuralları (uyulması zorunlu)

- **Sızıntı:** test kümesi bir kez kullanılır; ön işleme Pipeline içinde yapılır; evil, hostName ve timestamp ana modele girmez.
- **Final test bağımsızlığı (denetim 03.12.2026, `reports/test_bagimsizligi_denetimi.md`):** doğru ifade
  "mevcut kodda testle eğitim veya performans değerlendirmesi görülmedi; kararlar üzerindeki tüm etkiler kesin
  doğrulanamıyor". Tekilleştirme politikası ve grup bazlı ayrım tüm verinin etiket özetleri görüldükten sonra seçildi
  → yöntemsel sınırlılık (rapor §6.1, §8.1, §10.2). Çelişki politikası etiketi **kullanır** (tekilleştirme
  `(öznitelikler, sus)` ile); doğru ifade: "çelişkili gruplarda bir etiket keyfi seçilmeden iki etiket de korunuyor".
  Bundan sonra hedef etiketli her analiz yalnızca eğitim gruplarında yapılır; test ayrımı ve CV katmanları değişmez.
- **Adil karşılaştırma:** temel model zorunludur; tüm modeller aynı katmanları kullanır; sonuçlar ortalama ± standart sapma ile verilir. Bir model diğerinden ancak fark standart sapmadan büyükse "daha iyi" denir.
- **Katkı görünürlüğü:** her üye en az bir model geliştirir. Her üye **kendi notebook'larını kendi GitHub hesabından** commit eder.
- **Final raporu:** final şablonuyla (`Veri_Madenciligi_Final_Projesi_Sablonu.docx`), kaynakça ve ekler hariç **6–10 sayfa** olur. Mavi yer tutucular doldurulur; gri yönlendirme metinleri, "Bu şablon nasıl kullanılır" sayfası ve kontrol listesi sayfası teslimden önce silinir.
- **Kaynakça:** IEEE stili, metinde ilk geçiş sırasıyla numaralanır; dört yazarlı kaynaklarda tüm yazarlar yazılır.
- **Şekil ve tablolar:** numaralı alt yazı ve tek cümlelik yorumla verilir.
- **Video:** en fazla 10 dakika, `.mp4` + YouTube bağlantısı.
- **GitHub deposu tüm teslimleri içerir:** rapor PDF'leri, notebook'lar, README, verinin nasıl edinileceğine dair talimat, video veya bağlantısı.
- **Dosya adı:** `<ÖğrenciAdı>_<ÖğrenciNo>_CyberCloud_FET445_<Teslim>.pdf`; Türkçe karakter ve boşluk kullanılmaz (ör. `RamazanSanuk_21040301028_CyberCloud_FET445_ProjectOutline.pdf`). **Her üye ALMS'ye ayrı yükler**; yalnızca ALMS'deki dosyalar geçerlidir.
- **Final şablonunun bölümleri:** Kapak/Ekip · 1 Problem tanımı [Ö] · 2 Proje yönetimi (zaman çizelgesi, roller, teslimler) · 3 İlgili çalışmalar · 4 Veri [Ö] · 5 EDA · 6 Veri hazırlığı · 7 Yöntemler [Ö] · 8 Değerlendirme [Ö] · 9 Sonuçlar (ÇD + test tablosu, hata analizi, yorumlama) · 10 Tartışma (bulgular, sınırlılıklar, riskler) · 11 Yeniden üretilebilirlik · 12 Sonuç · Kaynakça · Ekler.
- **Değerlendirme ölçütleri:** problem tanımı ve verinin anlaşılması %15 · veri hazırlığı ve gerekçeli öznitelik
  seçimleri %20 · yöntemler ve uygulama %20 · değerlendirme ve adil karşılaştırma %25 · yorumlama, görselleştirme ve
  sınırlılıklar %10 · yeniden üretilebilirlik ve raporlamanın açıklığı %10.
- **Notebook adları (yönerge):** `<ÖğrenciAdı>_<ÖğrenciNo>_CyberCloud_FET445_<n>.ipynb`, yazan üyenin adıyla,
  her üye kendi numarasıyla (ör. `RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb`). §6'daki `01_…` adları
  yalnızca içerik planıdır. Video: `…_FET445_Presentation.mp4`; rapor: `…_FET445_ProjectReport.pdf`.
- **ALMS:** tüm teslimler **tek bir ZIP** içinde, her üye ayrı ayrı yükler.
- **Kapak:** GitHub ve YouTube bağlantıları kapak sayfasına yazılır; video depoya da `.mp4` olarak konur
  (100 MB altı ya da Git LFS).
- **Yönergeden ek kurallar:** hedefi sızdıran sütunlar raporda açıkça ele alınır (`evil`); hassas öznitelik yoksa
  §4.4'te bir cümleyle belirtilir; işe yaramayan denemeler de raporlanır.
- **Şablondan ek ayrıntılar:** §3.3 boşluk ve katkı (literatür çoğunlukla gözetimsiz; biz gözetimli, sızıntı
  kontrollü, hostName ablation'lı karşılaştırma yapıyoruz) · §4.2 öznitelik tablosu (tür, birim/aralık, açıklama)
  · §5.3 karşılıklı bilgi · §6.5 öznitelik seçimi kullanılmadıysa gerekçesi · §7.3 arama aralıkları ve seçilen
  değerler · §9.1 tabloda test sütunu yalnızca seçilen modelde dolu; dört modelin test sonuçları ayrı tabloda (hoca onaylarsa;
  bkz. §5.3 ve final test protokolü) · §11.1 Python sürümü,
  donanım, çalışma süresi.

---

## 5. Açık kararlar (uygulamadan önce ekibe sor)

1. ~~**Tekilleştirme kapsamı.**~~ **Kapandı (02.12.2026):** (b) ana veri, tekilleştirilmemiş veri duyarlılık analizi
   (bkz. §3.4). (a) zaten 0 satır siliyor. Ece onayladı (12.12.2026).
5. **hostName / timestamp ablation tasarımı.** Ana veride bir satır birden fazla sunucudan gelebildiği için bu
   sütunlar ana veride yok. Seçenekler: ablation'ı tam veride (aynı grup katmanlarıyla) yapmak ya da hostName'i de
   anahtara katan ayrı bir tekilleştirilmiş veri üretmek. Model aşamasından önce karar ver.
6. **Duyarlılık analizinin tasarımı ve yorumu.** Aynı grup katmanları tam veriye uygulanınca eğitim gruplarında
   sus ≈ %17,8 çıkıyor; aynı grupların tekilleştirilmiş hâlinde %10,0 (sık tekrarlanan gruplar yüzünden). Ana veri ile tam verinin ağırlıkları ve pozitif oranları
   farklı olduğundan skor farkı doğrudan "tekrarlar skoru şişiriyor" diye **yorumlanmaz**. Tasarım (ortak hazırlık notebook'u §2.4):
   değerlendirme sabit, yalnızca eğitim değişir — A: tekilleştirilmiş eğitim satırları, B: aynı grupların
   tekilleştirilmemiş eğitim satırları; aynı katmanlar ve hiperparametreler; ikisi de aynı değerlendirme satırlarında
   (i) ağırlıksız ve (ii) `n_events` ağırlıklı puanlanır; her tabloda değerlendirme kümesinin pozitif oranı verilir.
   Sonuç üretilene kadar "tekrarlar skoru şişirir" yalnızca risk olarak yazılır.
   **Ertelendi (02.12.2026, ekip kararı):** model notebook'ları hazır olunca, önce eğitim içindeki CV'de yapılacak;
   duyarlılık analizi final testte yapılmaz; final test yalnızca protokoldeki tek değerlendirmede kullanılır.
7. **Sızıntı korumaları (Codex incelemesi, 02.12.2026; güncelleme 12.12.2026):** `model_inputs()` izin listesiyle
   çalışır (MODEL_FEATURES dışı her sütun, süreç numaraları dahil, reddedilir); ablation yalnızca
   `ablation_inputs(drop, add)` ile (add ⊆ {processId, parentProcessId, hostName, timestamp});
   `cv_folds()` test satırlarını, 0–4 dışı ve eksik katmanları reddeder.
   **Katman dosyası koruması (12.12.2026):** notebook'lar ayrımı üretmez, `load_verified_splits()` /
   `attach_splits()` ile okur (dosya parmak izi `ac279649…`, grup kümesi, grup eşleme izi `c53f6059…`); dosya eksik
   ya da kontrol başarısızsa açık hata; `save_splits()` üzerine yazmaz. Neden: scikit-learn 1.6.1 aynı girdiyle farklı
   ayrım üretti (Ece'nin ön denemesi; denetim kaydı). Testler: `python -m unittest discover tests` (GitHub Actions
   her PR'da çalıştırır).
2. ~~**Kategorik kodlama ayrıntısı.**~~ **Kapandı (02.12.2026, Ramazan; 12.12.2026'da Ece onayladı):** nadir eşiği
   `MIN_FREQUENCY = 20` (her katmanın eğitim kısmında < 20 → nadir; nadirler tek kod/sütun). Görülmemiş değerin
   kodlanışı kodlayıcıya göre değişir: LR'de o katmanda "infrequent" sütunu varsa ona, yoksa sütunun bütün one-hot
   değerleri 0; DT/RF'de `processName` −1, diğer kategorikler ham (nadir eşiği yok); HGB'de NaN → eksik kutusu
   (notebook §3.8, `tests/test_preprocessing.py`). **12.12.2026:** kodlama
   ortak değil, model sahibinin notebook'unda yapılır; aşağıdaki hazır kodlayıcılar `src/features.py` içinde durur ve
   kullanılabilir. Pipeline'da kullanılırlar ve her katmanda yalnızca eğitimden öğrenirler:
   - LR: `make_linear_preprocessor()` — one-hot (userId, mountNamespace, eventId, returnSign, processName),
     sayısallar StandardScaler, ikililer olduğu gibi; processId/parentProcessId ablation girdisinde olsa bile atılır.
   - DT/RF: `make_tree_preprocessor()` — sayısal kimlikler ham, processName sıra kodu (bilinmeyen −1).
     **Kimlik numaraları ve sıra kodları yapay bir sıralama oluşturur**; ağaç kuralları ve safsızlık önemi
     yorumlanırken bu sıra anlamlı sayılmaz (rapor §6.3, §9.3).
   - HGB: `make_hgb_preprocessor()` + `HistGradientBoostingClassifier(categorical_features=HGB_CATEGORICAL)` —
     kategorik sütunlar açıkça belirtilir, bilinmeyen → eksik kutusu, `CategoryLimitCheck` her katmanda sınırı (254)
     denetler; processId/parentProcessId yalnızca ablation'da, sayısal.
   Dayanak kardinalite tablosu (yalnızca eğitim, etiketsiz): ortak hazırlık notebook'u §3.8. Katman bazlı kodlayıcı
   tablosu ortak notebook'tan çıkarıldı (12.12.2026); model notebook'larında gösterilir. Testler: `tests/test_preprocessing.py`.
3. **Test kümesinde yalnızca seçilen model mi, tüm modeller mi?** **Ekip kararı (12.12.2026, Ece onayladı):** dört
   model ve temel model; seçim önceden CV ile, ayarlar ve eşikler önceden sabit. Öneriden değişiklik → **hocanın
   teyidi bekleniyor.** Hoca onaylamazsa yalnızca seçilen model. Protokol taslağı: `reports/final_test_protokolu.md`
   (eşitlikte seçim kuralı, eşik kuralı, `n_events` ağırlıklı sonuç ve belirsizlik gösterimi açık).
4. **Öneride olmayan ek analiz:** orijinal ayrımla (eğitim + doğrulama → test dosyası) görülmemiş sunucuya genelleme testi. Sadece ekip onaylarsa yap.
8. ~~**Kodlama karşılaştırması (one-hot ve sıra kodu) DT'de.**~~ **Kapandı (12.12.2026, Ece onayladı):** Ramazan'ın
   DT notebook'unda, yalnızca CV'de yapılır. Ablation'lar ve diğer ek denemeler de yalnızca CV'de.

---

## 6. Uygulama kuralları (Claude Code için)

- Her yerde `random_state = 42`. Kütüphane sürümleri `requirements.txt` dosyasında sabitlenir: pandas, numpy, scikit-learn, matplotlib, seaborn, pyarrow, kaggle.
- CSV'leri `usecols` ve uygun `dtype` ile oku (args ve stackAddresses büyük metin alanlarıdır). İşlenmiş veriyi `data/processed/*.parquet` olarak kaydet.
- **Sonuç uydurma.** Rapora yalnızca kodun ürettiği sayıları yaz. Bilinmeyen değerler için yer tutucu bırak.
- Yeni bir modelleme kararı (öznitelik ekleme, metrik değiştirme, test kümesini erken kullanma) öneriyle çelişiyorsa uygulamadan önce sor.
- Rapor metni Türkçe yazılır ve sayılarda Türk biçimi kullanılır (1.141.078; %15,21; 0,85). Kod tanımlayıcıları öneri ile aynı adları kullanır (isOSProcess, returnSign, stackDepth vb.).
- Ham veri, kaggle.json veya kimlik bilgisi asla commit edilmez. `.gitignore` dosyasına `data/raw/`, `data/processed/` ve `*.csv` ekle.

- Ortam: Python 3.13; venv (depo kökünde `.venv`, git'e girmez) ya da Anaconda olabilir. **Şart:** paket sürümleri
  `requirements.txt` ile aynı. (Ece'nin ön denemesindeki ayrım farkı sürüm farkından çıktı; denetim kaydı.)
- **Ekip çalışma düzeni (12.12.2026):** `main` ortak taban; her üye kendi dalında (ör. `ece/lr-rf`,
  `ramazan/dt-hgb`) kendi hesabından commit eder ve PR açar. PR'da GitHub Actions testleri çalıştırır
  (`.github/workflows/tests.yml`); PR şablonu `.github/pull_request_template.md`. Birleştirmeden önce Claude Code ile
  dal incelenir (testler, katman dosyası, final test kullanımı).

### Depo yapısı (iskelet kuruldu; notebook adları yukarıdaki yönerge kuralına göre verilir)
```
CyberCloud/
├── README.md                  # özet, ekip, veri indirme, çalıştırma sırası
├── requirements.txt
├── data_dictionary.md         # veri sözlüğü (taslak hazır, 03.12.2026)
├── scripts/download_data.py   # Kaggle API ile indirme + satır sayısı kontrolü
├── scripts/build_notebooks.py # ortak hazırlık notebook'unun içeriği (--md-only: yalnızca metin)
├── scripts/data_dictionary_values.py  # sözlükteki aralık/örnekler, yalnızca eğitim grupları
├── tests/                     # sızıntı korumaları, ön işleyiciler, katman dosyası koruması
├── .github/                   # Actions (testler) ve PR şablonu
├── src/
│   ├── data.py                # yükleme, birleştirme, tekilleştirme
│   ├── features.py            # türetilmiş 6 öznitelik, ColumnTransformer
│   └── evaluate.py            # ortak split, kaydedilmiş CV katmanları, metrikler, eşik seçimi
├── notebooks/                 # dört notebook (karar 12.12.2026, Ece onayladı)
│   ├── RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb  # ortak hazırlık: veri sözlüğü, kalite, tekilleştirme,
│   │                                                       #   katmanlar (okunur), EDA (eğitim grupları), temel model
│   ├── RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb  # Ramazan: kendi ön işlemesi, DT, HGB
│   ├── EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb    # Ece: kendi ön işlemesi, LR, RF
│   └── EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb    # Ece: dört modelin karşılaştırılması ve final test
├── reports/                   # Proje Önerisi PDF, final raporu PDF, şekiller, denetim kaydı, final test protokolü
└── data/raw/, data/processed/ # git'e girmez
```

---

## 7. Durum ve sıradaki işler

### Yapılanlar
- [x] Veri seti seçildi; lisans doğrulandı (CC0).
- [x] Proje Önerisi hazırlandı ve düzeltildi. PDF'ler iki üyenin adıyla oluşturuldu; ALMS teslim tarihi 27.11.2026.
- [x] GitHub deposu açıldı: `ramazansanuk/CyberCloud`.

- [x] Öneri PDF'i iki üye tarafından ALMS'ye yüklendi.
- [x] Ece collaborator davetini kabul etti.
- [x] Depo iskeleti, `requirements.txt`, README, `scripts/download_data.py` (dal: `setup/repo-skeleton`).
- [x] Ece'nin ön deneme dosyaları incelendi (12.12.2026): ayrımı farklı çıktı (scikit-learn 1.6.1), ortak final testin
  %79,8'i ön denemenin eğitim tarafındaydı → denetim kaydına sınırlılık olarak eklendi. Ön deneme sayıları final
  tablolara girmez; LR/RF ortak katmanlarda ve ortak sürümlerle yeniden çalıştırılacak.
- [x] Katman dosyası koruması ve testleri (12.12.2026); numarasız ana model kararı koda işlendi (`MODEL_FEATURES`).
- [x] Ortak çalışma GitHub'a taşındı (12.12.2026): `main` + üye dalları + PR + Actions testleri.
- [x] Ortak hazırlık notebook'u birleştirildi (12.12.2026; henüz commit edilmedi, Codex kontrolü bekliyor): eski
  Ramazan_1–3 tek notebook'ta; veri sözlüğü başta (1. hafta lab düzeni); Ece'nin sürüm hücresi, sözlük tablosu,
  değer aralığı kontrolü, "rutin işlem" gözlemi, argsNum/returnSign şekli ve türetilmiş öznitelik ortalamaları
  katkı notuyla, yalnızca eğitim gruplarında; modele özel kodlama bölümleri çıkarıldı; temel model `prior`.
  Eski `_2` (EDA) ve `_3` (temel model + ortak ön işleme) silindi (git geçmişinde duruyor); `_2` adı DT/HGB'ye geçer.
- [x] Final test protokolü taslağı: `reports/final_test_protokolu.md` (ekip ve hoca onayı bekliyor).

### Doğrulanması gerekenler (kullanıcıya sor)
- [ ] Öneri PDF'i depoya (`reports/`) yüklendi mi? (Şablon §11.2 bunu istiyor.)
- [x] Ortak işlerin ve notebook'ların dağılımı Ece ile onaylandı (12.12.2026; aşağıda).

### Teslim tarihi ve takvim
**Final teslimi: 05.01.2027.** 13. hafta ilerleme geri bildirimi ≈ 14–20 Aralık: çalışan veri hazırlığı, EDA ve
en az bir model notebook'u götürülür.

### İş dağılımı
**Güncel plan (12.12.2026, Ece onayladı):** dört notebook (bkz. §6 depo yapısı).
- **Ramazan:** `src/` (data, features, evaluate), `Ramazan_1` = ortak hazırlık (Ece'nin katkısıyla; birleştirildi),
  `Ramazan_2` = kendi ön işlemesi + karar ağacı + HGB (+ DT'de one-hot / sıra kodu karşılaştırması, yalnızca CV).
  Rapor §2, §5, §6, §7 (DT/HGB), §8, §11.
- **Ece:** `Ece_1` = kendi ön işlemesi + lojistik regresyon + random forest; `Ece_2` = dört modelin karşılaştırılması
  ve final test (ÇD tablosu, ablation sonuçları, tek seferlik test, önem, hata analizi). Rapor §1, §3, §4, §7 (LR/RF), §9.
  Rapor bölüm dağılımı eski plandan; yeni notebook düzenine göre ekipçe teyit edilmeli.
  Not (03.12.2026): `data_dictionary.md` taslağı Claude Code ile hazırlandı (değerler `scripts/data_dictionary_values.py`,
  yalnızca eğitim grupları). Ece'nin gözden geçirmesi ve bu işin kimde kalacağı ekipçe netleştirilmeli.
- **Ortak:** §10, §12, kapak, video, ZIP.

### Ortak bölümün kesin sonuçları (kodla üretildi: `results/data_audit.json`)
- Ham: 1.141.078 kayıt, 173.514 sus (%15,21); eksik/boş hücre 0; 16 sütunda birebir tekrar 0
  (args ve threadId hariç 14 sütunda 1).
- 14 öznitelikle 44.201 farklı grup (1.096.877 tekrar, %96,13). 16 grupta etiket çelişkisi (ham 60 kayıt).
- **Ana veri: 44.217 satır, 4.420 sus (%10,00).** Boş stack listesi 843.018 satır.
- Önceki 39.060 ön bakışı hataydı: stackDepth virgül sayılarak hesaplanmış, `[]` = 1 sayılmıştı.
- EDA (03.12.2026: hedef etiketli tüm EDA yalnızca eğitim gruplarında): `userId` ≥ 1000 kayıtların tamamı (2.530) şüpheli; `tsm` ve `sh` süreçleri %100 şüpheli;
  karşılıklı bilgide ilk sıralar parentProcessId, processName, userId. Dolaylı "saldırı kimliği" riski → §10.2.
- **Etiketleme kuralı (makale, dipnot 3–4):** etiketler tek bir değerlendiricinin; honeypot'ta her harici kullanıcı
  trafiği şüpheli sayılmış. `userId` ≥ 1000 → %100 şüpheli bulgusu bu kuralla uyumlu: `userId`/`isSystemUser` sinyalinin
  bir kısmı etiket tanımından gelebilir. Sınırlılık olarak yazılır (rapor §5, §10.2); öznitelik kararı değişmedi.
- EDA ek bulgusu (12.12.2026, eğitim grupları): tekrarlı veride şüphelilerin %87,8'i 3 argümanlı, %87,5'i hatayla
  dönüyor; tekil veride %32,3 ve %9,2 (hata yönü tersine dönüyor). Neden: `tsm`'nin `connect` çağrısına ait tek bir
  14 öznitelik birleşimi (returnValue −114) ham veride 142.401 kayıt = tekrarlı eğitim şüphelilerinin %84,7'si; ana
  veride tek satır. `ip-10-100-1-217` dışındaki 1.633 şüpheli kayıt 10 `hostName` değerinde, hiçbiri `evil`; %85,0'i
  `systemd` (Ece'nin "rutin işlem" gözlemiyle uyumlu).
- Ortak hazırlık notebook'u: `notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb`; içeriği
  `scripts/build_notebooks.py` ile üretilir. Bölümler: 0 kurulum/sürüm · 1 veriyi tanıyalım (1.1 doğrulama, 1.2 veri
  sözlüğü, 1.3 kalite) · 2 hazırlık (2.1 türetilmiş, 2.2 tekilleştirme, 2.3 kayıt, 2.4 katmanlar, 2.5 girdiler ve
  korumalar) · 3 EDA (yalnızca eğitim grupları; 3.8 kardinalite) · 4 temel model · 5 hazırlık günlüğü · 6 özet.
  Şekiller: `reports/figures/sekil_01…05`. Çalışma süresi ≈ 1 dk.

### Sıradaki işler (yaklaşık sıra)
1. ~~Depo iskeleti~~ (yapıldı).
2. ~~`scripts/download_data.py`~~ (yapıldı; 02.12.2026'da indirildi, tüm sayılar §2 ile eşleşti).
   Ön bakış (notebook'ta yeniden hesaplanacak): eksik değer 0; (a) tüm sütunlarda yinelenen 0 satır;
   (b) model özniteliklerine göre tekilleştirmede yalnızca 39.060 satır kalıyor (sus oranı %10,5).
3. ~~Veri hazırlığı~~ (yapıldı, Ramazan_1 §1–2).
4. ~~EDA~~ (yapıldı; 12.12.2026'dan beri Ramazan_1 §3): sınıf dağılımı (dosya ve sunucu bazında), argsNum / returnValue dağılımları. Gruplara göre şüpheli oranı: userId grubu, eventName, processName, mountNamespace, returnSign, argsNum, hostName. Her grup için hem grup içindeki şüpheli yüzdesi hem tüm şüphelilerin ne kadarının o gruptan geldiği hesaplanır; sıralamalarda en az 100 kayıtlı gruplar kullanılır. Numaralı şekiller.
5. ~~`src/evaluate.py`~~ (yapıldı; grup bazlı ayrım, metrikler, `select_threshold`).
6. ~~Temel model~~ (yapıldı, Ramazan_1 §4; 12.12.2026'dan beri `prior`; `results/cv/baseline_dummy.json`): 5 katman ortalaması ± std —
   PR-AUC 0,09996 ± 0,00005; F1 0; recall 0; accuracy 0,90004 ± 0,00005. Final testi kullanılmadı.
7. ~~Ortak hazırlık notebook'unu birleştirmek~~ (yapıldı 12.12.2026; Codex kontrolü ve commit bekliyor).
   **Sıradaki:** birleşik notebook'u birlikte gözden geçirmek, sonra modeller (sorumlular §3.3):
   Pipeline + class_weight; girdiler `model_inputs()` (12 sütun); hiperparametre araması (gerekirse örneklem
   üzerinde); ÇD sonuçları ortalama ± std (ddof=1) olarak kaydedilir; eğitimde tıpatıp aynı girdili eşi görülmüş /
   görülmemiş doğrulama satırları ayrıca raporlanır.
8. Out-of-fold tahminlerden karar eşiği seçimi.
9. Ablation: hostName / timestamp ekli ve eksik; processName ekli ve eksik.
10. **Tek seferlik** test değerlendirmesi (`reports/final_test_protokolu.md`; dört model hocanın teyidine bağlı);
    karışıklık matrisi; hata analizi (kaçırılan şüpheliler hangi gruplarda?).
11. Öznitelik önemi: safsızlık tabanlı + permütasyon; EDA bulgularıyla karşılaştırma.
12. Final raporu (final şablonu, 6–10 sayfa), video (≤ 10 dk), README güncelleme, tüm teslimlerin GitHub'a ve ALMS'ye yüklenmesi.

Takvim tahmini (dönemin 10. haftası 23–29 Kasım varsayımıyla): 11–12. hafta modeller, 13. hafta değerlendirme
(uygulama dersinde ilerleme geri bildirimi), 14. hafta–finaller rapor ve video. Final teslimi: 05.01.2027.

---

## 8. İlgili çalışmalar (final raporu §3 için, doğrulanmış)

| # | Çalışma | Veri | Yöntem | Sonuç |
|---|---|---|---|---|
| [1] | Highnam vd., 2021 — CAMLIS, CEUR cilt 3095 | 1.141.078 olay | Robust Covariance, One-Class SVM, Isolation Forest, VAE + DoSE-SVM (gözetimsiz) | En iyi: Isolation Forest, AUROC 0,850 |
| [2] | Eremin, 2025 — arXiv:2503.04178 | Eğitim + test, 952.111 olay | 10 akış tabanlı gözetimsiz yöntem | KitNet ROC-AUC ≈ 0,990 (sus), ≈ 0,994 (evil) |
| [3] | Pentapalli vd., 2026 — arXiv:2610.30576 | Test 188.967 olay | TSK bulanık sınıflandırıcı (gözetimli) + Fuzzy C-Means topluluğu | AUROC 0,9951 (evil); yalnızca TSK 0,932 |

Önerideki kaynakça (IEEE):
- [1] K. Highnam, K. Arulkumaran, Z. Hanif ve N. R. Jennings, "BETH Dataset," Kaggle, 2021. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/katehighnam/beth-dataset
- [2] K. Highnam, K. Arulkumaran, Z. Hanif ve N. R. Jennings, "BETH dataset: Real cybersecurity data for unsupervised anomaly detection research," Proc. CAMLIS, CEUR Workshop Proceedings, cilt 3095, 2021. [Çevrimiçi]. Erişim: https://ceur-ws.org/Vol-3095/paper1.pdf

Final raporunda numaralar ilk geçiş sırasına göre yeniden düzenlenir. Makaledeki önişleme kodu için bkz.
https://github.com/jinxmirror13/BETH_Dataset_Analysis
