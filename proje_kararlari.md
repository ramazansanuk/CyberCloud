# CyberCloud · FET445 proje kararları ve gerekçeleri

Güncel ders ölçütleri
`FET445_Final_Projesi_Degerlendirme_Olcutleri_TR.pdf` belgesinde, deneylerin uygulama planı
[final test protokolünde](reports/final_test_protokolu.md) yer alır.
Teslim edilen öneri `CyberCloud_FET445_ProjectOutline` başlangıç planıdır.
Önceki `Veri_Madenciligi_Final_Projesi_BETH.docx` taslağı kullanılmıyor.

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
- Sabit skorlu tahminin AP değeri ilgili kümenin pozitif oranıdır. Ham veride yaklaşık 0,15,
  ana verinin eğitim katmanlarında yaklaşık 0,10.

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

## 3. Öneriden güncel uygulamaya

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
  dosyası) gelir. Bu iki sütun ancak tasarımı netleşirse CV'de ek deneme olarak kullanılır.
  ⚠ Öneri metnindeki "yalnızca hostName ile F1 ≈ 0,95 (precision ≈ 0,907, recall ≈ 0,988)" sayısının kaynağı
  **belirsiz**; doğrulanmış bulgu olarak **kullanılmaz** (bkz. `reports/test_bagimsizligi_denetimi.md`).
- **processName** eklenip çıkarılarak denenir (ablation).
- **processId / parentProcessId** ana modele girmez (§3.1 kararı); yalnızca ablation (`ablation_inputs(add=PROCESS_ID_FEATURES)`).

### 3.3 Modeller ve sorumlular

| Üye | İki temel model | İki topluluk modeli | Öznitelik seçimi |
|---|---|---|---|
| Ramazan | `DecisionTreeClassifier` (DT), `KNeighborsClassifier` (k-NN) | `HistGradientBoostingClassifier` (HGB), `AdaBoostClassifier` | Karşılıklı bilgi (MI) |
| Ecenur | `LogisticRegression` (LR), `GaussianNB` | `RandomForestClassifier` (RF), `ExtraTreesClassifier` (ET) | L1 |

Her üye ayrıca `DummyClassifier(strategy="most_frequent")` referansını gösterir.
Ortak notebook §4'teki beş katman ve 0,5 eşiği kullanılır. Daha önceki `prior` stratejisi
farklı olasılık üretmesine rağmen bu veride aynı sınıfı tahmin etti.
Her modelin tüm girdilerle ve seçimle elde edilen CV sonuçları birlikte gösterilir.

### 3.4 Veri hazırlığı
- Üç CSV birleştirilir (kaynak dosya sütunu eklenir). Gerekçe: şüpheli olaylar neredeyse yalnızca test dosyasındadır.
- Yinelenen kayıtlar **ayrımdan önce** tekilleştirilir. **Karar (02.12.2026, Ramazan):** ana veri = 14 gruplama
  özniteliği + `sus` birleşimine göre tekilleştirme; etiketi çelişen gruplarda iki etiket de korunur (keyfi seçim yok);
  tekilleştirilmemiş veri (`full.parquet`) tekrar sıklığını ve sunucu dağılımını betimlemek için saklanır. Sayılar: §7 ve `results/data_audit.json`.
- İkili öznitelikler makaledeki eşlemelerle türetilir (§3.1).
- **Güncel ortak ön işleme.** Önceki ayrı kodlama planı değişti. Ortak notebook §3.8.1'de kontrol
  edilen `make_shared_preprocessor()` dönüşümü bütün ana modellerde kullanılır. `userId`,
  `mountNamespace`, `processName`, `eventId` ve `returnSign` one-hot kodlanır. Her alanda en az
  20 eğitim kaydı olan değerler ayrı tutulur. Görülmemiş kategori o alanın nadir grubuna gider.
  Nadir grup yoksa ilgili alanın tüm göstergeleri sıfır olur.
- `returnValue` işaretli log, `stackDepth` log1p dönüşümü alır. Bu ikisi ve `argsNum`
  standartlaştırılır. Dört ikili gösterge korunur. HGB ve GaussianNB için yoğun matris kullanılır.
- Her katmanda `Pipeline` yeniden kurulur. Dönüşümler ve varsa MI veya L1 seçimi yalnızca o
  eğitim parçasından öğrenilir. Sınıf ağırlıkları ve varsa yeniden örnekleme de bu parçayla sınırlıdır.
  Doğrulama ve testte dağılım korunur. Uygulanan yöntemin gerekçesi her model için açıklanır.

### 3.5 Değerlendirme protokolü
1. Veri, şüpheli oranı gözetilerek yaklaşık **%80 eğitim / %20 test** olarak ayrıldı.
   **Protokol uyarlaması (02.12.2026):** ayrım ve CV satır bazında değil **`feature_group` bazında** yapılır
   (`StratifiedGroupKFold(5, shuffle=True, random_state=42)`; ilk katman = test, eğitimde ikinci bir 5 katlı
   StratifiedGroupKFold = CV). Gerekçe: çelişkili etiketli grupların iki satırı ve tam verideki tekrarlar asla iki
   tarafa bölünmesin. Katmanlar `results/group_splits.parquet` dosyasında (depoya girer); `src/evaluate.py`
   üzerinden okunur. Ana veride test 8.843 satır, eğitim 35.374 (3.536 sus); her CV katmanında oran ≈ %10,0. (12.12.2026'dan beri
   notebook final test için yalnızca satır sayısı yazdırır.)
   Ana verideki pozitif oran ≈ %10 olduğu için PR-AUC "beceri yok" referansı ≈ **0,10**'dur (önerideki 0,15 değil).
2. Ana modellerin ayarlarını beş ortak katmanda arayın. Her adayın seçimli ve seçimsiz sonuçlarını
   karşılaştırın. Süreç numaralı sürümler ve diğer ek denemeler yalnızca eğitim içindeki CV'de kalır.
3. Birincil ölçüt **PR-AUC (Average Precision)**. F1, recall ve precision şüpheli sınıf için seçilen
   eşikte raporlanır. Beş katmanın ortalaması ± örnek standart sapması (`ddof=1`) kullanılır.
   Accuracy yalnızca yardımcı bilgidir.
4. CV'de değerlendirilen katman eşik aramasına girmez. Diğer dört katmanın iç OOF skorlarında F1
   en yüksek olacak şekilde eşik belirlenir. Final için beş katmanın birleşik OOF skorlarından
   tek eşik seçilir. Kukla model için eşik değişmez.
5. AP liderinin ortalamasından bir SS aşağıya kadar kalan adaylara, seçilen eşikte F1 için
   aynı kural uygulanır. AP veya F1 adımında liderlerin ortalamaları aynı, SS'leri farklıysa kod durur
   ve sınırı ekip belirler. Ardından `LR < NB < DT < k-NN < RF = ET < AdaBoost < HGB` sırası kullanılır.
   RF ile ET birlikte kalırsa aynı bilgisayarda daha kısa sürede eğitilen model seçilir.
   Bu sıra ÇD sonuçları görüldükten sonra, final testinden önce kesinleşti.
   [Protokol §2.3](reports/final_test_protokolu.md) hesap ayrıntılarını içerir.
6. İki üyenin seçimleri sabitlendi ve ortak protokol onaylandı. **Final testi kapalıdır.**
   Plan, tek final turunda her üyenin kendi notebook'unda dört sabit modeli ve kukla modeli
   değerlendirmesidir. Ekip notebook'u final sonuçlarını üye kayıtlarından okur. Bu düzen, önerideki
   tek seçilmiş modelden ve 12 Aralık'taki toplam dört modelden farklıdır. Sekizini birden
   test etmek ekip tercihidir. Test sonuçları model seçimini değiştirmez.

### 3.6 Başarı ölçütü

Önerideki hedef, kukla modelin AP değerini açıkça geçmek ve şüpheli sınıfta F1 ≥ 0,80 elde etmek.
Kukla model için ölçülen CV AP değeri 0,09996 ± 0,00005.

### 3.7 Riskler ve planlanan önlemler
| Risk | Önlem |
|---|---|
| Saldırılar tek sunucudan geliyor; skorlar iyimser olabilir | Sunucu kimliğini dışarıda tutma ve sınırlılığı açıklama |
| Yinelenen satırlar skorları şişirebilir; büyük veri yavaş | Ayrımdan önce tekilleştirme; hiperparametre aramasını örneklem üzerinde yapma |
| Eğitimde %10 şüpheli olay | Modele uygun dengeleme, AP, F1, recall ve precision |

---

## 4. Değerlendirme ölçütleri ve teslim planı

- **Sızıntı:** test kümesi bir kez kullanılır; ön işleme Pipeline içinde yapılır; evil, hostName ve timestamp ana modele girmez.
- **Final test bağımsızlığı (denetim 03.12.2026, `reports/test_bagimsizligi_denetimi.md`):** doğru ifade
  "mevcut kodda testle eğitim veya performans değerlendirmesi görülmedi; kararlar üzerindeki tüm etkiler kesin
  doğrulanamıyor". Tekilleştirme politikası ve grup bazlı ayrım tüm verinin etiket özetleri görüldükten sonra seçildi
  → yöntemsel sınırlılık (rapor §6.1, §8.1, §10.2). Çelişki politikası etiketi **kullanır** (tekilleştirme
  `(öznitelikler, sus)` ile); doğru ifade: "çelişkili gruplarda bir etiket keyfi seçilmeden iki etiket de korunuyor".
  Final turuna kadar hedef etiketli EDA ve model seçimi eğitim gruplarıyla sınırlıdır. Ayrım değişmez.
- **Bireysel tablo.** Üye başına kukla model, iki temel ve iki topluluk modeli. Alt küme ve
  sütun sayısı, dört ortak CV ölçütü (ortalama ± SS), final sonuçları ve eğitim süresi birlikte
  gösterilir. En iyi değerler işaretlenir. Kukla modele göre kazanım ve eğitim ile CV arasındaki
  fark 3–4 cümlede yorumlanır.
- **Ekip tablosu.** Üye, seçim yöntemi, model, CV ve test ölçütleri birlikte verilir.
  Model tercihi, öznitelik önemi, tipik hatalar, başarısız denemeler, sınırlılıklar ve bireysel
  katkılar açıklanır. Her üye kendi notebook'larını kendi hesabından gönderir.
- **Final raporu.** Word şablonu kullanılır. Güncel değerlendirme belgesindeki sayfa ifadesi
  üst sınırı “15–20 sayfa” olarak belirtir. Kaynakça ve ekler hariçtir.
  Teslimden önce şablon yönlendirmeleri kaldırılır.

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
  her üye kendi numarasıyla (ör. `RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb`). Video: `…_FET445_Presentation.mp4`; rapor: `…_FET445_ProjectReport.pdf`.
- **ALMS:** tüm teslimler **tek bir ZIP** içinde, her üye ayrı ayrı yükler.
- **Kapak:** GitHub ve YouTube bağlantıları kapak sayfasına yazılır; video depoya da `.mp4` olarak konur
  (100 MB altı ya da Git LFS).
- **Yönergeden ek kurallar:** hedefi sızdıran sütunlar raporda açıkça ele alınır (`evil`); hassas öznitelik yoksa
  §4.4'te bir cümleyle belirtilir; işe yaramayan denemeler de raporlanır.
- Rapor §4'te veri kaynağı, lisans, veri sözlüğü ve eksik yüzdeleri, §5'te dağılımlar, tekrarlar,
  aykırı değerler ve korelasyonlar, §6'da dönüşümler ve seçim yöntemleri, §7'de aranan ve seçilen
  ayarlar, §9'da sonuçlar, §11'de Python sürümü, donanım ve süreler açıklanır.

---

## 5. Kararların durumu

1. **Tekilleştirme ve girdi listesi sabit.** Grup tanımı 14 öznitelik, tekilleştirme 14 öznitelik
   ve `sus`, model girişi 12 sütun. `model_inputs()` izin listesi kullanır. Ek girdiler
   `ablation_inputs()` ile sınırlıdır.
2. **Kodlama sabit.** Ortak one-hot ve 20 kayıt eşiği (§3.4). DT'de sıralı kodlamayla
   karşılaştırma yalnızca CV'de yapılır. Önceki ayrı LR, ağaç ve HGB dönüştürücüleri ana deney planı dışında.
3. **Ayrım sabit.** `load_verified_splits()` dosyayı ve grup eşlemesini doğrular.
   `attach_splits()` katmanları ekler. `cv_folds()` yalnızca eğitim satırlarını kabul eder.
   Ortak ayrım yeniden üretilmez. Ece'nin ön denemesindeki ayrım farkı sürüm farkıyla uyumludur,
   kesin neden doğrulanmadı.
4. **Ekip tercihi Extra Trees.** Ramazan'ın bireysel seçimi HGB, Ecenur'unki ET.
   [Karar kaydı](results/team_cv_selection.json) sekiz modelin karşılaştırmasını içerir.
   MI ve L1 için aynı karşılaştırma kuralı uygulandı. Seçimsiz sürümün ortalama AP'sinden en fazla
   o sürümün bir SS'si kadar düşük olan seçimli sürüm tercih edildi. L1 için en büyük düşüş
   yaklaşık 0,0012 oldu. [Protokol §8](reports/final_test_protokolu.md) kapsamındaki ortak
   JSON kontrolü yapay kayıtlarla tamamlandı. İki üyenin ortam teyitleri ve ortak onayı
   §3.2'de kayıtlıdır.
5. **Sunucu ve zaman denemesi açık.** Tekil ana satır birden fazla kaynaktan gelebilir.
   `hostName` ve `timestamp` için ilk satır keyfî seçilmez. Olası ek deneme, yalnızca eğitim
   gruplarının tam kayıtlarında aynı katmanlarla yapılabilir. Yeni sunucuya genelleme deneyi onaylanmadı.
6. **Tekrar sıklığına ilişkin duyarlılık analizi ve grup bazlı bootstrap kapsam dışı bırakıldı.**
   Eğitimde şüpheli oranı ham kayıtlarda %17,82, tekil satırlarda %10,00. Tek bir şüpheli
   birleşim 142.401 kez geçtiği için `n_events` ile ağırlıklandırma bu birleşime çok yüksek
   ağırlık verirdi. Her tekil satır eşit ağırlık taşır. Tekrarlı veriyle ek model eğitilmez.
   Beş CV katmanı için ortalama ve örnek SS raporlanır. SS, katmanlar arası değişkenliği gösterir.

---

## 6. Uygulama kuralları

- Her yerde `random_state = 42`. Kütüphane sürümleri `requirements.txt` dosyasında sabitlenir: pandas, numpy, scikit-learn, matplotlib, seaborn, pyarrow, kaggle.
- CSV'leri `usecols` ve uygun `dtype` ile oku (args ve stackAddresses büyük metin alanlarıdır). İşlenmiş veriyi `data/processed/*.parquet` olarak kaydet.
- **Sonuç uydurma.** Rapora yalnızca kodun ürettiği sayıları yaz. Bilinmeyen değerler için yer tutucu bırak.
- Yeni bir modelleme kararı (öznitelik ekleme, metrik değiştirme, test kümesini erken kullanma) öneriyle çelişiyorsa uygulamadan önce sor.
- Rapor metni Türkçe yazılır ve sayılarda Türk biçimi kullanılır (1.141.078; %15,21; 0,85). Kod tanımlayıcıları öneri ile aynı adları kullanır (isOSProcess, returnSign, stackDepth vb.).
- Ham veri, kaggle.json veya kimlik bilgisi asla commit edilmez. `.gitignore` dosyasına `data/raw/`, `data/processed/` ve `*.csv` ekle.

- Ortam: Python 3.13; venv (depo kökünde `.venv`, git'e girmez) ya da Anaconda olabilir. **Şart:** paket sürümleri
  `requirements.txt` ile aynı. (Sürüm farkı sonuçları etkileyebilir.)
- **Ekip çalışma düzeni (12.12.2026):** `main` ortak taban; her üye kendi dalında (ör. `ece/lr-rf`,
  `ramazan/dt-hgb`) kendi hesabından commit eder ve PR açar. PR'da GitHub Actions testleri çalıştırır
  (`.github/workflows/tests.yml`); PR şablonu `.github/pull_request_template.md`. Birleştirmeden önce ekip
  testleri, katman dosyasını ve final test kullanımını inceler.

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
│   │                                                       #   katman kontrolü, EDA, ortak kodlama kontrolü ve kukla model
│   ├── RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb  # Ramazan, MI, DT, k-NN, HGB, AdaBoost
│   ├── EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb    # Ece, L1, LR, GaussianNB, RF, Extra Trees
│   └── EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb    # Ece, JSON kayıtlarından ekip karşılaştırması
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
- [x] Ece'nin ön denemesi incelendi. Bugünkü test satırlarının %79,8'i önceki eğitimde yer aldı.
  Sınırlılık [denetim kaydına](reports/test_bagimsizligi_denetimi.md) işlendi.
- [x] Katman dosyası, süreç numarası korumaları, GitHub Actions ve PR düzeni hazırlandı.
- [x] Eski üç ortak notebook, Ramazan'ın ilk notebook'unda birleştirildi. Ece'nin katkıları
  ilgili hücrelerde belirtildi. Sözlüğe eksik yüzdeleri, EDA'ya Tukey ve Spearman eklendi.
- [x] Ortak ön işleme ve kukla model güncellendi. Final protokolü güncel ekip planına uyarlandı.
- [x] Ramazan'ın dört modeli, MI karşılaştırması, hata analizi ve öznitelik önemi tamamlandı.
- [x] Ramazan'ın [sabit model kararları](results/ramazan_model_freeze.json), ÇD kayıtlarının
  korunması, Tablo 36 ve final sonuç kontrolleri hazırlandı. Kayıt kontrolleri yapay verilerle sınandı.
- [x] Ecenur'un dört modelinin ÇD kayıtları ortak katmanlarda doğrulandı ve ekip tercihi kaydedildi.
- [x] Her iki üyenin ÇD eşikleri ve katman özetleri doğrulandı. Ekip tablosu RF ve ET sürelerini
  [ortak ölçüm kaydından](results/rf_et_timing.json) okuyor.
- [x] İki üyenin yapay JSON kayıtları ekip tablosunda sekiz aday ve tek kukla model olarak
  birleştirildi. Kontrolün kapsamı ve sınırlılıkları [protokol §8'de](reports/final_test_protokolu.md) kayıtlı.
- [x] İki üye çalışma ortamlarını doğruladı ve [final test protokolünü](reports/final_test_protokolu.md) onayladı.
- [ ] Proje Önerisi PDF'lerinin `reports/` klasöründe bulunması teslim öncesi kontrol edilecek.

### İş dağılımı

- **Ramazan** ortak hazırlık ve kendi dört modeliyle ilgilenir. Ece ortak hazırlığa katkı verdi.
- **Ecenur** kendi dört modeliyle ve kayıtlı sonuçlardan oluşturulacak ekip tablosuyla ilgilenir.
- Ece'nin ilk model notebook'u ve CV kayıtları [PR #1](https://github.com/ramazansanuk/CyberCloud/pull/1)
  üzerinden incelendi. Bu kayıt, dosyaların bu yerel sürüme katıldığı anlamına gelmez.
- **Rapor için eski görev dağılımı** ekipçe teyit edilecek. Ramazan §2, §5–6, §8, §11 ve
  §7'de kendi modelleriyle, Ece §1, §3–4, §9 ve §7'de kendi modelleriyle ilgilenir. §10, §12,
  kapak, video ve ZIP ortak. Veri sözlüğündeki değerleri `scripts/data_dictionary_values.py`
  üretir. Son kontrolü ekip yapacak.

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
- Tukey sınırları dışında kalan 5.091 eğitim satırının 1.096'sı şüpheli. Kayıtlar korundu.
  `returnValue` ile `returnSign` arasındaki Spearman korelasyonu yaklaşık 0,978.
- Ortak notebook §3.8.1'de beş katmanda 98–102 dönüştürülmüş sütun var.
  §4'te kukla modelin AP'si 0,09996 ± 0,00005. F1, recall ve precision sıfır.
  Tüm 3.536 şüpheli kaçtı. Accuracy yaklaşık %90 olduğu hâlde hiç alarm verilmedi.
- Ortak notebook'u `scripts/build_notebooks.py` üretir. Şekiller `reports/figures/` altındadır.

### Sıradaki işler

1. İki üyenin de güncel `main` sürümünü kullandığını kontrol etmek.
2. Ölçüm zamanı geldiğinde [protokol §5](reports/final_test_protokolu.md) uyarınca her üyenin
   kendi model notebook'unda tek final turunu yürütmesi.
3. Kayıtlı sonuçları karşılaştırmak. Rapor, video ve teslim paketini hazırlamak.
   Kayıtlı final teslim tarihi 05.01.2027.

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
