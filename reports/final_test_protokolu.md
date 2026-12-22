# CyberCloud final test protokolü

**Final testi kapalı.** İki üye §3'teki kontrolleri tamamladı ve protokolü onayladı.
Model, ayar ve eşik seçimleri sabit. Ölçüm, §5'teki ayrı başlatma adımını gerektirir.
§8'de yöntem kararları ve yapay kayıtlarla tamamlanan ortak JSON kontrolü özetlenmiştir.

## 1. Kapsam ve önceki plandan farkı

**Hedef**, bir süreç olayının şüpheli olup olmadığını tahmin etmek (`sus = 1`).
Üç kaynak dosya birleştirildikten sonra 14 öznitelik ve etiket birlikte tekilleştirildi.
Aynı 14 değere sahip satırlar tek grupta tutuldu. Eğitim için 35.374 satır ve beş ortak katman,
final test için 8.843 satır ayrıldı. Kaynaktaki `labelled_testing_data.csv` ile bu test kümesi farklıdır.

Öneride yalnızca seçilen modelin testi vardı. 12 Aralık taslağında toplam dört model için
karşılaştırma notebook'unda test planlanmıştı. Güncel değerlendirme ölçütleri kişi başına en az
iki temel ve iki topluluk modeli ile en sonda tek test turu istiyor. **Sekiz modelin her biri için
tek bir ayarı raporlamak ekibin planıdır.** Sekizinin de test edilmesi için ayrıca bir öğretim
elemanı teyidi kayda geçmedi.

| Üye ve notebook | Temel modeller | Topluluk modelleri | Öznitelik seçimi | Final sonuç dosyası |
|---|---|---|---|---|
| Ramazan, `RamazanSanuk_…_2` | Karar ağacı (DT), k-NN | Histogram tabanlı gradient boosting (HGB), AdaBoost | Karşılıklı bilgi (MI) | `results/test/ramazan.json` |
| Ecenur, `EcenurUnlu_…_1` | Lojistik regresyon (LR), GaussianNB | Random Forest (RF), Extra Trees (ET) | L1 | `results/test/ecenur.json` |

Kukla model `DummyClassifier(strategy="most_frequent")` ortak referanstır. İki üyenin tablolarında da
yer alır. Ekip tablosunda sonuçların uyuştuğu kontrol edilip tek kez gösterilir.

## 2. Yalnızca eğitim verisinde karar verme

### 2.1 Karşılaştırılacak girdiler

Her ana model `model_inputs()` ile aynı 12 girdi sütununu alır. `processId` ve `parentProcessId`
grup tanımında kalır. `evil`, `hostName`, `timestamp` ve yardımcı sütunlar ana modele girmez.
Ortak dönüşüm için `src/features.py` içindeki `make_shared_preprocessor()` veya aynı değerleri üreten
eşdeğer adımlar kullanılır. Beş kategorik alana one-hot kodlama uygulanır. Bir alanın eğitim parçasında
20'den az görülen değerleri birlikte kodlanır. Doğrulamada ilk kez görülen bir değer o alanın nadir grubuna atanır.
Böyle bir grup yoksa ilgili alanın bütün göstergeleri sıfır olur. Sayısal dönüşümler ortak notebook §3.8.1'dedir.

Her algoritmanın iki sürümü aynı katmanlarda karşılaştırılır. Birinde 12 girdinin dönüşümünden çıkan tüm
sütunlar kullanılır. Diğerinde bu sütunlar arasından üyenin yöntemiyle seçim yapılır. Her eğitim
parçasında dönüşüm ve seçici yeniden öğrenilir. EDA'daki MI sıralaması sabit bir seçim listesi olamaz.
Sütun sayısı ile temsil edilen özgün girdi sayısı ayrı yazılır. Bu iki seçenek arasındaki tercih
ve gerekçesi modelin CV kaydına girer. Teste yalnızca tercih edilen sürüm gider.

Sınıf ağırlıkları veya yeniden örnekleme kullanılıyorsa sadece ilgili eğitim parçasından hesaplanır.
Doğrulama ve testin sınıf dağılımı korunur. Doğrudan `class_weight` almayan k-NN ve AdaBoost için
uygulanan yöntemi veya neden müdahale edilmediğini model sahibi açıklar.

**Öznitelik seçimi için ortak karar kuralı.** Her iki üye de seçimsiz sürümün beş katmandaki
ortalama AP'sinden aynı sürümün örnek standart sapmasını (SS) çıkarır. Seçimli sürümün ortalama
AP'si bu sınıra eşit veya daha yüksekse daha az sütun kullanan sürüm seçilir. Hesap yuvarlanmamış
değerlere dayanır. Bu karşılaştırma aynı algoritmanın iki sürümü arasındadır. §2.3 farklı
algoritmalar arasındaki seçimi düzenler.

- **Ramazan** her eğitim parçasında ortak dönüşümden sonra MI ile 50 sütun seçti.
  Karar ağacı, k-NN ve AdaBoost'ta MI, HGB'de tüm sütunlar tercih edildi.
- **Ecenur** her eğitim parçasında L1 ile sütun seçti. Dört modelde de AP kaybı seçimsiz
  sürümün bir SS'sinin altında kaldı. En büyük düşüş GaussianNB'de yaklaşık 0,0012 oldu.
  Bu modelde seçimsiz sürümün SS'si yaklaşık 0,0051 idi.

| Model | Tüm sütunlarla ortalama AP | Tüm sütunlarla SS | L1 ile ortalama AP | AP düşüşü | Seçim |
|---|---:|---:|---:|---:|---|
| LR | 0,930278 | 0,005673 | 0,930276 | 0,000002 | L1 |
| GaussianNB | 0,916726 | 0,005123 | 0,915525 | 0,001200 | L1 |
| RF | 0,932391 | 0,005175 | 0,931210 | 0,001181 | L1 |
| ET | 0,931454 | 0,005614 | 0,931048 | 0,000406 | L1 |

AP düşüşü, seçimsiz ortalamadan L1 ortalaması çıkarıldıktan sonra altı ondalığa yuvarlandı.
Kaynaklar [Ecenur'un §7.2 tablosundaki `cybercloud_l1` çıktısı](../notebooks/EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb)
ve [Ramazan'ın §7.2 karşılaştırmasıdır](../notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb).

Karar ağacı ve HGB sınıf ağırlıklarını her eğitim parçasında dengeler. AdaBoost, başlangıçta
her sınıfa eşit toplam ağırlık verir. Ana k-NN komşulukları korur ve alarm eşiğini iç doğrulamada
seçer. Bu eşik ayarı sınıf sayılarını dengelemez. Ek kontrolde k-NN'in Pipeline içindeki son
adımı, her uyumda normal sınıftan şüpheli sayısı kadar kayıt seçer. Bu sonuç yalnızca model
notebook'undaki Tablo 35'e girer. Doğrulama satırları korunur.

### 2.2 Eşik ve ölçütler

- **PR-AUC** için `average_precision_score` (AP) kullanılır. Şüpheli kayıtlar az olduğu için
  alarmları sıralama başarısı birincil ölçüttür. AP, karar eşiği uygulanmadan hesaplanır.
- **F1, recall ve precision** şüpheli sınıf için hesaplanır. Skor eşiğe eşit veya büyükse tahmin 1'dir.
  Tanımsız oranlarda `zero_division=0` kullanılır. Accuracy yardımcı bilgidir.
- Beş katmanın puanları eşit ağırlıkla ortalanır. Standart sapma (SS) için `ddof=1` kullanılır.
  Tüm tahminleri birleştirerek alınan tek F1, katman F1'lerinin ortalamasının yerine geçmez.
- **CV'de seçilen eşik.** Her turda dışarıda bırakılan doğrulama katmanı eşik aramasına girmez.
  Kalan dört katmandan sırayla üçünde öğrenip birinde tahmin yaparak eğitim dışı (OOF) skorları
  üretilir. Bu skorlarda F1'i en yüksek yapan eşik dışarıdaki katmana uygulanır.
- **Final eşiği.** Seçilen ayarlarla beş katmanın eğitim dışı skorları birleştirilir.
  `select_threshold()` en yüksek F1'i veren eşiği bulur. Eşitlikte ilk, yani en küçük eşik seçilir.
  Bu eşik JSON'a kaydedilir. Kukla modelde eşik daima 0,5'tir.

Ayar ve öznitelik tercihleri aynı beş katmanda karşılaştırıldığı için CV puanları iyimser olabilir.
Eşiği içeride seçmek bütün model aramasını iç içe çapraz doğrulamaya dönüştürmez.

### 2.3 Model seçimi

**Karar sırası** ortalama AP → iç doğrulamada seçilen eşiklerde ortalama F1 → sadelik → RF ile ET için eğitim süresi.
Her üyenin dört modeli ve ekibin sekiz modeli ayrı ayrı değerlendirilir. Kukla model yalnızca referanstır.
Hesaplar yuvarlanmamış değerlerle yapılır. Tek aday kalınca seçim biter.

1. En yüksek ortalama AP'den o modelin beş katmandaki AP değerlerinin bir örnek standart
   sapmasını (SS) çıkar. Sınıra eşit veya üzerinde kalan adayları tut.
2. Kalan adaylarda aynı hesabı seçilen eşiklerdeki F1 ile tekrarla. Burada F1 liderinin SS'si kullanılır.
3. Birden fazla aday kalırsa ekipçe belirlenen sırada en soldaki düzeyi seç.

   `LR < NB < DT < k-NN < RF = ET < AdaBoost < HGB`

4. RF ile ET aynı düzeyde kaldığında, aynı bilgisayarda aynı beş dış katmanda ölçülen
   ortalama eğitim süresi kısa olanı seç. Başka makinelerdeki süreleri birbirine karıştırma.
   Süreler de eşitse iki modeli birlikte raporla. Ölçüm eksikse veya model ayarları
   değişmişse eski süreyle seçim yapma.

Birinci veya ikinci adımda aynı en yüksek ortalamaya sahip modellerin SS'leri farklıysa
hesap durur. Ekip hangi sınırı kullanacağını kararlaştırmadan otomatik tercih yapılmaz.
Bir SS sınırı pratik bir tercih kuralıdır. İstatistiksel anlamlılık göstermez.

**Kararın geçmişi.** İlk taslakta `LR < DT < RF < HGB` önerilmişti. F1 adımı, sekiz modelin
sadelik sırası ve RF ile ET için süre kuralı, bazı ÇD sonuçları görüldükten sonra ve final
testi açılmadan önce kararlaştırıldı. Sadelik sırası bu projenin tercihidir.

**Uygulama.** AP sınırı 0,92758 ile HGB, LR, RF ve ET kaldı. F1 sınırı 0,90459 ile LR elendi.
Sadelik adımında RF ve ET kaldı. Aynı bilgisayarda beş turdaki ortalama süre ± örnek SS
RF için 2,486 ± 0,423 sn, ET için 2,275 ± 0,325 sn oldu. Ekip ET'yi seçti.
Ramazan'ın bireysel tercihi HGB, Ecenur'unki ET. Bu seçimler test verisine dayanmıyor.

[Ölçüm kaydı](../results/rf_et_timing.json) ön işleme, L1 seçimi, modelin kurulması ve
eğitimini kapsar. Ölçüm, `clone` çağrısı ve satır seçimiyle başlar, `fit` sonunda biter.
Tahmin, eşik araması ve ayar taraması süreye girmez. Her katmanda bir ölçüm var.
Önce RF, sonra ET çalıştırıldı. Bu nedenle süre farkı makine yüküne ve çalışma sırasına duyarlıdır.
[Seçim kaydı](../results/team_cv_selection.json) her adımda hangi adayların kaldığını gösterir.

Bu kural farklı algoritmalar arasında tercih içindir. Aynı algoritmanın seçimsiz ve seçimli
sürümlerinin karşılaştırması §2.1'de ayrı kaydedilir. Önerideki başarı hedefi kukla modelin AP'sini
açıkça aşmak ve şüpheli sınıfta F1 ≥ 0,80 elde etmektir. Hedef sonuçları yorumlamak için kullanılır.

## 3. Test açılmadan önce ortak kontrol

### 3.1 Tamamlanan teknik kontroller

- [x] İki model notebook'u da `FINAL_TEST = False` ile başlıyor. Sekiz adayın ve kukla modelin
      beş katmanlı CV kayıtları doğrulandı.
- [x] `results/group_splits.parquet` dosyasının SHA-256 değeri
      `ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f`.
      Sekiz aday aynı ayrımı kullanıyor. Yerel grup eşlemesi daha önce `load_verified_splits()`
      ile yalnızca grup kimliği ve 14 öznitelik üzerinden doğrulandı.
- [x] İncelenen kodun tabanı `8b293fa`. Yerel ortamda Python 3.13.1 ve `requirements.txt` içindeki
      11 paket sürümü doğrulandı. Ortak rastgelelik tohumu 42.
- [x] 12 girdinin sırası, dönüşümler, seçim yöntemleri, sınıf dengeleme tercihleri, arama aralıkları,
      ayarlar ve eşikler model notebook'larında ve CV kayıtlarında izlenebiliyor. Seçim hesabı
      yeniden doğrulandı. Ramazan HGB'yi, Ecenur ve ekip ET'yi seçti.
- [x] Dondurulan kararlar sürüm geçmişinde kayıtlı. Ramazan'ın model kararı `8d45774`,
      Ecenur'un sabit ayarları `e4cd06f` sürümünde yer alıyor.
- [x] **Ortak JSON kontrolü tamamlandı (§8).** İki bireysel okuyucu geçerli yapay kaydı
      değiştirmeden yeniden okudu ve yapılandırmadaki eşik değiştiğinde kaydı reddetti.

### 3.2 Çalışma ortamları ve ortak onay

- [x] **Ramazan'ın çalışma ortamı doğrulandı.** Yerel proje kopyasında §3.1'deki kod tabanı,
      paket sürümleri ve sabit model ayarları kontrol edildi. `data/processed/main.parquet`
      dosyasındaki 44.201 grup ortak katmanlarla eşleşti. Etiket sütunları okunmadan yapılan
      kontrolde 122 testin tamamı geçti. Önceki bir final sonucu veya yarım kalan işlem kaydı bulunmadı.
- [x] **Ecenur'un çalışma ortamı doğrulandı.** Ecenur [PR #5 incelemesinde](https://github.com/ramazansanuk/CyberCloud/pull/5#pullrequestreview-6465129846)
      `8b293fa` üzerinde 122 testin geçtiğini, paket sürümlerinin eşleştiğini ve 44.201 grubun
      ortak katmanlarla uyumlu olduğunu teyit etti. Model ayarları, seçilen sütunlar ve eşikler
      sabit. Önceki bir final sonucu veya yarım kalan işlem kaydı bulunmadı.
- [x] **Ortak onay.** Ecenur ve Ramazan [`5f87f52` sürümündeki protokolü](https://github.com/ramazansanuk/CyberCloud/blob/5f87f521500bee37111acb58ca582a37ba940801/reports/final_test_protokolu.md)
      onayladı. Bu onay hazırlık aşamasını tamamladı. Final ölçümü başlatılmadı.

Yapay kayıt kontrolü, iki bilgisayardaki gerçek verinin birebir eşleştiğini kanıtlamaz. §6'daki
`veri_sha256` alanları, yetkili tek turda üretilen sonuçlar birlikte okunurken karşılaştırılır.

## 4. Önceden belirlenen değerlendirmeler

### 4.1 Tüm satırlar

Her tekil (14 öznitelik, `sus`) birleşimi eşit ağırlık taşır. Dört ölçüt, satır sayısı, pozitif oranı, eğitim süresi ve
karışıklık matrisi verilir. Sabit skorlu bir tahminin AP'si, değerlendirdiği kümenin pozitif oranıdır.

### 4.2 Eğitimde görülen ve görülmeyen girdiler

Kodlama ve seçimden **önceki 12 girdinin tamamı** ilgili eğitim parçasındaki bir satırla birebir
eşleşiyorsa girdi görülmüş sayılır. Etiket ve süreç numaraları bu kontrolde kullanılmaz.
CV'de her doğrulama katmanı kalan dört katmanla, finalde test satırları 35.374 eğitim satırıyla
karşılaştırılır. Böylece farklı seçiciler aynı kayıtlar üzerinden incelenebilir.

Her alt kümede satır sayısı ve pozitif oranıyla birlikte ölçütleri verin. CV'de doğrulama
satırlarının yaklaşık %91'inin eğitimde eşi var. İki alt kümenin şüpheli oranı değişebildiğinden
AP farkı tek başına ezberin kanıtı sayılamaz. Final test kırılımı test turuna kadar hesaplanmaz.

### 4.3 Ek incelemeler

DT'de sıralı kodlama, süreç numaraları, öznitelik çıkarma, sunucu ve zaman ekleme denemeleri
yalnızca eğitimdeki CV ile sınırlıdır. Hata örnekleri ve öznitelik önemi öncelikle eğitim dışı
CV tahminleriyle incelenir. Yeni bir test turu açılmaz.

**Kapsam dışı bırakılan analizler.** Tekil ve tekrarlı eğitim verilerini karşılaştıran duyarlılık
analizi, `n_events` ağırlıklı puanlama ve grup bazlı bootstrap güven aralığı kapsam dışı bırakıldı.
Eğitimde tek bir şüpheli birleşim 142.401 kez kaydedildi. Tekrar sayısıyla ağırlıklandırma bu
birleşime çok yüksek ağırlık verirdi. `n_events` yalnızca tekrar sıklığını betimlemek için saklanır.
Bu karar, model eğitimindeki sınıf ağırlıklarını değiştirmez.

## 5. Tek final turu

1. Her iki üyenin seçimleri sabitlendikten sonra her üye yalnızca kendi model notebook'unda
   final bölümünü bir kez etkinleştirir. Normal çalıştırmada `FINAL_TEST = False` kalır.
2. Sonuç dosyası varsa önce yapılandırmayı karşılaştır. Aynıysa kaydı oku. Farklıysa dur,
   dosyayı koru ve uyuşmazlığı incele. Dosyanın bulunmaması otomatik test izni vermez.
3. İlk yetkili çalıştırmada her seçili yapılandırmayı tüm eğitim kümesine uydur.
   Test skorlarını bir kez üret. Aynı skorlarla dondurulmuş eşik, karışıklık matrisi ve §4
   kırılımlarını hesapla. Sonucu §1'deki üye dosyasına kaydet.
4. Sonuçları gördükten sonra model, veri, eşik, ayar veya tercih değişmez. Hata ya da yarıda kalan
   işlem olursa kayıtları koru ve durumu belgele. Otomatik tekrar çalıştırma yapma.
5. `EcenurUnlu_…_2` final tablosu için üye kayıtlarını okur. Eğitim, tahmin, eşik seçimi veya yeniden test yapmaz.
   Eksik kaydı açıkça gösterir. Eksik bir ölçütü sıfırla doldurmaz.

### 5.1 Ramazan'ın notebook'unda hazırlık ve onay

Normal çalıştırmada §10, [sabit karar kaydını](../results/ramazan_model_freeze.json) ve
model kurucularını doğrular. §3 tamamlandıktan ve iki üye de onay verdikten sonra Ramazan
§10.4'te tarif edilen geçici hücreyi kullanır. Başlangıçtaki `FINAL_TEST` değerini değiştirmez.
Boş veya farklı bir yanıt çağrıyı iptal eder. Çağrı tamamlandığında veya hata verdiğinde
test tekrar kapanır.

İlk ölçümden önce `results/test/.ramazan.started.log` oluşturulur. Ölçümün çıktısı
önce `.ramazan.pending.log` dosyasına yazılır. Kod sonucu doğruladıktan sonra
`ramazan.json` adıyla aynı klasöre kaydeder ve geçici dosyayı kaldırır. Başlangıç kaydı yerelde kalır.
Geçici dosya duruyorsa veya yalnız başlangıç kaydı varsa dosyaları koruyup durumu inceleyin.
Bu yerel koruma farklı bilgisayarlardaki eşzamanlı çalıştırmaları engellemez.

## 6. Sonuçların okunması ve raporlanması

| Kaynak | Kullanılacak bilgi |
|---|---|
| `results/cv/baseline_dummy.json` | `mean` ve `std`, sabit eşik 0,5 |
| `results/cv/<model>.json` | AP için `mean.pr_auc` ve `std.pr_auc`. Seçilen eşikte F1, recall, precision için `mean_selected_threshold` ile `std_selected_threshold` |
| Aynı modelin ayrıntıları | `per_fold`, `per_fold_selected_threshold`, `threshold`, `threshold_rule`, ham 12 sütun `features`, seçim bilgisi `params.feature_selection` |
| `results/rf_et_timing.json` | `models.rf` ve `models.et` içinde beş süre, `mean_fit_seconds` ve `std_fit_seconds`. RF ve ET süreleri ortak tabloda bu kaynaktan alınır. |
| `results/team_cv_selection.json` | `individual` ve `team` içinde `selected_model` ve `steps`. |
| `results/test/ramazan.json` ve `results/test/ecenur.json` | Her dosyanın ana alanları `tarih`, `yapilandirma`, `test_satir`, `test_pozitif_orani`, `gorulmus_orani`, aşağıdaki dört grup alanı ve `modeller`. |
| Aynı dosyaların üst düzey grup alanları | `gorulmus_satir`, `gorulmemis_satir`, `gorulmus_pozitif_orani` ve `gorulmemis_pozitif_orani`. |

Seçim bilgisinde yöntem, ilgili ayarlar, `selected_columns` ve `represented_features` bulunur.
Seçilen sütun adları tüm eğitimdeki son uyumu gösterir. CV sırasında her katmanın listesi değişebilir.
Final yapılandırması veri ve ayrım izlerini (`veri_sha256`, `ayrim_sha256`), `pipeline`, `ayarlar`,
seçici ayarlarını, `son_modeller` ve `esikler` alanlarını kapsar. Üyelerin veri ve ayrım izleri uyuşmalıdır.
Her modelde `esik`, `egitim_suresi_sn`, `tum`, `gorulmus`, `gorulmemis` ve `karisiklik_matrisi` beklenir.
`yapilandirma.esikler` dört adayın eşiklerini içerir. Kukla modelin 0,5 eşiği kendi
satırında tutulur. Boş grupta pozitif oranı ve bütün ölçütler, tek sınıflı grupta yalnız
AP `null` olur.

**Örnek kayıtları karşılaştırırken** `modeller` ve `yapilandirma.esikler` anahtarlarını üye bazında
eşleştirin. Ramazan model kodlarını (ör. `dt`), Ecenur ise `yapilandirma.son_modeller` içindeki
adları (ör. `LR + L1 seçimi`) kullanır. Kukla modelin anahtarı sırasıyla `kukla` ve
`Kukla model (Dummy)` olur. Ekip tablosu bu iki adı aynı referansla eşleştirir.

Ramazan'ın kayıt kontrolü, her grubun satır ve şüpheli sayısıyla recall ve accuracy
değerlerinden doğru ve yanlış tahmin sayılarını çıkarır. Bu sayılar precision ve F1 ile
tutarlı olmalı ve iki grubun toplamı genel karışıklık matrisinin her hücresini vermelidir.
AP, skorların sırasına bağlıdır. Genel AP'yi hesaplarken iki grubun puanları ortalanmaz.
Bu kontrollerin ayrıntıları [bireysel kontrol kaydında](ramazan_modelleme_kontrolu.md) yer alır.

Her üyenin son tablosu model, kullanılan alt küme ve sütun sayısı, CV ortalama ± SS, final sonuçları ve
eğitim süresini gösterir. Her ölçütte en iyi değeri vurgulayın. Kukla modele göre kazanımı ve eğitim ile
CV farkını 3–4 cümlede yorumlayın. Ekip tablosunda üye ve seçim yöntemini de belirtin. Testte başka bir
model öne çıkarsa sonucu olduğu gibi verin ve CV'ye dayalı tercihi koruyun.

## 7. Yöntemin sınırları

Ayrımdan önce tüm verinin etiket özetleri görüldü. Ece'nin eski ayrımında bugünkü 8.843 test satırının
7.057'si (%79,8) eğitim tarafındaydı. Ortak katmanlarda çalışmak o ön denemenin kararlar üzerindeki
olası etkisini geri almaz. Ayrıca şüpheliler tek bir sunucuda yoğunlaşıyor ve kullanıcı kimliği
etiketleme kuralını yansıtabilir. Sonuçlar yeni sunuculara veya farklı saldırılara genellemeyi
tek başına göstermez. Ayrıntılar [denetim kaydında](test_bagimsizligi_denetimi.md).

Ham olay sıklığına göre ağırlıklandırılmış puanlar ve bootstrap güven aralıkları hesaplanmadı,
raporlanan örnek SS yalnızca beş CV katmanı arasındaki değişkenliği gösterir.

## 8. Ekip kararları ve ortak JSON kontrolü

- [x] **Eşitlik (§2.3).** AP veya F1 liderlerinin ortalamaları aynı, SS'leri farklıysa kod durur
      ve sınırı ekip belirler. Mevcut CV sonuçlarında bu durum oluşmadı. §2.2'deki eşik seçimi değişmedi.
- [x] **Öznitelik seçimi (§2.1).** Her iki üye de seçimsiz sürümün standart sapmasını esas aldı.
      LR, GaussianNB, RF ve ET için L1 tercihleri doğrulandı.
- [x] **Ek analizler (§4.3).** `n_events` ağırlıklı değerlendirme ve grup bazlı bootstrap kapsam dışı bırakıldı.
- [x] **Ortak JSON kontrolü (§6) tamamlandı.** İki model notebook'unun kayıt biçimleri,
      final verisi kullanılmadan yapay etiketler ve skorlarla sınandı. Ekip notebook'u sekiz adayı
      ve ortak kukla modeli dokuz satırda gösterdi. İki dosyadan biri eksikken kısmi sonuç sunmadı.
      Alan adları, türler, alt grup toplamları ve boş veya tek sınıflı alt gruplardaki `null`
      kuralları beş geçerli örnek üzerinde doğrulandı.

**Kontrolün sınırları.** Ortak okuyucu, bilerek bozulmuş 25 kaydın 22'sini reddetti. Bir kayıtta
geçersiz tarihi, iki kayıtta alt grup F1 tutarsızlığını yakalamadı. Ayrıca tüm yapay satırlar tek
sınıfa ait olduğunda tanımsız PR-AUC değeri üç tablonun gösteriminde de hataya yol açtı.
Tek sınıflı alt gruplar ise doğru gösterildi.

İki üyenin çalışma ortamı teyitleri ve protokol onayları §3.2'de kayıtlıdır.
