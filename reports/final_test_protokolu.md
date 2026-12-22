# CyberCloud final test protokolü

**Final test kapalı.** Her iki üye de model seçimlerini tamamlayıp §3'teki kontrol listesini birlikte
gözden geçirdikten sonra test aşamasına geçilecek. Bu protokol güncel değerlendirme ölçütlerine,
ortak notebook'a ve ekip kararlarına dayanıyor.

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

**Ramazan'ın uygulaması.** Her eğitim parçasında MI, ortak dönüşümden sonra 50 sütun seçer.
MI sürümünün ortalama AP'si tüm sütunlu sürümün ortalamasından en fazla tüm sütunlu sürümün
bir standart sapması kadar düşükse MI tercih edilir. Bu kural adaylar arasındaki §2.3'ten ayrıdır.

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

- [ ] İki notebook'ta da `FINAL_TEST = False`. Sekiz modelin CV kayıtları ve kukla model hazır.
- [ ] `results/group_splits.parquet` SHA-256 değeri `ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f`.
      `load_verified_splits()` grup eşlemesini doğruladı. Üyeler aynı veri ve katmanları kullanıyor.
- [ ] Python 3.13, `requirements.txt`, ilgili rastgelelik tohumları (42) ve kod sürümü kaydedildi.
- [ ] İki üye de §2.3'ü ve §8'deki açık noktaları final test sonuçlarını görmeden önce karara bağladı.
- [ ] Her model için 12 girdi, dönüşümler, seçim yöntemi ve ayarları, dengesizlik işlemi, arama
      aralıkları, son ayarlar ve eşik kayıtlı. Üye tercihleri ve ekip tercihi CV ile gerekçelendirildi.
- [ ] Dondurulan ayarlar ve tercih gerekçeleri sürüm geçmişinde izlenebilir. İki üye hazır olduğunu
      doğruladı. Birinin sonuçları diğerinin ayarları tamamlanmadan görülmeyecek.
- [ ] JSON okuma, yanlış yapılandırmayı reddetme ve mevcut sonucu tekrar kullanma davranışı
      test verisine ihtiyaç duymadan kontrol edildi.

## 4. Önceden belirlenen değerlendirmeler

### 4.1 Tüm satırlar

Her tekilleştirilmiş satır bir oy alır. Dört ölçüt, satır sayısı, pozitif oranı, eğitim süresi ve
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
ile tekrarlı eğitim duyarlılığı yalnızca eğitimdeki CV ile sınırlıdır. Hata örnekleri ve öznitelik
önemi öncelikle eğitim dışı CV tahminleriyle incelenir. Yeni bir test turu açılmaz.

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

## 8. Ekipçe netleştirilecekler

- Aynı en yüksek ortalamada farklı SS değerleri çıkarsa kullanılacak sınır (§2.3).
  Mevcut sonuçlarda bu durum oluşmadı.
- İki üyenin seçimli sürüm ile 12 girdili referans arasında kullandığı kuralların karşılaştırılması (§2.1).
- Her iki üyenin §6'daki alanları aynı biçimde ürettiğini örnek kayıtlarla birlikte doğrulamak.
- Önceki taslaktaki `n_events` ağırlıklı ek gösterim ve grup bazlı bootstrap aralığı konusunda karar.
  Şimdiki ana tablo ağırlıksızdır. Bu ekler sonuçlar görüldükten sonra kararlaştırılmaz.
