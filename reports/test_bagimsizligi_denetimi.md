# Final test kümesinin bağımsızlığı — denetim kaydı

İlk denetim 3 Aralık 2026'da yapıldı. 12 Aralık'ta Ece'nin ön denemesiyle ortak ayrımın
çakışması, katman dosyasının korunması, notebook'ların birleştirilmesi ve final test protokolü
incelendi. İnceleme `src/`, `scripts/`, `tests/`, ilk üç notebook ve Ece'nin ön deneme dosyalarını
kapsadı. İlk üç notebook 12 Aralık'ta tek bir ortak hazırlık notebook'unda birleştirildi.

**Denetim yöntemi.** İkinci incelemede ilk bulgular kodla karşılaştırıldı, tekilleştirme sayıları
doğrulandı ve test etiketlerine ait özetler gözden geçirildi. 12 Aralık'ta Ece'nin ön denemesiyle
ortak ayrım arasındaki çakışma, hedef etiketleri kullanılmadan kontrol edildi.
3 Aralık'taki değişikliklerden önce ve sonra kaydedilen katman dosyası parmak izleri aynıydı.
Bu tarihsel karşılaştırma bağımsız olarak tekrarlanamadı.
Bu denetimde final test kümesi üzerinde yeni tahmin, puanlama veya analiz yapılmadı.

"Test kümesi", birleşik veriden `feature_group` bazında ayrılan %20'lik **final test kümesidir**
(`results/group_splits.parquet`, `set == "test"`). Orijinal `labelled_testing_data.csv` dosyasıyla aynı şey değildir.

## Güncel durum ve geçmiş kayıtların kapsamı

Aşağıdaki tarihli bölümler o gün incelenen sürümleri anlatır. Güncel uygulama planı
[final test protokolünde](final_test_protokolu.md). 12 Aralık'taki dört model ve ortak
notebook'ta test planı değişti. Her üye kendi dört modelini ve kukla modeli tek final turunda
kendi model notebook'unda değerlendirecek. Ortak tablo final sonuçlarını üye kayıtlarından okur.

- Ortak hazırlıkta Tukey ve Spearman incelemeleri eğitim gruplarıyla yapıldı. §3.8.1'de
  ortak one-hot dönüşümü yalnızca her katmanın eğitim parçasından öğrenildi. §4'te
  `most_frequent` kullanıldı. Önceki `prior` ile AP ve 0,5 eşiğindeki ölçütler aynı kaldı.
- Ece'nin incelenen PR sürümünde final bölümü `FINAL_TEST = False` ile kapalıydı.
  Veri bütünlüğü için oluşturulan parmak izi tüm satırlardaki hedefi de kapsıyordu.
  Bu, test etiketlerinin okunabildiği bir adımdır. Kendi başına performans ölçümü göstermez.
- Bir SS içinde F1'e başvurma önerisi Ece'nin CV sonuçları görüldükten sonra geldi.
  İlk protokol dört model için bir sadelik sırası öneriyordu. Sekiz modelin sırası ve RF ile ET
  arasındaki süre kuralı, ÇD sonuçları ve süreler görüldükten sonra, final testi açılmadan kesinleşti.
  [Ekip kararı](final_test_protokolu.md) bu zamanlamayla birlikte raporlanır.
- Bu belge güncellenirken test kümesinde yeni tahmin, skor veya kırılım üretilmedi.
  Geçmiş çalıştırmaların tamamı dosyalardan doğrulanamaz.

### Ramazan'ın bireysel notebook'unda erişim sınırları

- §1, katman eşlemesini doğrulamak için tüm satırlarda grup ve öznitelik sütunlarını okur.
  Hedef sütunu eğitim gruplarıyla filtrelenerek alınır. §5–8'deki karşılaştırmalar bu eğitim
  verisiyle yapılır.
- §9, Tablo 36 için yalnızca varsa Ramazan'ın sonuç kaydını okur. Model ayarlarını ve eşikleri
  sabit kararlarla karşılaştırır. Veri izinin biçimini kontrol eder ve yerel başlangıç kaydı
  varsa iki kaydı karşılaştırır. Ham veriden yeni bir iz hesaplamaz.
- §10'daki ölçüm kodu normal çalıştırmada devreye girmez. Ortak onaydan sonra yapılacak çağrı,
  veri izini hesaplarken 12 girdiyi, hedefi ve ayrım bilgisini tüm satırlar için kullanır.
  Bu çağrı eski bir sonucu doğrularken de veriyi okur. Geçerli bir sonuç varsa model yeniden
  eğitilmez ve yeni tahmin üretilmez.
- [Kayıt kontrolleri](ramazan_modelleme_kontrolu.md) yapay sonuçlarla sınandı. Bu kontroller,
  önceki denemelerin aşağıda açıklanan olası etkilerini ortadan kaldırmaz.

## İlk denetimin sonucu

**Mevcut kodda final test kümesiyle eğitim ya da performans değerlendirmesi görülmedi. Test bilgisinin kararlar
üzerindeki tüm etkileri ise kesin olarak doğrulanamıyor.**

**Ek (12.12.2026).** Ortak kod için bu sonuç değişmedi. Ancak Ece'nin ortak katmanlardan önce yaptığı ön denemede,
bugünkü final test satırlarının %79,8'i eğitim ve CV tarafındaydı ve bazı model kararları orada düşünüldü. Ortak
katmanlarda yeniden çalıştırmak bu etkiyi geri almaz (bkz. "Önceki ayrım çakışması").

| Kontrol | Durum | Kanıt |
|---|---|---|
| Ortak ayrımın test parçasıyla eğitim veya değerlendirme | İlk denetimde görülmedi | Ortak kukla model yalnızca eğitim katmanlarında çalıştı. Farklı bir ayrımla yapılan ön denemedeki satır çakışması aşağıda ayrıca açıklanıyor. |
| Ön işlemenin tüm veriden öğrenilmesi | Görülmedi | Ön işleyiciler eğitilmemiş olarak döner, her katmanda `fit(X.iloc[tr_idx])` ile eğitilir; `tests/test_preprocessing.py` |
| Test bilgisine bakılarak model, ayar ya da eşik seçimi | Ortak kodda görülmedi; **ön denemede dolaylı etki var** | Ortak kodda henüz model ya da ayar seçimi yok; temel model yalnızca CV'de çalıştı. Ön denemede ayar, eşik ve öznitelik kararları, bugünkü final testin %79,8'ini içeren bir eğitim kümesinde düşünüldü (aşağıda). |
| Test etiketli betimsel analiz | **Var, aşağıda açıklandı** | Eski notebook 1 §1.1–§1.6 (birleşik notebook'ta §1.1, §1.3, §2.2, §2.4); eski notebook 2'nin ilk sürümü; ön denemenin veri hazırlama notebook'u |
| Kararların test bilgisinden etkilenmemiş olması | **Kesin doğrulanamıyor** | Bazı kararlar tüm verinin etiket özetleri görüldükten sonra alındı; bazıları ön denemede düşünüldü (aşağıda) |

## Önceki tam veri incelemesi (açıklama)

Ayrım oluşturulmadan önce, final test kümesine düşecek satırlar da dahil olmak üzere **tüm veride** hedef etiketli
özetler incelendi:
- Sohbet sırasındaki ilk ön bakış (02.12.2026): tekilleştirme seçeneklerinin satır sayıları ve `sus` oranları.
- Tekilleştirme kontrolünde 44.217 satırın 4.420'si şüpheliydi. 16 grupta iki etiket de görüldü.
- Notebook 1 §1.1–§1.5:
  - dosya bazında `sus` ve `evil` sayıları,
  - tekilleştirme tablosu (`sus` oranları),
  - çelişkili gruplar,
  - `n_events` dağılımı,
  - 39.060 sayısının yeniden üretimi.

Ayrımdan sonra şu analizler de test etiketlerini içeriyordu:
- Notebook 1 §1.6: test kümesinin boyutu, şüpheli sayısı ve oranı (8.843 satır, 884 sus); tam veride test oranı (%2,69). Ayrım doğrulaması amacıyla yapıldı.
- Notebook 2'nin **önceki sürümü**: sunuculara göre `sus` ve `evil` dağılımı (Şekil 1) ve sınıf oranı tablosu tam veride hesaplanmıştı. **03.12.2026'da** bu analizler yalnızca eğitim gruplarıyla yeniden üretildi. Bu notebook'ta tam veri hâlâ belleğe yükleniyor ama test grupları hemen ayıklanıyor; hiçbir analize girmiyorlar.

**Sonradan eklenen dosyalar (03.12.2026, belgeleme düzenlemesi).** `scripts/data_dictionary_values.py` ve
`data_dictionary.md` yalnızca eğitim gruplarını kullanır. Betik test gruplarını yükledikten hemen sonra ayıklar ve hedefle
ilişkili istatistik üretmez. Notebook 1–3'te bu düzenlemede yalnızca metin hücreleri değişti (`--md-only`); kod
hücreleri ve çıktılar aynı kaldı, notebook'lar yeniden çalıştırılmadı.

## Önceki ayrım çakışması (Ece'nin ön denemesi; kayıt 12.12.2026)

**Ne oldu?** Ece, ortak katman dosyasını kullanmadan önce kendi veri hazırlama notebook'unda ayrı bir ayrım üretti ve
lojistik regresyon / random forest ön denemesini bu ayrımla yaptı. Ortamı Anaconda'ydı (scikit-learn 1.6.1, pandas 2.2.3,
numpy 2.1.3). Ortak dosya ise scikit-learn 1.9.1 ile üretilmişti.

**Girdiler aynıydı.** Ön denemenin hazır veri dosyası (`beth_hazir.csv`) ortak ana veriyle birebir aynı: 44.217 satır,
aynı satır sırası, aynı grup numaraları ve aynı tekrar sayıları. Grup eşleme izi de aynı (`c53f6059…`; aşağıda). Ayrım
kodunun mantığı da aynıydı: `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, ilk katman test, eğitimde ikinci bir
5 katlı ayrım.

**Ayrım neden farklı çıktı?** En olası neden scikit-learn sürümü:
- 1.6.1'in kaynak kodunda `shuffle=True` iken grupların sınıf sayıları karıştırılıyor, ama grup numaraları buna göre
  yeniden eşlenmiyor. 1.9.1'de yeniden eşleniyor.
- 1.8.0 sürüm notu (PR #32540): "Fix shuffle behaviour in model_selection.StratifiedGroupKFold. Now stratification among
  folds is also preserved when shuffle=True."
- Gözlem bununla uyumlu: ortak katmanların her birinde 707–708 şüpheli var, ön denemenin katmanlarında 698–713.

Ön denemenin ayrımı scikit-learn 1.6.1 ile yeniden üretilmedi. Bu yüzden neden "kesin" değil, "en olası" olarak kaydedildi.

**Çakışmanın büyüklüğü.** Satırlar 14 öznitelik + `sus` ile eşleştirildi. Sayım etiket analizi değildir, yalnızca satır
üyeliğidir.

| | Satır |
|---|---|
| Ortak final test kümesi | 8.843 |
| Bunlardan ön denemede eğitim/CV tarafında olan | **7.057 (%79,8; 7.054 grup)** |
| İki test kümesinde de bulunan | 1.786 |
| Ortak eğitimde olup ön denemenin test tarafında olan | 7.058 |

**Ön denemede yapılanlar** (dosyalardaki kod ve çıktılara göre):
- **Veri hazırlama notebook'u:** Ayrımdan önce **tüm veride** hedef etiketli EDA yapıldı. Kapsamı: sınıf dengesi,
  sunucu × dosya `sus`/`evil` tablosu, Şekil 1–4 (sunucu, `userId`, `processName`, `argsNum` ve `returnValue` işareti) ve
  türetilmiş özniteliklerin sınıfa göre ortalamaları. Bunlar final test satırlarının tamamını içerir.
- **LR/RF notebook'u** (ön denemenin eğitim kümesi, 35.373 satır):
  - sınıflara göre sayısal özetler ve karşılıklı bilgi
  - temel model, LR ve RF için çapraz doğrulama
  - süreç numaralı / numarasız karşılaştırma
  - görülmemiş süreç / ebeveyn gruplu CV
  - ayar araması ve 1-SS kuralı
  - katsayılar, OOF eşikleri, kalibrasyon ve permütasyon önemi
  - "tavan" hesabı
- Ön denemenin kendi test parçasıyla skorlama görülmedi. Ancak o denemenin eğitiminde
  ortak ayrımın 7.057 test satırı da yer aldı.

**Etkilenmiş olabilecek kararlar.** Bu kararlar, bugünkü final test satırlarının yaklaşık %80'inin etiketleri görülerek
düşünüldü:
- ana modellerden süreç numaralarının (`processId`, `parentProcessId`) çıkarılması (12.12.2026'da kesinleşti)
- LR ön işlemesi (log dönüşümleri, `returnSign`'ın çıkarılması)
- 1-SS kuralı
- LR ve RF ayar aralıkları ve seçilen değerler
- eşik değerleri
- kodlama karşılaştırmasının ertelenme gerekçesi

**12 Aralık 2026 tarihli çakışma kontrolünün kapsamı**

- Satır eşleştirmesi ve çakışma sayımı etiketsiz yapıldı. Dosya bütünlüğü için yalnızca zaten kayıtlı toplamlar (44.217
  satır, 4.420 `sus`, 16 çelişkili grup) yeniden doğrulandı.
- Hedef etiketli yeni hesaplar yalnızca ortak eğitim gruplarında yapıldı.
- Ön denemenin "tavan" değeri yeniden hesaplanmadı, çünkü o eğitim kümesi ortak final testin satırlarını içeriyor.
- Ters yön: ortak eğitim EDA'sı, veri sözlüğü değerleri ve temel model, ön denemenin test satırlarından 7.058'ini
  içeriyordu. Ön denemenin ayrımı bırakıldığı için bunun bir etkisi kalmadı.

**Sınırlılık (korunur).**
- Ön deneme sayıları "ön deneme" olarak kalır ve final tablolara girmez. LR ve RF, ortak katmanlarda ve ortak paket
  sürümleriyle yeniden çalıştırılacak.
- **Ortak katmanlarda yeniden çalıştırmak, ön denemede görülen bilginin kararlar üzerindeki etkisini geri almaz.**
- Final testin tek turda yapılması bu etkiyi ortadan kaldırmaz. Raporda ön denemenin
  tasarım kararlarına olası etkisi yazılır.

**Ön deneme dosyaları.** Hiçbiri silinmedi; şu an depoda değiller. Teslime girip girmeyecekleri ekipçe
kararlaştırılacak. Parmak izleri:

| Dosya | SHA-256 |
|---|---|
| `veri_isleme_vm (1).ipynb` | `a23a3a1feffd684d5986a7622495dccb17696b909dd7350a23664328180d895c` |
| `EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb` (ön deneme sürümü) | `85f96936c41804e3752862dbd9049c6562662bab06c4a3fcb9cdc478a18813fd` |
| `beth_hazir.csv` | `9649d8165f6cdbdd00aabd917bdc610c3354e5cc83570ba4a85e959a6d8afe67` |

**Ad çakışması uyarısı (12.12.2026).** Yeni notebook düzeninde `EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb` adı
**karşılaştırma** notebook'una verildi. Güncel planda bu dosya test çalıştırmaz. Yukarıdaki parmak izi (`85f96936…`) yalnızca ön deneme sürümüne
aittir; aynı addaki yeni dosya o ön deneme değildir ve ön deneme sayıları ona taşınmaz.

## Ortak hazırlık notebook'unun birleştirilmesi (12.12.2026)

Eski Ramazan_1 (veri hazırlığı), Ramazan_2 (EDA) ve Ramazan_3 (temel model + ortak ön işleme) tek notebook'ta
birleştirildi: `RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb`. Eski `_2` ve `_3` silindi (git geçmişinde duruyor).

**Bölüm karşılıkları** (bu kayıttaki eski bölüm numaraları için):

| Eski | Yeni |
|---|---|
| notebook 1 §1.0 (sözlük özeti) | §1.2 (veri sözlüğü, verinin kendisinden üretilir) |
| notebook 1 §1.1 / §1.2 | §1.1 / §1.3 |
| notebook 1 §1.3–§1.7 | §2.1–§2.5 |
| notebook 1 §1.8 (hazırlık günlüğü) | §5 |
| notebook 2 §2.1–§2.5 | §3.1, §3.2, §3.3, §3.6, §3.7 |
| notebook 3 §3.1 (kardinalite) | §3.8 |
| notebook 3 §3.2 (ortak kodlama tabloları) | **Çıkarıldı** — kodlama artık model notebook'larında |
| notebook 3 §3.3 (temel model) | §4 (`strategy="prior"`) |

**Hedef etiketi nerede kullanılıyor?**
- **Tam veride, ayrımdan önce** yalnızca üç zorunlu kontrol var:
  1. dosya bazında `sus`/`evil` sayılarının makaleyle karşılaştırılması (§1.1)
  2. `evil` ⇒ `sus` sızıntı kontrolü (§1.3)
  3. tekilleştirme ve çelişkili gruplar (§2.2)
- §2.4'te final test kümesinin yalnızca satır sayısı gösteriliyor. Tekil ve tekrarlı test verisindeki
  şüpheli oranları ile tüm veriye ait şüpheli kayıt özetleri kaldırıldı. Ayrıntılar aşağıda yer alıyor.
- **EDA'nın tamamı (§3) yalnızca eğitim gruplarında.** Tam veri ve test grupları §3'ün başında bellekten siliniyor.
  Ece'nin notebook'undan uyarlanan hedef etiketli tablolar ve şekil bu kuralla yeniden hesaplandı (Tablo 1b, 4a–4c,
  5, 7; Şekil 3). Veri sözlüğü tablosu (§1.2) ve değer aralığı kontrolü (§1.3) etiket kullanmıyor.

**Yeniden çalıştırma.** Notebook baştan yeniden çalıştırıldı (Python 3.13.1, paketler `requirements.txt` ile aynı).
- Katman dosyasının SHA-256 değeri işlemden önce ve sonra aynı: `ac279649…`.
- `data/processed/main.parquet`, `full.parquet`, `results/data_audit.json` ve `results/label_conflicts.json` bayt
  bayt aynı çıktı.
- Önceki notebook'lardaki bütün sayılar yeni çıktıda aynı. `results/cv/baseline_dummy.json` dosyasında yalnızca
  model adı değişti (`most_frequent` → `prior`); skorlar aynı.
- Final test kümesinde tahmin ya da skor üretilmedi.

## Geçmiş plan — final testte dört model (12.12.2026, artık geçerli değil)

- **Ne değişti?** Öneri, final testin yalnızca seçilen model için kullanılmasını öngörüyordu. Ekip (Ece onayladı) dört
  modelin ve temel modelin aynı tek değerlendirmede raporlanmasını istiyor.
- **Ne zaman?** Final test kümesinde herhangi bir model tahmini ya da skoru üretilmeden önce; henüz hiçbir model
  eğitilmedi. (Ayrımdan önce tüm veride görülen etiket özetleri yukarıda kayıtlı.)
- **Koşullar:** Model seçimi önceden CV ile yapılır. Öznitelikler, ayarlar, eşikler ve kırılımlar testten önce
  sabitlenir; test sonucuna göre hiçbir ayar ya da seçim değişmez. Ablation ve ek denemeler yalnızca CV'de yapılır.
- **Durum:** Öneriden değişiklik olduğu için **hocanın teyidi bekleniyor**. Onaylanmazsa yalnızca seçilen model
  değerlendirilir. Ayrıntılar: `reports/final_test_protokolu.md`.
- Bu değişiklik yukarıdaki sınırlılıkları (tam veri incelemesi, ön denemedeki ayrım çakışması) **ortadan kaldırmaz**.

## Test etiketleri ve veri ayrımıyla ilgili düzeltmeler (12.12.2026)

**Notebook'tan çıkarılan gereksiz test etiketi özetleri:**
- §2.4: final test kümesinin şüpheli sayısı ve oranı (artık yalnızca satır sayısı);
- §2.4: tam verinin test tarafındaki şüpheli oranı;
- §2.2: tekilleştirme tablosundaki tüm veri şüpheli sayıları ve oranları (ham veri dahil); sınıf oranları §3.2'de
  yalnızca eğitimde;
- §2.2: 39.060 karşılaştırmasındaki şüpheli oranları (yalnızca satır sayıları kaldı);
- §2.5: `data_audit.json` özetinin yazdırılması.

**Kalanlar ve nedeni:**
- Makaleyle doğrulama (§1.1);
- `evil` ⇒ `sus` kontrolü (§1.3);
- etiketi çelişen 16 grubun gösterimi (§2.2).

Üçü de ayrımdan önce zorunlu adımlar. `results/data_audit.json` dosyası değiştirilmedi; içinde tüm veriye ait
`raw_sus` ve `main_sus` duruyor (veri bütünlüğü kaydı).

**14 ve 12 sütun farkı.**
- Tekilleştirme ve grup ayrımı 14 sütunla, ana model 12 sütunla çalışıyor.
- Etiketsiz sayım: ana veri 12 sütunda 5.077 farklı girdi. Her CV katmanında doğrulama satırlarının %90,6–91,1'inin
  birebir aynı girdisi eğitim kısmında var.
- Yalnızca eğitim: 128 girdi (10.781 satır) iki etiketle görülüyor.
- Final test satırlarının eğitimde eşi olup olmadığı hesaplanmadı; protokolde önceden kayıtlı bir kırılım (§4.2).
- Bu durum bir sızıntı hatası değil, karar düzeyinde bir sınırlılık: grup ayrımı aynı model girdisinin iki tarafa
  düşmesini engellemiyor. Katman dosyası ve kararlar değişmedi.

**Diğer:**
- "Tek olay" ifadesi "tek 14 öznitelik birleşimi (142.401 kayıt)" olarak düzeltildi.
- "Sunucu" sayımları "`hostName` değeri" olarak düzeltildi.
- Bilinmeyen kategori açıklamaları kodla uyumlu hâle getirildi; iki yeni test eklendi.
- Hazırlık günlüğü, orijinal training dosyasındaki 1.269 şüpheliyi yazacak şekilde düzeltildi.

## Kararlar ve kaynakları

| Karar | Kaynağı | Değerlendirme |
|---|---|---|
| `hostName`, `timestamp` ana modelde yok | Proje Önerisi (bu incelemelerden önce) | Tam veri incelemesi kararı değiştirmedi. |
| `processName` ablation'ı | Proje Önerisi | Eğitim EDA'sı yalnızca riski not etti. |
| `userId` öznitelik olarak kalıyor | Proje Önerisi | "≥ 1000 → %100 şüpheli" bulgusu eğitim kümesinden; yalnızca sınırlılık olarak not edildi. |
| Tekilleştirme politikası: 14 öznitelik + `sus` | **Tüm verinin etiket özetleri görüldükten sonra seçildi** | Veri tanımı kararı olması etkilenme riskini ortadan kaldırmaz. **Yöntemsel sınırlılık** olarak raporlanır. |
| Çelişkili gruplarda iki etiketin de korunması | Tüm veride çelişkiler tespit edildikten sonra | Tekilleştirme `(öznitelikler, sus)` ile yapıldığı için **etiketi kullanır**. Politika şudur: çelişkili gruplarda bir etiket keyfi olarak seçilmez, iki etiket de korunur. |
| Grup bazlı ayrım ve CV | Tüm verideki çelişki ve tekrar analizinden sonra | Sızıntıyı önlemek için alındı; yine de tam veri incelemesinden sonra alındığı belirtilir. |
| Nadir kategori eşiği = 20 | Eğitim kümesi kardinalitesi, etiket kullanılmadı | Tablo ortak hazırlık notebook'unun §3.8 bölümünde (eski notebook 3 §3.1) kalıcı ve yeniden üretilebilir. Ekip ortak eşik olarak korudu (12.12.2026). |
| LR'ye `processId`/`parentProcessId` verilmemesi | Proje önerisi ve önceki proje notlarının §5.2 bölümü | — |
| HGB kategorik listesi (eski plan) | Eğitim kümesi kardinalitesi ve öneri | Ana HGB artık ortak one-hot dönüşümünü kullanacak. Ortak notebook §3.8.1 katman bazlı kontrolü içerir. |
| Ana modellerde süreç numaralarının olmaması (**kesinleşti 12.12.2026**; Ece önerdi, Ramazan onayladı) | Ece'nin ön denemesi (bugünkü final testin %79,8'ini içeren eğitim kümesi) | Ön denemeden etkilenmiş olabilir; ortak katmanlarda yeniden değerlendirmek bu etkiyi geri almaz. Asıl gerekçe anlam: numaralar işletim sisteminin süreç açılırken verdiği etiketlerdir. Karar ortak katmanlarda skor görülmeden sabitlendi ve yeni skorlara bakılarak geri alınmayacak. Kodda: `MODEL_FEATURES`, `tests/test_guards.py`. |
| LR ön işlemesi, ayar aralıkları, 1-SS kuralı, eşikler (ön deneme) | Aynı ön deneme | Ortak katmanlarda yeniden üretilecek; sınırlılık olarak raporlanır. |

## Katman dosyasının parmak izi

`results/group_splits.parquet` SHA-256 değeri: `ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f`.
3 Aralık 2026'daki ölçümde, düzeltmelerden önce ve sonra aynı değer kaydedildi.
Bu tarihsel karşılaştırma bağımsız olarak tekrarlanamadı. Sonraki kontrollerde dosyanın
parmak izi bu değerle karşılaştırılabilir. Git geçmişi yalnızca kaydedilmiş sürümleri gösterir.

`--md-only` modu, notebook 1'in çıktılarını korur. Ancak notebook'un geçmişte yeniden çalıştırılmadığını tek başına
kanıtlamaz.

**Kodla koruma (12.12.2026).** Değer bu tarihteki inceleme ve değişikliklerden sonra da aynı. Bundan sonra kod da
denetliyor:
- `load_splits()` dosyanın parmak izini doğrular; `attach_splits()` dosyayı bu fonksiyonla okur.
- `load_verified_splits()` ayrıca dosyadaki grupların veriyle aynı olduğunu ve "grup numarası → 14 öznitelik"
  eşlemesinin izini doğrular: `c53f6059d7e978d4a3905539dbd7e9c3ec9af79beffa36af0a62bc59e4febd1e`. Bu iz ana veride, tam
  veride ve ön denemenin CSV'sinde (pandas 2.2.3) aynı çıktı. Eşleme izi etiket kullanmaz.
- Notebook 1 ayrımı artık yalnızca okur. `save_splits()` var olan dosyanın üzerine yazmaz.
- Dosya eksikse ya da bir kontrol başarısız olursa yeni ayrım üretilmez, açık hata verilir.
- Testler: `tests/test_split_protection.py`. Hiçbir notebook'ta `make_group_splits(` ya da `save_splits(` çağrısı
  bulunmadığını da denetler.
- 12.12.2026'daki birleştirmede ortak hazırlık notebook'u baştan yeniden çalıştırıldı. Ayrım hücresi dosyayı okudu ve
  üç doğrulamadan geçti; tablolar 02.12.2026'daki ilk çalıştırmayla aynı çıktı.

**Ortam kuralı.** Anaconda da venv de kullanılabilir. Ancak ortak sonuçlar için paket sürümleri `requirements.txt` ile
aynı olmalıdır. Ayrım artık dosyadan okunduğu için sürüm farkı ayrımı değiştiremez, ama model sonuçlarını
değiştirebilir.

## Doğrulanmamış bilgiler

- Proje Önerisi'ndeki "yalnızca `hostName` ile F1 ≈ 0,95 (precision ≈ 0,907, recall ≈ 0,988)" sayısının hangi veri, ayrım ve yöntemle hesaplandığı **belirsiz**. Doğrulanmış bulgu olarak kullanılmaz. Gerekirse `hostName` ablation'ı bu projenin katmanlarıyla yeniden hesaplanır.
- İnsanların tam veride gördükleri bilgiden zihinsel olarak etkilenip etkilenmediği dosyalardan kanıtlanamaz. Bu kayıt yalnızca karar geçmişini belgeler.
- Ön deneme ayrımının farklı çıkmasının scikit-learn sürümünden kaynaklandığı, kaynak kod ve sürüm notuyla tutarlı. Ancak ayrım 1.6.1 ile yeniden üretilmedi.

## Final raporuna yansıması

- **§5 (EDA):** Hedef etiketli EDA'nın eğitim gruplarında yapıldığı yazılır; önceki tam veri incelemesi bir cümleyle belirtilir.
- **§6.1 ve §8.1:** Tekilleştirme politikasının ve grup bazlı ayrımın tam veri incelemesinden sonra seçildiği yazılır.
- **§10.2 (sınırlılıklar):** Test bilgisinin kararlar üzerindeki etkisinin kesin olarak dışlanamadığı yazılır.
- **§6.1, §8.1, §10.2 (ek, 12.12.2026):** Ön denemedeki ayrım çakışması (final testin %79,8'i) ve bu ön denemede düşünülen kararlar yazılır.
- **§9 (sonuçlar):** Final test sonucu verilirken bu sınırlılık hatırlatılır. Sonuç "tamamen bağımsız doğrulama" olarak sunulmaz.
- Ayrım korunur. Üyelerin tercihleri tek final turundan önce kaydedilir. Ekip tablosu sonuçları
  [güncel protokole](final_test_protokolu.md) göre okur.
