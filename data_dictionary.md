# Veri sözlüğü — BETH süreç kayıtları (CyberCloud)

Bu belge projede kullanılan bütün sütunları tanımlar: ham veride gelen 16 sütun, Proje Önerisi'ndeki 6 türetilmiş
öznitelik ve işleme sırasında eklediğimiz yardımcı sütunlar. Ortak hazırlık notebook'unun
(`RamazanSanuk_21040301028_CyberCloud_FET445_1`) §1.2 bölümünde, 1. hafta laboratuvarının düzeninde ve verinin
kendisinden üretilen bir özet sözlük tablosu var.

**Veri nereden geliyor?** Highnam ve çalışma arkadaşları, bulut ortamında dışarıdan gelen etkinliği gözlemlemek için tuzak sunucular (honeypot) kurdu. Ubuntu üzerinde çalışan iki sensörden biri Linux çekirdeğindeki süreç olaylarını eBPF ile izledi. Diğeri DNS trafiğini kaydetti. Bu projede yalnızca etiketli süreç kayıtlarını kullanıyoruz [1, Böl. 2, Tablo 2–3]. Verinin Kaggle dağıtımı CC0 (Public Domain) lisansıyla sunuluyor [2].

**Ne zaman toplandı?** Araştırmacılar 2021 tarihli makalede, 23 sunuculuk tam koleksiyon için ayrı zaman dilimlerine yayılmış yaklaşık beş saatlik gözlem bildiriyor [1]. Üç CSV dosyamız için kesin başlangıç ve bitiş tarihleri verilmemiş. `timestamp` sistemin açılışından itibaren geçen saniyeyi gösterdiğinden bu sütundan takvim tarihini çıkaramıyoruz.

**Neyi tahmin ediyoruz?** Üç dosyada toplam 1.141.078 olay kaydı ve 16 sütun var. Her satırda olayı tanımlayan 14 alan ile elle verilmiş iki etiket bulunuyor. Örneğin `processName` programın adını, `eventName` o programın gerçekleştirdiği işlemi gösteriyor. Hedefimiz `sus`. Kayıtların 173.514'ü şüpheli (%15,21), 967.564'ü normal (%84,79) olarak etiketlenmiş. `evil` bilinen kötü amaçlı etkinliği işaretliyor. Bu veride `evil = 1` olan her kayıtta `sus = 1` olduğu için `evil` modelin girdileri dışında tutuluyor (ortak notebook §1.3).

**Bir satır neyi temsil ediyor?** Ham veride her satır, bir bulut sunucusunda (honeypot) çekirdek düzeyinde kaydedilmiş
**tek bir olay kaydıdır**. Olayın türü `eventName` sütununda yazar (sayısal karşılığı `eventId`). Eğitim gruplarında
45 farklı olay adı var; örneğin `openat`, `close`, `socket`, `clone`, `prctl`. Kaydı hangi sürecin ürettiği ise
`processName` ve `processId` sütunlarında yazar. Örnek satırımızda `close` adlı bir süreç `prctl` olayını üretmiş:
süreç adı ile olay adı farklı şeylerdir. Makale bu kayıtları çekirdek düzeyindeki süreç kayıtları olarak tanıtıyor
[1, Tablo 3]; olay adlarının anlamlarını tek tek açıklamıyor. Bu nedenle iki sütuna ayrı roller verdik.

**Tablolardaki bilgilerin kapsamı**
- Sütun anlamları: Highnam vd. 2021 makalesinin Tablo 3'ü ve Ek A'sı [1]. Makaledeki İngilizce tanımlar
  Türkçeye çevrildi; makalede yazmayan bilgiler "doğrulanamadı" olarak işaretlendi.
- Değer aralıkları, farklı değer sayıları ve örnekler: `results/data_dictionary_values.json`
  (`python scripts/data_dictionary_values.py` ile üretilir). Bu sayılar **yalnızca eğitim gruplarından** hesaplandı
  (tam veride 943.954 satır, ana veride 35.374 satır). Eksik hücrelerin sayımı ise her tablonun tamamını kapsıyor.
- **Eksik (%)** sütunu için her alandaki eksik veya yalnızca boşluk içeren hücrelerin sayısını ilgili tablonun satır sayısına bölüp 100 ile çarptık. Ham alanların paydası üç CSV'deki 1.141.078 satırdır. Türetilmiş alanlarda ve yardımcı alanlarda, bulundukları işlenmiş tabloları kontrol ettik. `full.parquet` 1.141.078 kayıt, `main.parquet` 44.217 kayıt, `group_splits.parquet` 44.201 grup içerir. `[]` boş bir listedir. Test gruplarındaki `cv_fold = -1` ise ayrım işaretidir. Her ikisi de geçerli değerdir.
- **Örnek satır:** `labelled_training_data.csv` dosyasının ilk satırı (eğitim gruplarına düşüyor). Bütün "Örnek"
  sütunları bu tek satırdan gelir, böylece değerler birbiriyle tutarlıdır. Bu satır `sus = 1` etiketli; örnek
  olarak seçilmesi bir istatistik değildir.

## Kavramlar

- **Anlamsal tür:** Değerin gerçekte ne olduğu: sayısal (ölçüm ya da sayım), kategorik (etiket), ikili, metin, zaman.
- **Ölçüm düzeyi** (1. hafta): *nominal* (yalnızca eşit / farklı), *sıralı* (sıra var, aralıklar eşit değil),
  *aralık* (farklar anlamlı, sıfır keyfi), *oran* (gerçek sıfır var, "iki katı" demek anlamlı).
- **Saklama türü:** Değerin bilgisayarda hangi veri tipiyle tutulduğu (`int32`, `string` vb.). Okuma türleri
  `src/data.py` içindeki `DTYPES` sözlüğünden gelir.
- **Sayıyla saklanan kimlikler gerçek bir ölçüm değildir.** `processId`, `userId`, `eventId`, `mountNamespace` gibi
  sütunlar tamsayı olarak saklanıyor, ama bunlar birer etikettir. 381 numaralı süreç, 190 numaralı süreçten "iki kat
  büyük" değildir; ortalamaları da anlamsızdır. Bu yüzden ölçüm düzeyleri **nominal**dir. Kimlik numaraları bu belgede
  binlik ayırıcı olmadan yazıldı.
- **Saklamak ile modele vermek aynı şey değildir.** Bir sütunun işlenmiş dosyalarda bulunması, onun model girdisi
  olduğu anlamına gelmez. Ana model girdileri yalnızca `src/features.py` içindeki `MODEL_FEATURES` listesindeki 12
  sütundur; `model_inputs()` bu listenin dışındaki her sütunu reddeder. `FEATURES` (14 sütun) tekilleştirme ve grup
  anahtarıdır; farkı süreç numaralarıdır (`processId`, `parentProcessId`), bunlar yalnızca ablation'da denenir.

**Rol etiketleri:** **Girdi** (ana modele girer) · **Türetme kaynağı** (yalnızca bir öznitelik türetmek için okunur)
· **Ablation** (yalnızca ek denemede) · **Hedef** · **Sızıntı** (hedefi açığa vurduğu için asla girdi olmaz) ·
**Okunabilirlik** (tablolarda anlaşılırlık için tutulur) · **Meta** (izleme, ayrım ya da ağırlık bilgisi) ·
**Kullanılmaz** (model girdisi olarak kullanılmaz).

---

## 1. Ham sütunlar (16)

Sıra, CSV dosyasındaki sıradır. "Değerler" sütunu eğitim gruplarında görülen aralığı ya da değerleri gösterir.

| Sütun | Anlam [1, Tablo 3] | Anlamsal tür · ölçüm düzeyi | Birim / değerler (eğitim) | Saklama | Eksik (%) | Örnek | Rol | Gerekçe |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `timestamp` | Sistemin açılışından bu yana geçen süre | Zaman · oran ölçeği (sıfır = açılış anı) | Saniye; 124,4–3.954,6 | `float64` | 0,00 | 1809.495787 | Ablation | Her sunucunun açılış anı farklı, bu yüzden sunucular arasında karşılaştırılamaz. Sunucu ve saldırı zamanını taşıyabilir; ana modele girmez. |
| `processId` | Kaydı üreten sürecin numarası | Kategorik · nominal (kimlik) | 592 farklı değer; 1–8619 | `int32` | 0,00 | 381 | Türetme kaynağı · ablation | Makaleye göre 0, 1, 2 işletim sistemine ayrılmış, diğer numaralar süreç açılırken rastgele verilir [1, Ek A]. Ana modele girmez (karar 12.12.2026): numara olayın değil, o oturumdaki sürecin etiketi. Modele yalnızca `isOSProcess` girer. |
| `threadId` | Kaydı üreten iş parçacığının numarası | Kategorik · nominal (kimlik) | İş parçacığı kimliği | `int64` (CSV) | 0,00 | 7337 | Kullanılmaz | Rastgele kimlik; makale de yararlı bulmamış [1, Ek A]. |
| `parentProcessId` | Kaydı üreten sürecin üst (ebeveyn) sürecinin numarası | Kategorik · nominal (kimlik) | 257 farklı değer; 0–7672 | `int32` | 0,00 | 1 | Türetme kaynağı · ablation | `processId` ile aynı mantık ve aynı karar; modele yalnızca `isOSParent` girer. |
| `userId` | Kaydı üreten kullanıcının oturum kimliği | Kategorik · nominal (kimlik); 1000 eşiği anlamlı | 8 değer: 0, 100, 101, 102, 103, 109, 1000, 1001 | `int32` | 0,00 | 100 | Girdi · türetme kaynağı | Linux'ta işletim sistemi etkinliği < 1000, oturum açan kullanıcılar ≥ 1000 [1, Ek A]. Etiketleme kuralıyla bağı için bkz. §5. |
| `mountNamespace` | Sürecin hangi bağlama (mount) kısıtlamaları içinde çalıştığı | Kategorik · nominal (kimlik) | 6 değer: 4026531840, 4026532217, 4026532229, 4026532231, 4026532232, 4026532288 | `int64` | 0,00 | 4026532231 | Girdi · türetme kaynağı | En yaygın değer 4026531840'tır ve `userId` ≥ 1000 olan bütün kayıtlarda bu değer görülür [1, Ek A]. Diğer değerlerin anlamı doğrulanamadı. |
| `processName` | Çalıştırılan komutun adı | Kategorik · nominal (metin) | 227 farklı değer; 1–15 karakter [1, Ek A] | `string` | 0,00 | close | Girdi · ablation (çıkarılarak) | Makaleye göre elle incelemede en kritik alanlardan biri. Saldırgan bu adı değiştirebilir [1, Ek A]; ayrıca bazı adlar tek saldırıya özgü olabilir. Bu yüzden çıkarılarak da denenir. |
| `hostName` | Sunucunun adı | Kategorik · nominal | 12 farklı değer (`ubuntu` hem training hem validation dosyasında) | `string` | 0,00 | ip-10-100-1-120 | Ablation | Sunucu kimliği taşır; şüphelilerin büyük kısmı tek sunucudan gelir. Ana modele girmez. 12 farklı ad, kesin olarak 12 farklı sunucu demek değildir. |
| `eventId` | Kaydı üreten olayın kimliği | Kategorik · nominal (kod) | 45 farklı değer; 2–1010 | `int32` | 0,00 | 157 | Girdi | `eventName` ile birebir eşleşir; ikisinden yalnızca biri modele girer. Hangi numaralandırma şemasının kullanıldığı makalede belirtilmiyor. |
| `eventName` | Kaydı üreten olayın adı | Kategorik · nominal (metin) | 45 farklı değer | `string` | 0,00 | prctl | Okunabilirlik | `eventId` ile birebir; tablolarda okunabilirlik için tutulur, modele girmez. |
| `stackAddresses` | Süreçle ilgili bellek adresleri listesi | Metin (değişken uzunlukta liste) · ölçüm düzeyi yok | Liste; eğitimde uzunluk 0–20 | `string` | 0,00 | `[140662171848350, 11649800180280676]` | Türetme kaynağı | Adreslerin kendisi yorumlanamıyor; makale bu alanı atmış [1, Ek A]. Biz yalnızca listenin uzunluğunu (`stackDepth`) kullanıyoruz. İşlenmiş dosyalarda saklanmaz. |
| `argsNum` | Argüman listesinin uzunluğu | Sayısal · kesikli sayım (oran) | 0–5 adet | `int16` | 0,00 | 5 | Girdi | Makale olduğu gibi kullanmış [1, Ek A]. |
| `returnValue` | Olayın döndürdüğü değer (çıkış durumu) | Sayısal · kesikli; işareti anlamlı, büyüklüğün birimi olaya göre değişir | 1.174 farklı değer; −115–32.768 | `int64` | 0,00 | 0 | Girdi · türetme kaynağı | Negatif = hata, 0 = başarı, pozitif = başarı + ek bilgi [1, Ek A]. Pozitif değerlerin büyüklüğü neyi ölçüyor, doğrulanamadı. |
| `args` | Sürece verilen argümanların listesi | Metin (sözlük listesi) · ölçüm düzeyi yok | Argüman listesi | `string` (CSV) | 0,00 | `[{'name': 'option', 'type': 'int', 'value': 'PR_SET_NAME'}, …]` (5 öğe) | Kullanılmaz | Yapılandırılmamış ve büyük bir alan; makale de kullanmamış [1, Ek A]. |
| `sus` | Olayın şüpheli olarak etiketlenip etiketlenmediği | İkili · nominal | 0 = değil, 1 = şüpheli | `int8` | 0,00 | 1 | **Hedef** | Pozitif sınıf `sus = 1`. Etiketler tek bir değerlendiricinin elle verdiği etiketlerdir [1, dipnot 3]. |
| `evil` | Olayın bilinen kötü amaçlı olay olup olmadığı | İkili · nominal | 0 = değil, 1 = kötü amaçlı | `int8` | 0,00 | 0 | **Sızıntı** | `evil = 1` olan her kayıt `sus = 1`'dir; hedefi doğrudan açığa vurur. Hiçbir zaman girdi olmaz. |

**Notlar.**
- `threadId` ve `args` sözlük ve kalite kontrollerinde okunur. İşlenmiş dosyalarda saklanmaz.
- Ham CSV'de eksik ya da boş hücre yok (ortak hazırlık notebook'u, §1.3).
- `sus` ile `evil` makalede iki ayrı bayrak olarak tanımlanıyor. Şüpheli olaylar olağandışı etkinlik ya da aykırı
  değerlerdir; kötü amaçlı olaylar sisteme dışarıdan gelen kötü niyetli varlığı gösterir [1, §2.2].

## 2. Türetilmiş öznitelikler (6)

Hepsi **sabit kurallarla** hesaplanır ve veriden bir şey öğrenmez. Her satır yalnızca kendi değerlerine bakar. Bu
yüzden ayrımdan önce hesaplanmaları sızıntı yaratmaz. Kurallar makalenin Ek A'sından [1] ve Proje Önerisi'nden gelir;
kod: `src/features.py`, `add_derived_features()`.

| Öznitelik | Kaynak sütun | Kural | Anlamsal tür · ölçüm düzeyi | Değerler (eğitim) | Eksik (%) | Saklama | Örnek | Rol ve gerekçe |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `stackDepth` | `stackAddresses` | Listenin uzunluğu; liste gerçekten ayrıştırılır (`ast.literal_eval`), boş liste `[]` = 0 | Sayısal · kesikli sayım (oran) | 0–20; 18 farklı değer | 0,00 | `int16` | 2 | Girdi. Adreslerin kendisi yorumlanamadığı için yalnızca uzunluk özetlenir. Virgül saymak `[]` için yanlışlıkla 1 verir (bkz. ortak hazırlık notebook'u §2.2, 39.060 açıklaması). |
| `returnSign` | `returnValue` | < 0 → −1 (hata), = 0 → 0 (başarı), > 0 → 1 (başarı + ek bilgi) | Kategorik · nominal (3 durum) | −1, 0, 1 | 0,00 | `int8` | 0 | Girdi. Makale aynı eşlemeyi kullanmış. −1, 0 ve 1 üç ayrı dönüş durumunu temsil eder. |
| `isOSProcess` | `processId` | `processId` ∈ {0, 1, 2} ise 1 | İkili · nominal | 0, 1 | 0,00 | `int8` | 0 | Girdi. Bu üç numara işletim sistemine ayrılmış; diğerleri rastgele verilir. |
| `isOSParent` | `parentProcessId` | `parentProcessId` ∈ {0, 1, 2} ise 1 | İkili · nominal | 0, 1 | 0,00 | `int8` | 1 | Girdi. Aynı mantık, üst süreç için. |
| `isSystemUser` | `userId` | `userId` < 1000 ise 1 | İkili · nominal | 0, 1 | 0,00 | `int8` | 1 | Girdi. İşletim sistemi kullanıcısı ile oturum açan kullanıcıyı ayırır. |
| `isDefaultMount` | `mountNamespace` | `mountNamespace` = 4026531840 ise 1 | İkili · nominal | 0, 1 | 0,00 | `int8` | 0 | Girdi. Makale de bu ikili eşlemeyi kullanmış. |

Ana model girdilerinin tamamı (12, `MODEL_FEATURES`): `userId`, `mountNamespace`, `processName`, `eventId`, `argsNum`,
`returnValue` ve yukarıdaki 6 türetilmiş öznitelik. `processId` ve `parentProcessId` tekilleştirme anahtarında (14
sütunluk `FEATURES`) kalır ama hiçbir ana modele girmez; yalnızca ablation'da denenir (karar 12.12.2026, ortak hazırlık notebook'u §2.5).
Sonucu: ana veride 14 sütun ve `sus` birlikte tekil. Etiketi çelişen 16 grupta aynı 14 değere karşılık iki satır var. Yalnızca süreç numaralarında ayrışan
satırlar model için aynı girdidir (ana veride 5.077 farklı 12 sütunluk girdi; ayrıntı notebook §2.5 ve §3.2).

## 3. Yardımcı sütunlar

Bu sütunlar veriyi işlerken eklendi. **Hiçbiri model girdisi değildir.** Bir kısmı doğrudan etiketten türetildiği için
girdi olması zaten sızıntı olurdu (`n_evil`, `label_conflict`).

| Sütun | Bulunduğu dosya | Anlam | Tür | Değerler (eğitim) | Eksik (%) | Saklama | Örnek | Rol |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `source_file` | `full.parquet` | Kaydın geldiği orijinal dosya | Kategorik · nominal | training, validation, testing | 0,00 | `category` | training | Meta. Orijinal `testing` dosyası ile bizim **final test kümemiz** aynı şey değildir (bkz. `set`). |
| `source_row` | `full.parquet` | Kaydın kendi dosyasındaki satır sırası (0'dan başlar) | Kimlik | 0–763143 | 0,00 | `int64` | 0 | Meta. Ham satırı geri bulmayı sağlar. |
| `feature_group` | `full.parquet`, `main.parquet`, `group_splits.parquet` | Tekilleştirmedeki 14 özniteliği aynı olan satırların grup kimliği; sıralı gruplama ile her çalıştırmada aynı numara | Kimlik | 0–44200 (eğitimde 35.361 grup) | 0,00 | `int32` | 926 | Meta. **Ayrım birimi:** aynı grup asla iki tarafa bölünmez. |
| `row_id` | `main.parquet` | Ana verideki satır numarası | Kimlik | 0–44216 | 0,00 | `int64` | 926 | Meta. |
| `n_events` | `main.parquet` | Bu (öznitelikler, `sus`) birleşiminin ham veride kaç kez geçtiği | Sayısal · sayım (oran) | 1–142.401 | 0,00 | `int64` | 1 | Meta. Tekrar sıklığını betimler. Model girdisi olarak kullanılmaz. `n_events` ağırlıklı değerlendirme kapsam dışı bırakıldı. |
| `n_evil` | `main.parquet` | Birleşimin ham kayıtlarından kaçında `evil = 1` | Sayısal · sayım | 0–142.401 | 0,00 | `int64` | 0 | Meta, yalnızca betimleme. `evil`'den türediği için asla girdi olmaz. |
| `n_hosts` | `main.parquet` | Birleşimin geçtiği farklı `hostName` sayısı | Sayısal · sayım | 1–11 | 0,00 | `int64` | 1 | Meta. Bir satırın birden fazla sunucudan gelebildiğini gösterir; bu yüzden `hostName` ana veride tek bir değer olarak tutulamaz. |
| `n_source_files` | `main.parquet` | Birleşimin geçtiği farklı dosya sayısı | Sayısal · sayım | 1–3 | 0,00 | `int64` | 1 | Meta. |
| `group_size` | `main.parquet` | Grubun tam verideki toplam satır sayısı (iki etiket birlikte) | Sayısal · sayım | 1–142.401 | 0,00 | `int32` | 1 | Meta. |
| `label_conflict` | `main.parquet` | Grubun ham veride iki etiketi de taşıyıp taşımadığı | İkili | False, True | 0,00 | `bool` | False | Meta. Etiketten türediği için asla girdi olmaz. |
| `set` | `group_splits.parquet` (birleştirilince) | Grubun düştüğü taraf: `train` ya da `test` (final test kümesi) | Kategorik · nominal | train, test | 0,00 | `str` | train | Ayrım. |
| `cv_fold` | `group_splits.parquet` (birleştirilince) | Eğitim gruplarının CV katmanı; test grupları için −1 | Kategorik · nominal (numaranın sırası anlamsız) | 0–4; testte −1 | 0,00 | `int8` | 1 | Ayrım. Bütün modeller aynı katmanları kullanır. |

**İki ayrı görev.** `n_events` ve `feature_group` farklı işler görür:
- **Tekilleştirme** (`n_events`) tekrarların **ağırlığını** azaltır: ham veride binlerce kez geçen bir 14 öznitelik
  birleşimi, ana veride bir kez sayılır. Kaç kez geçtiği bilgisi kaybolmaz, `n_events` sütununda durur.
- **Grup bazlı ayrım** (`feature_group`, `set`, `cv_fold`) **aynı 14 öznitelik birleşiminin** iki tarafa düşmesini
  engeller. Tekilleştirme bunu tek başına sağlamaz: etiketi çelişen bir grubun iki satırı ana veride de aynı öznitelikleri
  taşır; tam veride ise aynı birleşim binlerce satırda tekrarlanır. Grup ayrımı bu satırların hepsini aynı tarafa koyar.
- **İkisi de 14 sütunla çalışır; ana model 12 sütun görür.** Yalnızca süreç numaralarında ayrışan satırlar farklı gruplara
  ve farklı taraflara düşebilir, ama model için aynı girdidir. Her CV katmanında doğrulama satırlarının ≈ %91'inin birebir
  aynı girdisi eğitimde var (ortak hazırlık notebook'u §2.5).

## 4. Hangi sütun nerede saklanıyor, hangisi modele giriyor?

| Sütun grubu | Ham CSV | `full.parquet` | `main.parquet` | Model girdisi |
|---|---|---|---|---|
| 8 ham öznitelik (`processId` … `returnValue`) | var | var | var | **evet**, `processId` ve `parentProcessId` hariç (yalnızca ablation) |
| 6 türetilmiş öznitelik | yok | var | var | **evet** |
| `sus` | var | var | var | hayır (hedef) |
| `evil` | var | var | yok (`n_evil` var) | hayır (sızıntı) |
| `eventName` | var | var | var | hayır (okunabilirlik) |
| `hostName`, `timestamp` | var | var | yok | Hayır. Tekil bir kayıt birden fazla sunucuya veya zamana karşılık gelebilir. Bu iki alanla yapılacak ek deney henüz kararlaştırılmadı. |
| `stackAddresses` | var | yok (`stackDepth` var) | yok | hayır |
| `threadId`, `args` | var | yok (okunmaz) | yok | hayır |
| Yardımcı sütunlar (§3) | yok | kısmen | kısmen | hayır |

## 5. Doğrulanamayan ya da dikkat isteyen bilgiler

- **Etiketin nasıl verildiği.** Etiketler tek bir değerlendirici tarafından elle verilmiş; makale bunlara endüstriyel
  sistemlerde tek başına güvenilmemesi gerektiğini söylüyor [1, dipnot 3]. Makaleye göre honeypot kapsamında **her
  harici kullanıcı trafiği şüpheli** sayılmış [1, dipnot 4]. Yani `userId` (ve `isSystemUser`) ile `sus` arasındaki
  ilişkinin bir kısmı etiketleme kuralından gelebilir. EDA'da eğitim kümesindeki `userId` ≥ 1000 kayıtlarının
  tamamının şüpheli çıkması bu kuralla uyumlu (ortak hazırlık notebook'u, §3.6).
- **"Harici kullanıcı" saldırgan demek değildir.** Bu projede harici kullanıcı yalnızca `userId` ≥ 1000 olan, yani
  işletim sistemi hesabı olmayan kullanıcı anlamına gelir. Makale, bu trafiğin bir kısmının bulut sağlayıcısı
  tarafından başlatıldığını belirtiyor [1, dipnot 4]. "Şüpheli" etiketi de kesin bir saldırı kanıtı değildir; bilinen
  kötü amaçlı olaylar ayrıca `evil` sütununda işaretlenmiş.
- **`returnValue` büyüklüğü.** İşaretin anlamı makalede tanımlı. Pozitif değerlerin neyi ölçtüğü olaya göre değişiyor
  ve makalede açıklanmıyor.
- **`mountNamespace`.** Makale yalnızca 4026531840 değerini açıklıyor. Diğer beş değerin anlamı doğrulanamadı.
- **`userId` değerleri.** 100–109 aralığındaki değerlerin hangi sistem hesaplarına ait olduğu doğrulanamadı; yalnızca
  < 1000 / ≥ 1000 ayrımı makalede tanımlı.
- **`eventId`.** Makale "olayı üreten kimlik" diyor; hangi numaralandırma şemasının kullanıldığı belirtilmiyor.
- **`timestamp`.** Birimi saniye ve sıfır noktası her sunucunun açılışı. Sunucular arasında aynı saat anlamına gelmez.
- **`hostName`.** 12 farklı değer var, makale 13 sunucudan söz ediyor. `ubuntu` adının iki dosyada geçmesi, bu
  kayıtların aynı sunucudan geldiğini kanıtlamaz; bu yüzden fark bir çelişki olarak yorumlanmaz.
- **Kayıtların aynı olması.** Makale, verideki doğal tekrarların gerçek kayıtları yansıttığı için korunduğunu
  belirtiyor [1, §2.2]. Bizim tekilleştirmemiz ham veriyi değiştirmez; tekrar sayıları `n_events` sütununda saklanır.

## Kaynaklar

[1] K. Highnam, K. Arulkumaran, Z. Hanif ve N. R. Jennings, “BETH Dataset: Real Cybersecurity Data for Unsupervised Anomaly Detection Research,” *Proc. CAMLIS 2021*, CEUR Workshop Proceedings, c. 3095, ss. 1–12, 2021. [Çevrimiçi]. Erişim: [Tam metin](https://ceur-ws.org/Vol-3095/paper1.pdf).

[2] K. Highnam, “BETH Dataset,” Kaggle, veri seti, CC0: Public Domain. [Çevrimiçi]. Erişim: [Veri sayfası](https://www.kaggle.com/datasets/katehighnam/beth-dataset).
