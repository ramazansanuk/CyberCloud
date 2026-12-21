# Ramazan Sanuk · Final test öncesi modelleme kontrolü

**Bireysel sonuç.** HGB, ortak beş katmanda ortalama 0,9324 AP ve 0,9083 F1 aldı.
En yüksek AP'den o modelin bir standart sapmasını çıkarınca alt sınır 0,9276 oldu.
Bu sınırı yalnızca HGB geçti. F1 ve sadelik adımlarına gerek kalmadı.

**Ekip sonucu.** Sekiz modelde HGB en yüksek AP ve F1 ortalamasına sahipti. Bir SS
sınırlarını HGB, RF ve ET geçti. Ekibin sadelik sırası RF ile ET'yi aynı düzeyde bıraktı.
ET'nin katman başına ortalama eğitim süresi 2,275 sn, RF'ninki 2,486 sn olduğu için ET seçildi.
ET, HGB'ye göre 4 şüpheli olayı daha yakaladı ve 14 ek yanlış alarm üretti. Bu sayılar
eğitim kümesindeki doğrulama kararlarıdır. [Ekip kaydı](../results/team_cv_selection.json)
ve [ölçümler](../results/rf_et_timing.json) final testinden önce hazırlandı.

## Ölçütler ve kanıtlar

[Ortak hazırlık](../notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb) ve
[bireysel modelleme](../notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb) için güncel FET445 modelleme ölçütleri esas alındı.
Aşağıdaki yüzdeler değerlendirme ağırlıklarıdır.

| Madde | Kontrol edilen çalışma | Durum |
|---|---|---|
| 1–2 · %15 | [Veri sözlüğü](../data_dictionary.md) ve ortak notebook §1–3. Kaynak, lisans, kayıt birimi, türler, roller, eksik yüzdeleri ve hedef dağılımı. Eğitim gruplarında dağılım, tekrar, Tukey sınırları, hedefle ilişkiler ve Spearman korelasyonu. | Kesin toplama tarihleri kaynakta belirtilmemiş. 5.091 uç gözlemin 1.096'sı şüpheli olduğu için bu kayıtlar korunmuş. |
| 3 · %20 | Ortak notebook §2–3 ve bireysel §4–6. Aynı 12 ham girdi ve one-hot dönüşümü. MI her eğitim parçasında Pipeline içinde öğreniliyor. Sütun adları ve kaç turda seçildikleri §4'te, tam eğitimdeki isimler JSON'da `params.feature_selection` içinde. | Dört algoritmada tüm sütunlarla MI karşılaştırıldı. Tam eğitimde MI 10 girdiyi temsil eden 50 sütun, seçimsiz sürüm 12 girdiyi temsil eden 109 sütun üretti. Ekipteki L1 karşılaştırması ayrıca kontrol edilecek. |
| 4 ve 6 · %25 | Bireysel §2–3, §7 ve §9. Ortak beş katman, iç doğrulama ile eşik, birincil AP, F1, recall ve precision. Tablo 36'da en iyi ortalamalar, örnek standart sapmaları, sütun sayıları, uyum süresi ve yorum yer alıyor. | ÇD tamamlandı. Son test değerleri tek final turuna kadar bekliyor. |
| 5 · %20 | Ortak §4 ve bireysel §5–6. En sık sınıfı veren kukla model, iki temel model ve iki topluluk modeli. | Dört aday da ÇD'de kukla AP'sini (0,09996) aştı. |
| 7 · %10 | Bireysel §7–8. Girdi önemleri, kaçırılan olaylar, yanlış alarmlar ve sonuç vermeyen denemeler. | Ekip tablosu, kişi başına katkı beyanı, IEEE kaynakçalı Word şablonu ve PDF rapor ekip aşamasında hazırlanacak. Güncel ölçütlerin §7'sindeki sayfa sınırı geçerli. |
| 8 · %10 | [Kurulum ve çalıştırma](../README.md), sürümler, göreli yollar, dosya adları ve tohum 42. | İki yerel notebook çalıştırıldı. Ece'nin dalı, GitHub ve ALMS teslimleri bu kontrolün dışında. |

## Çapraz doğrulama sonuçları

| Model | Seçim | AP | F1 | Recall | Precision | Yanlış alarm | Kaçırılan |
|---|---|---:|---:|---:|---:|---:|---:|
| Karar ağacı | MI | 0,9224 ± 0,0049 | 0,9025 ± 0,0070 | 0,8501 ± 0,0241 | 0,9630 ± 0,0262 | 119 | 530 |
| k-NN | MI | 0,9088 ± 0,0063 | 0,8425 ± 0,0448 | 0,8513 ± 0,0206 | 0,8415 ± 0,1095 | 622 | 526 |
| HGB | Tümü | 0,9324 ± 0,0048 | 0,9083 ± 0,0037 | 0,8640 ± 0,0091 | 0,9577 ± 0,0168 | 136 | 481 |
| AdaBoost | MI | 0,8932 ± 0,0077 | 0,8961 ± 0,0057 | 0,8719 ± 0,0074 | 0,9218 ± 0,0097 | 262 | 453 |

Ölçütler beş dış katmanın ortalaması ± örnek standart sapmasıdır. Hata sayıları toplamdır.
HGB'nin eğitim AP'si ile ÇD AP'si arasındaki fark 0,0086. Model ve ayar seçimi de aynı katmanlara
dayandığından bu fark tek başına yeni sunuculardaki performansı göstermez.

**Sınıf dengesi.** Karar ağacı ve HGB sınıf ağırlıkları, AdaBoost başlangıç örnek ağırlıkları kullanıyor.
Ana k-NN eğitimdeki tüm komşuları koruyor. Eşik ayarı sınıfların sayılarını değiştirmiyor.
Bireysel §8.7'de eğitim parçasında 1:1 alt örnekleme ayrıca uygulandı.
MI ile 50 sütun kullanıldığında dengeleme sonrası yanlış alarm sayısı 622'den 160'a indi. Bunun karşılığında 64 şüpheli olay daha kaçtı. F1 yükselse de birincil ölçüt AP 0,9088'den 0,8946'ya geriledi. Tüm sütunlarla ise hem yanlış alarm hem de kaçırılan olay sayısı arttı.

**Yanlışların dağılımı.** HGB'nin kaçırdığı 481 olayın 374'ünde aynı 12 girdi eğitimde iki etiketle
de yer almıştı. Yanlış alarmların 97'si ise o eğitim parçasında hiç görülmemiş girdilerdeydi.
14 sütunla tanımlanan gruplar ayrı tutulsa da süreç numaralarını çıkarınca aynı 12 girdinin
farklı katmanlarda görülmesi mümkün. Kullanıcı bilgisine güçlü bağımlılık da genellemeyi sınırlıyor.

## Tekrar çalıştırma ve sınırlar

- Ayrı bir çalışma kopyasında üç ham CSV ve sabit katman dosyasıyla başlandı.
  Hazır işlenmiş veri ve önceki CV kayıtları kullanılmadı. Python 3.13.1 ve
  `requirements.txt` sürümleriyle iki ayrı Jupyter çekirdeğinde önce ortak notebook
  (34 kod hücresi, yaklaşık 33 sn), ardından bireysel notebook
  (63 kod hücresi, yaklaşık 1239 sn) çalıştı. Süreler makine yüküne bağlıdır.
  Dört adayın kayıtları oluşturulduktan sonra 78 otomatik testin tamamı geçti.
- İki işlenmiş veri dosyası, veri sözlüğü değerleri, kukla model kaydı ve 13 şekil önceki
  dosyalarla birebir eşleşti. Dört modelin iki ana sürümünde katman puanları, eşikler, hata
  sayıları, seçim ve önem analizi önceki sonuçlarla karşılaştırıldı. Süreler her çalıştırmada
  değiştiğinden dosya özetleri aynı çalıştırmanın kendi JSON'larıyla doğrulandı.
- Ortak katman dosyasının SHA-256 değeri
  `ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f` olarak kaldı.
  Model notebook'unda `FINAL_TEST = False` korundu. Test tahmini veya test puanı üretilmedi.
- Ayrım öncesinde tam veri etiket özetleri görülmüştü. Ön denemenin farklı ayrımında bugünkü
  test satırlarının 7.057'si eğitim tarafındaydı. Bu eski temasın olası etkisi
  [bağımsızlık denetiminde](test_bagimsizligi_denetimi.md) açıklanıyor.
- Finalden önce iki üyenin seçimleri, eşikleri ve JSON yapıları
  [protokol §3](final_test_protokolu.md) üzerinden birlikte doğrulanmalı. Mevcut bireysel
  notebook'ta test tahmini yapan hücre yok. Tek final turunun kodu ve sonuçları daha sonra eklenecek.
