# Final test protokolü — TASLAK

**Durum:** Taslak (12.12.2026). Ekip kararı: dört model de final testte bir kez değerlendirilecek. Bu karar Proje
Önerisi'nden bir değişiklik ve **hocanın teyidini bekliyor** (bkz. §1). Mevcut kodda final test kümesiyle model
eğitimi, tahmin ya da skor görülmedi. Ancak ayrımdan önce tüm veride etiket özetleri görüldü (bkz. §7 ve denetim kaydı).
Ramazan'ın isteğiyle hazırlanan bu taslak, Ece ve Ramazan'ın incelemesini ve teknik kontrolü bekliyor.
**[EKİP KARARI]** ile işaretli maddeler henüz kararlaştırılmadı.

"Final test kümesi", birleşik ana veriden `feature_group` bazında ayrılan %20'lik kümedir: 8.843 satır
(`results/group_splits.parquet`, `set == "test"`, SHA-256 `ac279649…`). Orijinal `labelled_testing_data.csv`
dosyasıyla aynı şey değildir.

---

## 1. Neden bir protokol?

Yönerge final test kümesinin **yalnızca bir kez, en sonda** kullanılmasını ve ayarların eğitim verisinde çapraz
doğrulamayla seçilmesini istiyor. Test sonucunu gördükten sonra herhangi bir ayar değişirse, test artık bağımsız bir
ölçüm olmaz. Bu dosya, test kullanılmadan **önce** neyin sabitleneceğini, testin nasıl tek seferde çalıştırılacağını
ve sonuçların nasıl raporlanacağını yazılı hâle getiriyor.

**Öneriden değişiklik.** Proje Önerisi şöyle diyordu: test kümesi yalnızca seçilen model için en sonda bir kez kullanılır.
Ekip (12.12.2026) dört modelin de aynı tek seferlik değerlendirmede raporlanmasını istiyor. Yönerge bunu yasaklamıyor;
şablonun §9.1 açıklaması ise yalnızca seçilen modelin test sonucunu anıyor.
- **Hoca onaylarsa:** dört model ve temel model aynı tek çalıştırmada değerlendirilir (§5).
- **Hoca onaylamazsa:** yalnızca seçilen model değerlendirilir. Diğer modeller CV sonuçlarıyla raporlanır. Protokolün
  geri kalanı değişmez.

**Hocaya sorulacak soru (taslak):** "Model seçimini eğitimdeki çapraz doğrulamayla, test kümesine bakmadan yapıp
sabitledikten sonra, final test kümesinde seçilen modelin yanında diğer üç modeli ve temel modeli de aynı tek
değerlendirmede raporlamamız uygun mu? Seçim test sonuçlarına göre değişmeyecek."

---

## 2. Model seçimi (testten önce, yalnızca CV ile)

- **Birincil ölçüt:** 5 katmanlı CV'de PR-AUC (Average Precision) ortalaması. Bütün modeller aynı katmanları kullanır.
- **"Daha iyi" kuralı (proje_kararlari.md §4):** Bir model diğerinden ancak ortalama farkı standart sapmadan büyükse "daha iyi"
  sayılır.
- **Eşitlik durumu: [EKİP KARARI].** Öneri: en iyi modelin ortalamasından bir standart sapma içinde kalan modeller
  arasında daha basit olan seçilir (LR < DT < RF < HGB). Alternatif: eşitlikte F1 ortalaması belirleyici olur.
- **Başarı ölçütü (önerideki §3.6, değişmedi):** PR-AUC temel modelin (CV'de 0,09996 ± 0,00005) açıkça üzerinde, şüpheli
  sınıfta F1 ≥ 0,80. Ölçüt seçimi etkilemez; seçilen modelin ölçütü geçip geçmediği raporlanır.
- **Seçim kaydı:** Seçilen model ve gerekçesi, test çalıştırılmadan önce `results/model_selection.json` dosyasına ve
  karşılaştırma notebook'una yazılır ve commit edilir.

---

## 3. Testten önce sabitlenecekler (kontrol listesi)

Her model için (LR, DT, RF, HGB) ve temel model için:

| # | Madde | Nereden gelir | Durum |
|---|---|---|---|
| 1 | Girdi sütunları: `MODEL_FEATURES` (12) ya da belgelenmiş bir alt kümesi; `model_inputs()` ile | Ortak kural; model notebook'u | ☐ |
| 2 | Ön işleme `Pipeline`'ı (kodlama, ölçekleme, dönüşüm; nadir eşiği 20) | Model sahibinin notebook'u | ☐ |
| 3 | Hiperparametreler (CV ile seçilmiş; arama aralıkları ve seçilen değerler kayıtlı) | Model sahibinin notebook'u | ☐ |
| 4 | Sınıf dengesizliği ayarı (`class_weight`) | Model sahibinin notebook'u | ☐ |
| 5 | Karar eşiği: OOF tahminlerinden seçilmiş tek bir sayı. Seçim kuralı **[EKİP KARARI]**: öneri, F1'i en büyük yapan eşik (`select_threshold`) | Model sahibinin notebook'u | ☐ |
| 6 | Son eğitim: seçilen ayarlarla **bütün eğitim kümesinde** (35.374 satır) yeniden eğitim; `random_state = 42` | Ortak kural | ☐ |
| 7 | Metrikler: PR-AUC (birincil), F1, recall, precision, accuracy; karışıklık matrisi | proje_kararlari.md §3.5 | ☐ |
| 8 | Kırılımlar (§4) | Bu protokol | ☐ |
| 9 | Belirsizlik gösterimi (§4) **[EKİP KARARI]** | Bu protokol | ☐ |
| 10 | Paket sürümleri `requirements.txt` ile aynı; Python 3.13 | Ortak kural | ☐ |
| 11 | Kodun commit kimliği (hash) not edildi; çalışma dizini temiz | Bu protokol | ☐ |

Ek denemeler testten önce CV'de tamamlanır ve **teste girmez**:
- `hostName` / `timestamp` ablation'ı
- `processName` ekli ve eksik
- süreç numaralı ablation
- DT'de one-hot ile sıra kodu karşılaştırması
- duyarlılık analizi (tekilleştirilmiş ve tekrarlı eğitim)

---

## 4. Kırılımlar ve belirsizlik (önceden kayıt)

Testte yalnızca aşağıdaki kırılımlar raporlanır; sonradan yeni kırılım eklenirse "sonradan eklenen, keşif amaçlı" diye
ayrıca işaretlenir.

1. **Bütün test kümesi**, ağırlıksız: her (14 öznitelik, `sus`) birleşimi bir satır (birincil sonuç).
2. **Eğitimde aynı girdili eşi olan ve olmayan test satırları.** Gruplar 14 sütunla tanımlandı; modeller ise 12 sütun
   kullanıyor. Bu yüzden bir test satırının 12 sütunluk girdisi eğitimde birebir görülmüş olabilir. CV'de bu oran her
   katmanda ≈ %91 (ortak hazırlık notebook'u §2.5, etiketsiz sayım); test tarafındaki oran test anına kadar hesaplanmaz. İki alt kümenin
   satır sayısı, pozitif oranı ve metrikleri ayrı verilir. Aynı ayrım CV'de de raporlanır (proje_kararlari.md §7, madde 7).
3. **`n_events` ağırlıklı sonuç: [EKİP KARARI].** Ham sıklık dağılımına göre ikincil bir bakış. Pozitif oranı farklı
   olduğu için ayrı satırda, kendi "beceri yok" referansıyla verilir.
4. **Hata analizi** (yalnızca seçilen model): kaçırılan şüpheliler ve yanlış alarmlar hangi `processName`, `eventName`,
   `userId` gruplarında? Bu analiz betimseldir; sonucuna göre model ya da eşik değişmez.

Her tabloda değerlendirme kümesinin satır sayısı ve pozitif oranı (PR-AUC'nin "beceri yok" referansı) birlikte verilir.

**Belirsizlik: [EKİP KARARI].**
- **Seçenek A (öneri):** Nokta tahminine ek olarak, `feature_group` bazında yeniden örnekleme ile %95 bootstrap
  aralığı (1.000 tekrar, `random_state = 42`). Modeller arası fark için test üzerinde anlamlılık iddiası yapılmaz.
- **Seçenek B:** Yalnızca nokta tahminleri, betimsel olarak. Belirsizlik CV'deki standart sapmayla anlatılır.

---

## 5. Tek seferlik çalıştırma prosedürü

1. §3'teki kontrol listesi tamamlanır; seçim kaydı (§2) ve dondurulmuş ayarlar commit edilir. Commit kimliği not edilir.
2. Final test, karşılaştırma notebook'unda (`EcenurUnlu_25040301008_CyberCloud_FET445_2`) **tek bir bölümde**
   çalıştırılır:
   - veri `load_main()`, katmanlar `attach_splits()` ile okunur; katman dosyasının SHA-256 değeri yazdırılır;
   - her model, dondurulmuş `Pipeline` ile bütün eğitim kümesinde eğitilir;
   - test kümesinde skorlar üretilir ve dondurulmuş eşikle tahmine çevrilir;
   - §4'teki metrikler ve kırılımlar hesaplanır.
3. Çıktılar `results/test/final_test.json` dosyasına yazılır. Dosyada şunlar bulunur:
   - commit kimliği
   - tarih
   - katman dosyasının SHA-256 değeri
   - paket sürümleri
   - modellerin ayarları ve eşikleri
   - bütün metrikler
4. Test sonucu görüldükten sonra hiçbir ayar, eşik, öznitelik ya da model seçimi değiştirilmez.
5. **Kod hatası istisnası:** Sonuçlar bir *kod hatası* (yanlış sütun, yanlış eşik değişkeni gibi) yüzünden geçersizse
   hata düzeltilir ve test yeniden çalıştırılır. İki sonuç da, hatanın açıklamasıyla birlikte raporlanır.
   Performansı beğenmemek kod hatası sayılmaz.
6. Model notebook'ları (LR/RF ve DT/HGB) final test kümesini hiç kullanmaz.

---

## 6. Raporlama planı

| Tablo | İçerik | Not |
|---|---|---|
| **Tablo 9.1** (şablondaki gibi) | Temel model ve dört model: CV ortalama ± std (PR-AUC, F1, recall); test sütunu yalnızca **seçilen modelde** dolu | Şablonun §9.1 açıklamasına uyar |
| **Tablo 9.2** (hoca onaylarsa) | Dört model ve temel model: final test metrikleri, §4'teki kırılımlar | Başlıkta "model seçimi bu tablodan önce, CV ile yapıldı; seçim değişmedi" yazar |
| Karışıklık matrisi | Seçilen model, dondurulmuş eşikte | — |
| Hata analizi | Seçilen model (§4.4) | Betimsel |
| Ablation ve kodlama karşılaştırması | Yalnızca CV | Test sütunu yok |

Tablo 9.2'de bir model seçilen modelden daha yüksek çıkarsa bu olduğu gibi raporlanır. Seçim değişmez; fark
tartışma bölümünde (§10) yorumlanır.

---

## 7. Korunan sınırlılıklar

Final test sonucu **"kararlardan tamamen bağımsız bir doğrulama" olarak sunulmaz.** Nedenleri
(`reports/test_bagimsizligi_denetimi.md`):
- Tekilleştirme politikası ve grup bazlı ayrım, tüm verinin (test grupları dahil) etiket özetleri görüldükten sonra seçildi.
- Ece'nin ön denemesinde bugünkü final test satırlarının %79,8'i eğitim ve CV tarafındaydı. Süreç numaralarını
  çıkarma kararı, LR ön işlemesi, ayar aralıkları ve eşik fikirleri orada düşünüldü. Ortak katmanlarda yeniden
  çalıştırmak bu etkiyi geri almaz.
- Şüphelilerin neredeyse tamamı tek saldırıya uğramış sunucudan geliyor. Test skoru başka sunuculara ve saldırılara
  genellemeyi ölçmez.
- Etiketleme kuralı: harici kullanıcı trafiği tanım gereği şüpheli sayılmış; `userId` sinyalinin bir kısmı etiket
  tanımından gelebilir.
- Grup ayrımı 14 sütunla yapıldı, modeller 12 sütun görüyor: aynı model girdisi eğitimde ve testte birlikte
  bulunabilir. Test skoru bu yüzden görülmemiş girdilere genellemeyi tek başına ölçmez (kırılım §4.2).

Raporda doğru ifade: "Mevcut kodda testle eğitim ya da performans değerlendirmesi görülmedi; kararlar üzerindeki tüm
etkiler kesin doğrulanamıyor."

---

## 8. Açık maddeler

- [ ] Hocanın teyidi: dört model testte mi, yalnızca seçilen model mi? (§1)
- [ ] Eşitlik durumunda seçim kuralı (§2)
- [ ] Eşik seçim kuralı (§3, madde 5)
- [ ] `n_events` ağırlıklı sonuç raporlanacak mı? (§4.3)
- [ ] Belirsizlik: bootstrap aralığı mı, yalnızca betimsel mi? (§4)
- [ ] Ece ve Ramazan'ın bu taslağı onaylaması; onaydan sonra dosya commit edilir ve test öncesinde değiştirilmez
  (değişiklik gerekirse tarihli bir ek olarak yazılır).
