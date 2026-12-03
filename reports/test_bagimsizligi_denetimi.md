# Final test kümesinin bağımsızlığı — denetim kaydı

**Tarih:** 03.12.2026 · **Kapsam:** `src/`, `scripts/`, `tests/`, notebook 1–3 · **Denetleyen:** Claude Code, ardından Codex
tarafından kodla karşılaştırıldı. Bu denetimde final test kümesinde yeni tahmin, skor ya da analiz üretilmedi.

"Test kümesi", birleşik veriden `feature_group` bazında ayrılan %20'lik **final test kümesidir**
(`results/group_splits.parquet`, `set == "test"`). Orijinal `labelled_testing_data.csv` dosyasıyla aynı şey değildir.

## Sonuç

**Mevcut kodda final test kümesiyle eğitim ya da performans değerlendirmesi görülmedi. Test bilgisinin kararlar
üzerindeki tüm etkileri ise kesin olarak doğrulanamıyor.**

| Kontrol | Durum | Kanıt |
|---|---|---|
| Test satırlarıyla `fit`, tahmin ya da skor | Görülmedi | Bütün `.fit(` çağrıları notebook 3'te `X.iloc[tr_idx]` ile yapılıyor; `X` yalnızca eğitim kümesi (`assert`) |
| Ön işlemenin tüm veriden öğrenilmesi | Görülmedi | Ön işleyiciler eğitilmemiş olarak döner, her katmanda `fit(X.iloc[tr_idx])` ile eğitilir; `tests/test_preprocessing.py` |
| Test bilgisine bakılarak model, ayar ya da eşik seçimi | Görülmedi | Henüz model ya da ayar seçimi yapılmadı. Temel model yalnızca CV'de çalıştı. |
| Test etiketli betimsel analiz | **Var, aşağıda açıklandı** | Notebook 1 §1.1–§1.6; notebook 2'nin önceki sürümü |
| Kararların test bilgisinden etkilenmemiş olması | **Kesin doğrulanamıyor** | Bazı kararlar tüm verinin etiket özetleri görüldükten sonra alındı (aşağıda) |

## Önceki tam veri incelemesi (açıklama)

Ayrım oluşturulmadan önce, final test kümesine düşecek satırlar da dahil olmak üzere **tüm veride** hedef etiketli
özetler incelendi:
- Sohbet sırasındaki ilk ön bakış (02.12.2026): tekilleştirme seçeneklerinin satır sayıları ve `sus` oranları.
- Codex'in denetimi: 44.217 satır, 4.420 sus, 16 çelişkili grup.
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

## Kararlar ve kaynakları

| Karar | Kaynağı | Değerlendirme |
|---|---|---|
| `hostName`, `timestamp` ana modelde yok | Proje Önerisi (bu incelemelerden önce) | Tam veri incelemesi kararı değiştirmedi. |
| `processName` ablation'ı | Proje Önerisi | Eğitim EDA'sı yalnızca riski not etti. |
| `userId` öznitelik olarak kalıyor | Proje Önerisi | "≥ 1000 → %100 şüpheli" bulgusu eğitim kümesinden; yalnızca sınırlılık olarak not edildi. |
| Tekilleştirme politikası: 14 öznitelik + `sus` | **Tüm verinin etiket özetleri görüldükten sonra seçildi** | Veri tanımı kararı olması etkilenme riskini ortadan kaldırmaz. **Yöntemsel sınırlılık** olarak raporlanır. |
| Çelişkili gruplarda iki etiketin de korunması | Tüm veride çelişkiler tespit edildikten sonra | Tekilleştirme `(öznitelikler, sus)` ile yapıldığı için **etiketi kullanır**. Politika şudur: çelişkili gruplarda bir etiket keyfi olarak seçilmez, iki etiket de korunur. |
| Grup bazlı ayrım ve CV | Tüm verideki çelişki ve tekrar analizinden sonra | Sızıntıyı önlemek için alındı; yine de tam veri incelemesinden sonra alındığı belirtilir. |
| Nadir kategori eşiği = 20 | Eğitim kümesi kardinalitesi, etiket kullanılmadı | Tablo notebook 3 §3.1'de kalıcı ve yeniden üretilebilir. |
| LR'ye `processId`/`parentProcessId` verilmemesi | Proje Önerisi (CLAUDE.md §5.2 öneri metni) | — |
| HGB kategorik listesi | Eğitim kümesi kardinalitesi ve öneri | Notebook 3 §3.1–§3.2 |

## Katman dosyasının parmak izi

`results/group_splits.parquet` SHA-256 değeri: `ac279649ceda185d04496245cee9112033a85d0c9223f8d6fbd0d1098921ac0f`.
Bu değer 03.12.2026'daki düzeltmelerin öncesinde ve sonrasında aynıydı (Claude'un ölçümü). Codex bu karşılaştırmayı
bağımsız olarak yapamadı. Bundan sonraki kontroller bu değerle yapılabilir. Dosya git'e girdikten sonra commit
geçmişi de değişmediğinin kanıtı olur.

`--md-only` modu, notebook 1'in çıktılarını korur. Ancak notebook'un geçmişte yeniden çalıştırılmadığını tek başına
kanıtlamaz.

## Doğrulanmamış bilgiler

- Proje Önerisi'ndeki "yalnızca `hostName` ile F1 ≈ 0,95 (precision ≈ 0,907, recall ≈ 0,988)" sayısının hangi veri, ayrım ve yöntemle hesaplandığı **belirsiz**. Doğrulanmış bulgu olarak kullanılmaz. Gerekirse `hostName` ablation'ı bu projenin katmanlarıyla yeniden hesaplanır.
- İnsanların tam veride gördükleri bilgiden zihinsel olarak etkilenip etkilenmediği dosyalardan kanıtlanamaz. Bu kayıt yalnızca karar geçmişini belgeler.

## Final raporuna yansıması

- **§5 (EDA):** Hedef etiketli EDA'nın eğitim gruplarında yapıldığı yazılır; önceki tam veri incelemesi bir cümleyle belirtilir.
- **§6.1 ve §8.1:** Tekilleştirme politikasının ve grup bazlı ayrımın tam veri incelemesinden sonra seçildiği yazılır.
- **§10.2 (sınırlılıklar):** Test bilgisinin kararlar üzerindeki etkisinin kesin olarak dışlanamadığı yazılır.
- Mevcut test ayrımı ve CV katmanları değiştirilmez; final test kümesi yalnızca seçilen modelin son değerlendirmesinde bir kez kullanılır.
