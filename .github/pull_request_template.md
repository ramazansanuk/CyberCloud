## Ne değişti?
<!-- Kısaca: hangi notebook ya da dosya, ne eklendi, neden. -->

## Kontrol listesi
- [ ] `python -m unittest discover tests` geçti (GitHub da otomatik çalıştırıyor).
- [ ] `results/group_splits.parquet` değişmedi; ayrım yeniden üretilmedi, `attach_splits()` / `load_verified_splits()` ile okundu.
- [ ] Model ve eşik seçiminde yalnızca ortak eğitim katmanları kullanıldı. Öğrenilen dönüşümler ve öznitelik seçimi her katmanın eğitim kısmında yapıldı.
- [ ] Normal çalıştırmada `FINAL_TEST = False`. Karşılaştırma notebook'u yalnızca JSON okuyor.
- [ ] Final sonucu ekliyorsam iki üye de `reports/final_test_protokolu.md` dosyasını kontrol edip seçimlerini sabitledi. Üye sonuçları tek final turundan geliyor ve mevcut kayıtların üzerine yazılmadı.
- [ ] Model girdileri `model_inputs()` (ana model) ya da `ablation_inputs()` (ek deneme) ile alındı.
- [ ] Paket sürümleri `requirements.txt` ile aynı (venv ya da Anaconda fark etmez).
- [ ] Notebook baştan sona çalıştırıldı ve çıktılarıyla kaydedildi.
