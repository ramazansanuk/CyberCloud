## Ne değişti?
<!-- Kısaca: hangi notebook ya da dosya, ne eklendi, neden. -->

## Kontrol listesi
- [ ] `python -m unittest discover tests` geçti (GitHub da otomatik çalıştırıyor).
- [ ] `results/group_splits.parquet` değişmedi; ayrım yeniden üretilmedi, `attach_splits()` / `load_verified_splits()` ile okundu.
- [ ] Final test kümesi kullanılmadı (yalnızca eğitim kümesi ve ortak CV katmanları). Tek istisna: karşılaştırma
  notebook'undaki tek seferlik final test; `reports/final_test_protokolu.md` kontrol listesi tamamlandıktan sonra.
- [ ] Model girdileri `model_inputs()` (ana model) ya da `ablation_inputs()` (ek deneme) ile alındı.
- [ ] Paket sürümleri `requirements.txt` ile aynı (venv ya da Anaconda fark etmez).
- [ ] Notebook baştan sona çalıştırıldı ve çıktılarıyla kaydedildi.
