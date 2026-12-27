# CyberCloud

![Testler](https://github.com/ramazansanuk/CyberCloud/actions/workflows/tests.yml/badge.svg)

CyberCloud, bulut sunucularında gerçekleşen olayları inceleyerek şüpheli hareketleri tespit etmeyi amaçlayan bir makine öğrenmesi projesidir.

FET445 Veri Madenciliği dersi kapsamında Ecenur Ünlü ve Ramazan Sanuk tarafından hazırlanmıştır (Güz 2026).

## Proje Çıktıları

| Çıktı | Bağlantı |
|---|---|
| Final proje raporu | [Raporu aç (PDF)](reports/CyberCloud_FET445_ProjectReport.pdf) |
| PowerPoint sunumu | [Slaytları aç (PPTX)](presentation/CyberCloud_FET445_Presentation.pptx) |
| Sesli sunum | [YouTube’da izle](https://youtu.be/Sc7muAC5hSI) |
| Sunum videosu | [Video dosyasını aç (MP4)](presentation/CyberCloud_FET445_Presentation.mp4) |
| BETH veri seti | [Veri arşivini aç (ZIP)](data/beth_veri_seti.zip) |

## Neden CyberCloud?

Bir sunucuda gün içerisinde binlerce olay gerçekleşir. Dosyalar açılır, programlar çalıştırılır ve ağ bağlantıları kurulur. Tüm bu kayıtların tek tek incelenmesi oldukça zordur.

CyberCloud, bu kayıtları makine öğrenmesi algoritmalarıyla analiz ederek hangi olayların öncelikli olarak incelenmesi gerektiğini belirlemeye yardımcı olur.

## Nasıl çalışıyor?

1. BETH veri setindeki 1.141.078 olay kaydını birleştirdik.
2. Tekrarlayan kayıtları temizleyerek 44.217 kayıt elde ettik.
3. Verilerin yaklaşık %80'ini eğitim, %20'sini test için ayırdık.
4. Farklı öznitelik seçim yöntemleriyle sekiz makine öğrenmesi modelini karşılaştırdık.
5. Çapraz doğrulama sonuçlarına göre modelimizi seçtik ve final testini gerçekleştirdik.

Veri hazırlığı ve kullanılan yöntemler hakkında daha fazla bilgi için [proje kararlarını](proje_kararlari.md) inceleyebilirsiniz.

## Sonuçlar

Seçtiğimiz **Extra Trees** modeli, 884 şüpheli olayın **769'unu doğru tespit etti**. 7.959 normal olaydan yalnızca 30'unu yanlışlıkla şüpheli olarak sınıflandırdı.

| Ölçüt | Sonuç |
|---|---:|
| PR-AUC | 0,9341 |
| F1 Skoru | 0,9138 |
| Precision (Kesinlik) | %96,25 |
| Recall (Duyarlılık) | %86,99 |

<details>
<summary>Tüm modellerin karşılaştırmasını göster</summary>

| Model | Hazırlayan | PR-AUC | F1 |
|---|---|---:|---:|
| HistGradientBoosting | Ramazan | **0,9358** | 0,9137 |
| **Extra Trees** ⭐ | Ecenur | 0,9341 | **0,9138** |
| Random Forest | Ecenur | 0,9323 | **0,9138** |
| Lojistik Regresyon | Ecenur | 0,9315 | 0,9007 |
| Karar Ağacı | Ramazan | 0,9235 | 0,9098 |
| Gaussian Naive Bayes | Ecenur | 0,9163 | 0,9030 |
| k-NN | Ramazan | 0,9107 | 0,8184 |
| AdaBoost | Ramazan | 0,8871 | 0,9036 |
| Dummy Classifier | Ortak | 0,1000 | 0,0000 |

HistGradientBoosting en yüksek PR-AUC değerini elde etti. Model seçiminde performansın yanı sıra modelin sadeliğini ve eğitim süresini de dikkate aldık. Final testinden önce belirlediğimiz Extra Trees modelini koruduk.

[Ayrıntılı test sonuçları](results/test/) · [Model seçim kriterleri](reports/final_test_protokolu.md)

</details>

## Arayüz

CyberCloud'u tarayıcı üzerinden kullanarak olay kayıtlarını inceleyebilir ve modellerin tahminlerini karşılaştırabilirsiniz.

- **Olaylara göz at** — Örnek kayıtları inceleyin veya kendi CSV dosyanızı yükleyin.
- **Bir olay dene** — Olay bilgilerini değiştirerek tahminlerin nasıl değiştiğini gözlemleyin.
- **Modellere sor** — Aynı olay için sekiz modelin tahminlerini karşılaştırın.
- **Proje sonuçları** — Veri analizlerini, model performanslarını ve test sonuçlarını inceleyin.

## Kurulum ve Kullanım

<details>
<summary>Kurulum adımları</summary>

Proje Python 3.13 ile test edilmiştir.

```bash
git clone https://github.com/ramazansanuk/CyberCloud.git
cd CyberCloud
conda create -n cybercloud python=3.13
conda activate cybercloud
pip install -r requirements.txt
```

</details>

<details>
<summary>Verinin indirilmesi</summary>

Kullandığımız veri dosyaları [data/beth_veri_seti.zip](data/beth_veri_seti.zip) içindedir. Proje klasöründe şu komutlarla açıp kontrol edebilirsiniz:

```bash
python -m zipfile -e data/beth_veri_seti.zip data
python scripts/download_data.py --check
```

Aynı dosyaları Kaggle hesabınızla da indirebilirsiniz:

```bash
kaggle auth login
python scripts/download_data.py
```

</details>

<details>
<summary>Arayüzü çalıştırma</summary>

Veri hazırlığı için ilk notebook'u çalıştırmanız yeterlidir.

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py --server.address localhost
```

İlk açılışta **Olaylara göz at** sayfasındaki **Modelleri hazırla** düğmesine bir kez basın.

</details>

## Notebook'lar

| Sıra | Notebook | İçerik |
|---|---|---|
| 1 | [Ramazan - 1](notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_1.ipynb) | Veri hazırlığı ve keşifsel veri analizi |
| 2a | [Ramazan - 2](notebooks/RamazanSanuk_21040301028_CyberCloud_FET445_2.ipynb) | Karşılıklı bilgi (MI) ve dört model |
| 2b | [Ecenur - 1](notebooks/EcenurUnlu_25040301008_CyberCloud_FET445_1.ipynb) | L1 öznitelik seçimi ve dört model |
| 3 | [Ecenur - 2](notebooks/EcenurUnlu_25040301008_CyberCloud_FET445_2.ipynb) | Model karşılaştırması ve final sonuçları |

İlk notebook çalıştırıldıktan sonra 2a ve 2b birbirinden bağımsız olarak çalıştırılabilir. Son notebook kayıtlı sonuçları kullanır ve final testini tekrarlamaz.

## Proje Dosyaları

| Klasör | Açıklama |
|---|---|
| [notebooks](notebooks/) | Veri analizi ve modelleme çalışmaları |
| [data](data/) | Kullandığımız veri seti |
| [dashboard](dashboard/) | Streamlit arayüzü |
| [results](results/) | Model ve test sonuçları |
| [reports](reports/) | Raporlar, grafikler ve değerlendirmeler |
| [presentation](presentation/) | PowerPoint sunumu ve sesli sunum videosu |
| [src](src/) | Ortak Python kodları |
| [scripts](scripts/) | Veri indirme ve yardımcı işlemler |
| [tests](tests/) | Otomatik testler |

## Sınırlılıklar

Şüpheli olarak sınıflandırılan her olay kesin bir saldırı anlamına gelmez. Veri setindeki şüpheli kayıtların büyük bölümü tek bir sunucudan gelmektedir. Ayrıca test kayıtlarının yaklaşık %92'si, modelin kullandığı bilgiler açısından eğitimdeki bir kayıtla aynıdır. Bu nedenle farklı sunucularda elde edilecek sonuçlar değişebilir.

[Test bağımsızlığı ve veri sınırlılıkları](reports/test_bagimsizligi_denetimi.md)

## Veri Seti ve Kaynaklar

Projede Highnam ve arkadaşları tarafından yayımlanan BETH veri seti kullanılmıştır.

- [BETH Dataset - Kaggle](https://www.kaggle.com/datasets/katehighnam/beth-dataset)
- [BETH Dataset - Araştırma Makalesi](https://ceur-ws.org/Vol-3095/paper1.pdf)
- [Veri Sözlüğü](data_dictionary.md)
- [Final Test Protokolü](reports/final_test_protokolu.md)

Veri seti lisansı CC0 (Public Domain).

## Proje Ekibi

- [Ecenur Ünlü](https://github.com/Eceenur74)
- [Ramazan Sanuk](https://github.com/ramazansanuk)
