"""Ortak hazırlık notebook'unu (RamazanSanuk_..._1: veri hazırlığı, veri sözlüğü, EDA, temel model) üretir.

    python scripts/build_notebooks.py            # notebook'u yeniden yazar (çıktısız; sonra çalıştırın)
    python scripts/build_notebooks.py --md-only  # yalnızca metin hücrelerini günceller, kod ve çıktıları korur

12.12.2026: Eski üç ortak notebook (1 hazırlık, 2 EDA, 3 temel model + ortak ön işleme) tek notebook'ta birleştirildi.
Modele özel ön işleme (kodlama, ölçekleme, dönüşümler) bu notebook'ta yok; model notebook'larında yapılır.
"""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
PREFIX = "RamazanSanuk_21040301028_CyberCloud_FET445"

SETUP = """\
import sys, json, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)
T0 = time.time()"""


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


def sync_markdown(name, cells):
    """Var olan notebook'ta kod hücreleri aynıysa, çıktıları koruyarak yalnızca metin hücrelerini değiştirir."""
    path = NB_DIR / f"{PREFIX}_{name}.ipynb"
    old = nbf.read(path, as_version=4)
    old_code = [c for c in old.cells if c.cell_type == "code"]
    new_code = [c for c in cells if c.cell_type == "code"]
    if [c.source for c in old_code] != [c.source for c in new_code]:
        raise SystemExit(f"{path.name}: kod hücreleri değişmiş; --md-only kullanılamaz, notebook'u yeniden çalıştırın.")
    it = iter(old_code)
    old.cells = [next(it) if c.cell_type == "code" else c for c in cells]
    nbf.write(old, path)
    print("metin güncellendi (kod/çıktı korundu):", path.name)


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = NB_DIR / f"{PREFIX}_{name}.ipynb"
    nbf.write(nb, path)
    print("yazıldı:", path.name)


ECE = "*Katkı: Ecenur Ünlü.*"

shared = [
    # ------------------------------------------------------------------------------------------ giriş
    md("""# 1 · Ortak veri hazırlığı, veri sözlüğü, EDA ve temel model
**CyberCloud · FET445 Veri Madenciliği**

**Yazan:** Ramazan Sanuk (21040301028).
**Katkı:** Ecenur Ünlü (25040301008). Ece'nin veri hazırlama notebook'undan şu kısımlar uyarlandı:
- sürüm hücresi
- veriden üretilen veri sözlüğü tablosu
- değer aralığı kontrolü
- EDA'daki iki tablo ve bir şekil fikri

Uyarlanan hücreler "*Katkı: Ecenur Ünlü*" notuyla işaretli. Hedef etiketli olanlar yalnızca eğitim gruplarında yeniden hesaplandı.

**Araştırma sorusu.** Bulut sunucularından toplanan çekirdek düzeyindeki süreç kayıtlarında, bir olayın şüpheli olup olmadığını olayın kendi öznitelikleriyle tahmin edebilir miyiz?

**Bir satır neyi temsil ediyor?** Her satır, bir honeypot sunucusunda çekirdek düzeyinde kaydedilmiş **tek bir olaydır**; örneğin bir programın bir dosyayı açması. Olayın türü `eventName`, olayı üreten program `processName` sütununda yazar. Hedef sütun `sus`: 1 = şüpheli (pozitif sınıf), 0 = değil.

**Projenin dört notebook'u.**

| Notebook | İçerik | Yazan |
|---|---|---|
| `RamazanSanuk_21040301028_CyberCloud_FET445_1` (bu notebook) | Ortak veri hazırlığı, veri sözlüğü, EDA, tekilleştirme, ortak katmanlar, temel model | Ramazan (Ece'nin katkısıyla) |
| `RamazanSanuk_21040301028_CyberCloud_FET445_2` | Ramazan'ın ön işlemesi, karar ağacı ve HGB | Ramazan |
| `EcenurUnlu_25040301008_CyberCloud_FET445_1` | Ece'nin ön işlemesi, lojistik regresyon ve random forest | Ece |
| `EcenurUnlu_25040301008_CyberCloud_FET445_2` | Dört modelin karşılaştırılması ve final testi | Ece |

**Bu notebook'un yanıtladığı sorular.**
1. Veride hangi sütunlar var, ne anlama geliyorlar ve projede hangi rolü oynuyorlar? (§1.2 veri sözlüğü)
2. İndirdiğimiz dosyalar doğru mu, veride kalite sorunu var mı? (§1.1, §1.3)
3. Öznitelikler nasıl türetiliyor, tekrarlarla ne yapıyoruz, veri nasıl ayrılıyor? (§2)
4. Hangi öznitelikler şüpheli olaylarla ilişkili görünüyor? (§3, yalnızca eğitim grupları)
5. Hiçbir şey öğrenmeyen bir model ne kadar skor alıyor? (§4 temel model)

**Bu notebook ne yapmaz?**
- Model eğitmez; yalnızca temel modeli çapraz doğrulamada çalıştırır.
- Final test kümesinde tahmin ya da skor üretmez.
- Ham CSV'leri değiştirmez.
- Ortak katman dosyasını yalnızca okur ve doğrular; yeniden üretmez, üzerine yazmaz.
- Modele özel ön işleme (kodlama, ölçekleme, dönüşüm) yapmaz. Bunlar model notebook'larında, her modelin kendi `Pipeline`'ında yapılır.

**Hedef etiketi (`sus`) nerede kullanılıyor?** Sızıntıyı önlemek için bunu baştan açıkça yazıyoruz:
- **Tam veride, ayrımdan önce** yalnızca üç zorunlu kontrol var. Hiçbiri yeni bir keşif analizi değil:
  1. dosyalardaki `sus` ve `evil` sayılarının makaledeki yayımlanmış değerlerle karşılaştırılması (§1.1)
  2. `evil` sütununun hedefi sızdırıp sızdırmadığının kontrolü (§1.3)
  3. tekilleştirme ve etiketi çelişen gruplar (§2.2): tekilleştirme politikası etiketi kullanıyor
- **Hedef etiketli bütün EDA (§3) yalnızca eğitim gruplarında** yapılıyor. Final test gruplarının satırları §3'teki hiçbir analize girmiyor. §2.4'te final test kümesinin yalnızca satır sayısı yazdırılıyor; etiket özeti yok.
- **Geçmiş:** Önceki sürümlerde tam veride daha fazla hedef etiketli özet görüldü; Ece'nin ön denemesinde de ayrı bir ayrım kullanıldı. Bunlar `reports/test_bagimsizligi_denetimi.md` dosyasında sınırlılık olarak duruyor. Bu notebook'un düzeni o geçmişi geri almıyor.

**Okuma kılavuzu.** Haftalık laboratuvarlardaki düzeni izliyoruz. Her bölüm şu sırayla ilerliyor:
- **Neden?** Bu adımı neden yaptığımız.
- **Kod**
- **Ne bulduk?** Çıktıda doğrudan görülen sonuç.
- **Projeye etkisi:** Bu sonucun sonraki adımları nasıl etkilediği.

EDA'da (§3) bulgular ayrıca üç düzeyde yazılıyor:
- **Gözlem:** Tabloda ya da şekilde doğrudan görülen.
- **Yorum:** Gözlemin model aşaması için olası anlamı.
- **Sınanmamış açıklama:** Akla yatkın ama bu projede doğrulanmamış bir neden."""),

    # ------------------------------------------------------------------------------------------ 0 kurulum
    md(f"""## 0. Kurulum ve sürüm kontrolü
**Neden?** Aynı kod farklı paket sürümlerinde farklı sonuç verebilir. Bunu bu projede yaşadık: aynı ayrım kodu scikit-learn 1.6.1 ile farklı katmanlar üretti (denetim kaydı).
1. hafta laboratuvarındaki gibi önce kullanılan sürümleri yazdırıyoruz, sonra bunları `requirements.txt` ile karşılaştırıyoruz. Venv ya da Anaconda fark etmez; önemli olan sürümlerin aynı olması.

{ECE} Sürümleri yazdıran hücre fikri Ece'nin notebook'undan; `requirements.txt` karşılaştırması eklendi."""),
    code(SETUP + """
from importlib.metadata import version
required = dict(line.strip().split("==") for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
                if "==" in line)
versions = pd.DataFrame([{"paket": p, "requirements.txt": required.get(p), "kurulu": version(p)}
                         for p in ["pandas", "numpy", "scikit-learn", "matplotlib", "seaborn", "pyarrow"]]).set_index("paket")
versions["aynı mı"] = versions["requirements.txt"] == versions["kurulu"]
print(f"Python {sys.version.split()[0]}")
if not versions["aynı mı"].all():
    print("UYARI: bazı paket sürümleri requirements.txt ile aynı değil; ortak sonuçlar farklı çıkabilir.")

from src.features import (FEATURES, MODEL_FEATURES, PROCESS_ID_FEATURES, RAW_FEATURES, DERIVED_FEATURES, META_COLUMNS,
                          TARGET, NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES, MIN_FREQUENCY, model_inputs)
from src.data import (load_raw, build_full, build_main, audit, load_main, load_full, RAW_DIR, PROCESSED_DIR,
                      RAW_COLUMNS, RAW_FILES, DTYPES)
from src.evaluate import (load_verified_splits, attach_splits, check_no_group_leakage, cv_folds, compute_metrics,
                          summarize_folds, SPLITS_PATH)
versions"""),
    md("""**Ne bulduk?** Python 3.13.1. Altı paketin hepsi `requirements.txt` ile aynı sürümde (`aynı mı` sütununun tamamı `True`).

**Projeye etkisi:** Bu notebook'taki bütün sayılar yukarıdaki sürümlerle üretildi. Raporun §11.1 bölümü (yeniden üretilebilirlik) bu tabloya dayanır."""),

    # ------------------------------------------------------------------------------------------ 1 veriyi tanıyalım
    md("""## 1. Veriyi tanıyalım
### 1.1 Ham dosyaların yüklenmesi ve makaleyle doğrulanması
**Orijinal üç dosya ve bizim final test kümemiz farklı şeylerdir.** Veri setinin yazarları kayıtları üç dosyaya ayırmış: `training`, `validation` ve `testing`. Biz bu üç dosyayı birleştirip kendi ayrımımızı yapıyoruz (§2.4).
- **"testing dosyası"**, yazarların `labelled_testing_data.csv` dosyasıdır. Kayıtların hangi dosyadan geldiği `source_file` sütununda tutulur.
- **"final test kümesi"**, bizim ayırdığımız %20'lik kümedir (`set == "test"`). En sonda, bir kez kullanılacak (`reports/final_test_protokolu.md`).

**Neden doğruluyoruz?** Yanlış ya da eksik indirilmiş bir dosya sonraki bütün sonuçları bozar. Kayıt, sunucu adı, `sus` ve `evil` sayılarını makaledeki tabloyla karşılaştırıyoruz; eşleşmezse `assert` satırı notebook'u durdurur. Bu sayılar makalede yayımlanmış olduğu için bu kontrol yeni bir keşif analizi değil, indirmenin doğrulamasıdır.

**Neden birleştiriyoruz?** Yazarlar veriyi gözetimsiz anomali tespiti için ayırmış. Training dosyasında 1.269 (%0,17), validation dosyasında 786 (%0,42) şüpheli kayıt var ve bunların hiçbiri kötü amaçlı (`evil = 1`) değil. Şüphelilerin ≈ %98,8'i ve kötü amaçlı kayıtların tamamı testing dosyasında. Orijinal ayrımla gözetimli bir model eğitseydik, model eğitimde az sayıda şüpheli örnek görecek, testteki saldırıdan ise hiç örnek görmeyecekti.

`args` (yapılandırılmamış metin) ve `threadId` (rastgele kimlik) projede kullanılmadığı için bu yüklemede okunmaz."""),
    code("""raw = load_raw()
EXPECTED = {"training": (763_144, 8, 1_269, 0), "validation": (188_967, 4, 786, 0), "testing": (188_967, 1, 171_459, 158_432)}
file_table = raw.groupby("source_file", observed=True).agg(
    kayit=("sus", "size"), sunucu=("hostName", "nunique"), sus_1=("sus", "sum"), evil_1=("evil", "sum"))
file_table["sus_orani_%"] = (100 * file_table["sus_1"] / file_table["kayit"]).round(2)
file_table["makaleyle_eslesiyor"] = [tuple(file_table.loc[f, ["kayit", "sunucu", "sus_1", "evil_1"]]) == EXPECTED[f] for f in file_table.index]
assert file_table["makaleyle_eslesiyor"].all()
print(f"Toplam: {len(raw):,} kayıt, {raw.hostName.nunique()} sunucu, sus oranı %{100*raw.sus.mean():.2f}")
file_table"""),
    md("""**Ne bulduk?** Üç dosyanın bütün sayıları makaleyle eşleşiyor. Toplam 1.141.078 kayıt var ve bunların %15,21'i şüpheli.
- Testing dosyasında kayıtların %90,73'ü şüpheli. Training dosyasında bu oran %0,17, validation dosyasında %0,42.
- Bütün şüpheli kayıtların yaklaşık %98,8'i (171.459 / 173.514) testing dosyasında. `evil = 1` olan kayıtların hepsi de bu dosyada.
- Tablodaki "sunucu" sütunu farklı `hostName` değeri sayısını gösteriyor. Birleşik veride **12 farklı `hostName` değeri** var, çünkü `ubuntu` adı hem training hem validation dosyasında geçiyor. Aynı ad, kayıtların aynı fiziksel ya da sanal sunucudan geldiğini kanıtlamaz; bu yüzden makaledeki 13 sunucu sayısıyla çelişki olarak yorumlanmamalı.

**Projeye etkisi:** Testing dosyası saldırıya uğramış **tek bir sunucudan** geliyor. Birleştirme modelin şüpheli örnek görmesini sağlıyor; ama şüpheli olaylar büyük ölçüde tek bir sunucuya ve tek bir saldırıya ait kalıyor.
Model "şüpheli olay nedir?" yerine "bu olay o sunucudan mı geliyor?" sorusunu öğrenebilir. Bu yüzden `hostName` ve `timestamp` ana modele girmiyor; bu risk raporun sınırlılıklar bölümünde de ele alınacak."""),

    md(f"""### 1.2 Veri sözlüğü
**Neden?** 1. hafta laboratuvarına göre veri sözlüğü her sütunun anlamını, türünü, ölçeğini ve birimini belgeler. Bir veri seti alındığında ilk yazılan şeydir ve final projesinin bir parçasıdır. Bu yüzden kalite kontrollerine ve analizlere geçmeden önce sözlüğü gösteriyoruz.

**Bir veri setinin anatomisi** (1. hafta laboratuvarı, 3. bölüm):
- **Gözlem** (satır): bir olay; n = 1.141.078 ham kayıt.
- **Değişken** (sütun): 16 ham sütun.
- **Hedef** (y): `sus`.
- **Öznitelik** (x): ana modelde p = 12 sütun (`MODEL_FEATURES`): 6 ham sütun ve 6 türetilmiş öznitelik (§2.1).

**Tablo nasıl üretiliyor?**
- Anlam, tür, ölçek ve rol sütunlarını biz yazdık. Kaynakları makaledeki Tablo 3 ve Ek A ile proje kararlarıdır.
- "pandas'ın tahmini", dosya hiçbir tür belirtilmeden okunduğunda pandas'ın seçtiği türdür.
- "okuma türü", projede kullandığımız türdür (`src/data.py` içindeki `DTYPES`).
- "farklı değer" ve "örnek" ham verinin tamamından hesaplanıyor. **Etiket kullanılmıyor.**

Ayrıntılı sözlük [`data_dictionary.md`](../data_dictionary.md) dosyasında. Orada türetilmiş ve yardımcı sütunlar da var; aralıklar ve örnekler yalnızca eğitim gruplarından hesaplandı.

{ECE} Sözlüğü verinin kendisinden üreten tablo yapısı Ece'nin notebook'undan uyarlandı; 1. hafta laboratuvarındaki sözlük tablosu da aynı düzeni kullanıyor."""),
    code("""# 16 ham sütunun tamamı, hiçbir tür belirtilmeden bir kez okunur (pandas'ın kendi tahmini görülsün diye)
all16 = pd.concat([pd.read_csv(RAW_DIR / f) for f in RAW_FILES.values()], ignore_index=True)
assert list(all16.columns) == RAW_COLUMNS

DICTIONARY = [  # sütun, anlamı, tür, ölçek, kesikli / sürekli, projedeki rolü
    ("timestamp", "Sistemin açılışından bu yana geçen süre (saniye)", "zaman", "oran (sıfır = açılış anı)", "sürekli", "yalnızca ablation"),
    ("processId", "Olayı üreten sürecin numarası", "kategorik", "nominal (kimlik)", "—", "türetme kaynağı (isOSProcess); yalnızca ablation"),
    ("threadId", "İş parçacığı numarası", "kategorik", "nominal (kimlik)", "—", "kullanılmaz"),
    ("parentProcessId", "Süreci başlatan üst sürecin numarası", "kategorik", "nominal (kimlik)", "—", "türetme kaynağı (isOSParent); yalnızca ablation"),
    ("userId", "Kullanıcı kimliği (< 1000 işletim sistemi, ≥ 1000 harici)", "kategorik", "nominal (kimlik)", "—", "girdi; isSystemUser kaynağı"),
    ("mountNamespace", "Bağlama alanı kimliği (4026531840 = en yaygın)", "kategorik", "nominal (kimlik)", "—", "girdi; isDefaultMount kaynağı"),
    ("processName", "Olayı üreten komutun adı", "kategorik", "nominal (metin)", "—", "girdi; ablation'da çıkarılarak denenir"),
    ("hostName", "Olayın kaydedildiği sunucunun adı", "kategorik", "nominal (metin)", "—", "yalnızca ablation"),
    ("eventId", "Olayın (sistem çağrısının) kodu", "kategorik", "nominal (kod)", "—", "girdi"),
    ("eventName", "Olayın adı (eventId ile birebir)", "kategorik", "nominal (metin)", "—", "okunabilirlik"),
    ("stackAddresses", "Çağrı yığınındaki bellek adresleri (liste)", "metin (liste)", "—", "—", "yalnızca stackDepth kaynağı"),
    ("argsNum", "Olayın argüman sayısı", "sayısal", "oran", "kesikli (sayım)", "girdi"),
    ("returnValue", "Dönüş değeri: < 0 hata, 0 başarı, > 0 başarı + bilgi", "sayısal", "karma (işareti anlamlı)", "kesikli", "girdi; returnSign kaynağı"),
    ("args", "Argümanların ayrıntısı (sözlük listesi)", "metin (liste)", "—", "—", "kullanılmaz"),
    ("sus", "Şüpheli etiketi (1 = şüpheli)", "kategorik", "nominal (ikili)", "—", "HEDEF"),
    ("evil", "Kötü amaçlı etiketi (1 = kötü amaçlı)", "kategorik", "nominal (ikili)", "—", "SIZINTI: asla girdi olmaz"),
]
data_dictionary = pd.DataFrame(DICTIONARY, columns=["sütun", "anlamı", "tür", "ölçek", "kesikli / sürekli", "projedeki rolü"]).set_index("sütun")
assert list(data_dictionary.index) == RAW_COLUMNS
data_dictionary["pandas'ın tahmini"] = all16.dtypes.astype(str)
data_dictionary["okuma türü"] = pd.Series(DTYPES).reindex(data_dictionary.index).fillna("okunmuyor")
data_dictionary["farklı değer"] = all16.nunique()
data_dictionary["örnek (1. satır)"] = all16.iloc[0].astype(str).str.slice(0, 30)
data_dictionary"""),
    md("""**Ne bulduk?**
- **pandas'ın tahmini nerede yanlış?** (1. hafta laboratuvarı, 4.2. bölüm)
  - pandas 6 kimlik ve kod sütununu `int64`, yani sayı olarak okuyor: `processId`, `threadId`, `parentProcessId`, `userId`, `mountNamespace` ve `eventId`. Oysa bunlar nominal: 381 numaralı süreç 190 numaralı süreçten "büyük" değil.
  - `sus` ve `evil` de `int64` okunuyor, ama ikisi de ikili kategori.
  - Metin sütunlarının türü (`str`) doğru tahmin ediliyor.
  - Ece'nin notebook'unda da aynı bulgu vardı.
- **Okuma türü:** Projede tamsayılar daha küçük türlerle (`int32`, `int16`, `int8`) okunuyor. Bu yalnızca belleği azaltıyor, anlamı değiştirmiyor; sütunun anlamı "tür" sütununda yazıyor.
- **Farklı değer sayıları (ham verinin tamamı):**
  - `timestamp` neredeyse her satırda farklı (1.140.406 değer).
  - Kimliklerden `processId` 602, `parentProcessId` 258, `processName` 260 farklı değer alıyor; `userId` yalnızca 8, `mountNamespace` 6.
  - `eventId` ile `eventName` ikisi de 46 değerli (birebir eşleşme, §1.3).
  - `stackAddresses` 112.474, `args` 271.266 farklı liste içeriyor.
- **Neden sözlük dosyasından farklı?** Bu sayılar ham verinin tamamından. `data_dictionary.md`'deki değerler (ör. `processName` 227, `eventId` 45) yalnızca eğitim gruplarından hesaplandığı için daha küçük.

**Projeye etkisi:**
- **Kimlik sütunları:** Sayı gibi görünen kimlik sütunlarının ortalaması ya da "büyüklüğü" anlamsız. Bu yüzden betimlemelerde bunlara kategori gibi davranıyoruz. Nasıl kodlanacaklarına (one-hot, sıra kodu, kategorik bölme) her model sahibi kendi notebook'unda karar veriyor; 1. hafta laboratuvarının 4.7. bölümü de kodlamanın türe bağlı olduğunu anlatıyor.
- **Rol sütunu:** Hangi sütunun modele girip girmeyeceğini baştan belirliyor:
  - `evil` sızıntı olduğu için hiç kullanılmaz.
  - `hostName` ve `timestamp` sunucu kimliği taşıdığı için, süreç numaraları da oturum etiketi olduğu için (§2.5) yalnızca ablation'da kullanılır."""),

    md(f"""### 1.3 Veri kalitesi
**Neden?** 1. hafta laboratuvarı her analizden önce en az dört şeyin kontrol edilmesini istiyor: eksik değerler, tekrarlar, tutarsız yazımlar ve imkânsız değerler. Bu adımda yalnızca tespit ediyoruz; bir sorun çıkarsa çözümü 3. haftadaki hazırlık adımlarıyla yapılır.
- **Eksik ve boş hücreler:** Eksik değer varsa doldurma (atama) stratejisi seçmemiz gerekir.
- **Birebir yinelenen satırlar:** Aynı satır hem eğitim hem test kümesine düşerse test skoru iyimser olur. Kontrol **16 ham sütunun hepsiyle** yapılır.
- **`eventId`–`eventName` eşleşmesi:** İki sütun aynı bilgiyi taşıyorsa yalnızca biri modele girmeli.
- **`evil`–`sus` ilişkisi:** Hedefi açığa vuran bir sütun modele girerse skor yapay olarak yükselir (hedef sızıntısı). Bu, tam veride etiketi kullanan üç zorunlu kontrolden biri.
- **Tutarsız yazım:** Aynı değer farklı yazılmışsa (büyük-küçük harf, boşluk) tek bir kategori birkaç kategoriye bölünür.
- **İmkânsız değerler:** Sayısal sütunların en küçük ve en büyük değerleri makul mü?

{ECE} Değer aralığı kontrolü Ece'nin notebook'undan; etiket kullanmıyor."""),
    code("""raw_cols = [c for c in raw.columns if c not in ("source_file", "source_row")]
missing = raw[raw_cols].isna().sum()
blank = {c: int(raw[c].str.fullmatch(r"\\s*").fillna(False).sum()) for c in raw_cols if raw[c].dtype == "string"}
dup_all16 = int(all16.duplicated().sum())          # 16 sütunun tamamıyla birebir tekrar (args ve threadId dahil)
dup_used = int(raw.duplicated(raw_cols).sum())
del all16

quality = pd.Series({
    "eksik hücre": int(missing.sum()),
    "boş / yalnızca boşluk metin hücresi": sum(blank.values()),
    "birebir tekrar (16 ham sütun)": dup_all16,
    "birebir tekrar (kullanılan 14 ham sütun; args ve threadId hariç)": dup_used,
    "eventId–eventName birebir mi": bool(raw.groupby("eventId").eventName.nunique().max() == 1 and raw.groupby("eventName").eventId.nunique().max() == 1),
    "evil=1 ama sus=0 olan kayıt": int(((raw.evil == 1) & (raw.sus == 0)).sum()),
}, name="değer")
spelling = pd.DataFrame({c: {"farklı değer": raw[c].nunique(), "küçük harf, baş ve son boşluk silinmiş": raw[c].str.strip().str.lower().nunique()}
                         for c in ["processName", "hostName", "eventName"]}).T
ranges = raw[["timestamp", "argsNum", "returnValue"]].agg(["min", "max"]).T   # imkânsız değer kontrolü
display(quality.to_frame()); display(spelling); display(ranges)"""),
    md("""**Ne bulduk?**
- **Eksik değer yok:** Eksik ya da boş hücre bulunmadı.
- **Birebir tekrar yok:** 16 sütunun hepsine bakınca iki kayıt en az bir sütunda farklı. Kullanmadığımız `args` ve `threadId` çıkarılınca yalnızca bir çift aynı hâle geliyor.
- **`evil` sızıntısı:** `evil = 1` olan her kayıt aynı zamanda `sus = 1`.
- **`eventName` ile `eventId`** birebir eşleşiyor.
- **Tutarsız yazım ve değer aralıkları:**
  - `processName`, `hostName` ve `eventName` küçük harfe çevrilip baştaki ve sondaki boşluklar silinince farklı değer sayısı değişmiyor (260, 12, 46). Tutarsız yazım yok.
  - `timestamp` 124,4–3.954,6 saniye: açılıştan sonra yaklaşık 2 ile 66 dakika arası. `argsNum` 0–5. `returnValue` −115 ile 32.768 arasında; negatif değerler makaledeki tanıma göre hata demek. İmkânsız bir değer bulunmadı.

**Projeye etkisi:**
- **Eksik değer ataması gerekmiyor** (rapor §6.2).
- **`evil` hiçbir zaman model girdisi olmaz.**
- **Modele `eventId` girer;** `eventName` yalnızca okunabilirlik için tutulur.
- **İki tekrar tanımı:** Bütün ham sütunlarda birebir tekrar yok. Ama 14 özniteliğe bakınca çok sayıda tekrar göreceğiz (§2.2); modelin gördüğü 12 sütuna bakınca daha da fazla (§2.5). Bunun nedeni: `timestamp`, `threadId`, `hostName` ve `args` gibi model dışı sütunlar satırları birbirinden ayırıyor. Model bu sütunları görmediği için, ham veride farklı olan iki olay modele aynı girdi olarak gelir."""),

    # ------------------------------------------------------------------------------------------ 2 hazırlık
    md("""## 2. Ortak hazırlık
### 2.1 Türetilmiş öznitelikler
**Neden?** Proje Önerisi'ndeki 6 öznitelik, ham sütunlardaki anlamlı bilgiyi daha basit bir biçimde özetliyor. Makalenin Ek A'sındaki eşlemelerle türetiliyorlar:

| Öznitelik | Tanım | Neden? |
|---|---|---|
| `stackDepth` | `stackAddresses` listesinin uzunluğu | Adreslerin kendisi yorumlanamıyor; listenin uzunluğu basit bir özet. |
| `returnSign` | `returnValue` işareti: −1 hata, 0 başarı, 1 başarı + bilgi | Dönüş değerinin büyüklüğü olaya göre değişiyor; işareti ortak bir anlam taşıyor. |
| `isOSProcess` | `processId` ∈ {0, 1, 2} | Bu numaralar işletim sistemine ayrılmış, diğerleri süreç açılırken veriliyor. |
| `isOSParent` | `parentProcessId` ∈ {0, 1, 2} | Aynı mantık, üst süreç için. |
| `isSystemUser` | `userId` < 1000 | Linux'ta işletim sistemi kullanıcıları 1000'in altında. |
| `isDefaultMount` | `mountNamespace` = 4026531840 | En yaygın bağlama alanı. |

Bu öznitelikler **sabit kurallarla** hesaplanır ve veriden bir şey öğrenmez: her satır yalnızca kendi değerlerine bakar. Bu yüzden ayrımdan önce hesaplanmaları sızıntı yaratmaz (3. hafta: satır bazlı işlemler ayrımdan önce güvenlidir).

`stackDepth` hesabına dikkat: listeyi gerçekten ayrıştırıyoruz. Yalnızca virgül saymak boş listeyi (`[]`) yanlışlıkla 1 sayar."""),
    code("""full = build_full(raw)
derived_summary = full[DERIVED_FEATURES].describe().T[["min", "max", "mean"]]
derived_summary["farklı_değer"] = full[DERIVED_FEATURES].nunique()
print("Boş stack listesi (stackDepth = 0):", f"{(full.stackDepth == 0).sum():,}")
derived_summary"""),
    md("""**Ne bulduk?** Ham kayıtların yaklaşık %74'ünde (843.018 kayıt) stack listesi boş, yani `stackDepth` = 0. `stackDepth` en fazla 20.
İkili özniteliklerin ortalaması, o özelliğe sahip kayıtların payını gösteriyor: örneğin kayıtların %85,7'si işletim sistemi kullanıcısından (`isSystemUser` = 1) geliyor. Bu özet tüm veride hesaplandı ama hedef etiketini kullanmıyor.

**Projeye etkisi:** Ana modelin 12 girdisinin yarısı bu türetilmiş özniteliklerden oluşuyor. `isOSProcess` ve `isOSParent`, süreç numaralarının anlamlı tek kısmını (0, 1, 2) modele taşıyor; ham numaralar ise modele girmiyor (§2.5)."""),

    md("""### 2.2 Tekilleştirme
**Neden?** Satırların çok büyük kısmı, 14 öznitelik açısından birbirinin aynısı. Bu tekrarlar iki ayrı soruna yol açar ve her birini ayrı bir adım çözer:
1. **Ağırlık sorunu → tekilleştirme (bu bölüm).** Bazı girdiler ham veride binlerce kez geçiyor. Bu hâliyle hem eğitimde hem skorlamada az sayıdaki çok sık girdi baskın olur. Tekilleştirme her farklı 14 öznitelik birleşimini bir kez sayarak bu ağırlığı kaldırır; kaç kez geçtiği bilgisi `n_events` sütununda saklanır.
2. **Aynı birleşimin iki tarafa düşmesi → grup bazlı ayrım (§2.4).** Satır bazlı bir ayrımda aynı birleşimin bir kopyası eğitimde, bir kopyası testte bulunabilir. O zaman test skoru yeni olaylara genellemeyi değil, görülmüş girdileri hatırlamayı ölçebilir. 3. hafta laboratuvarı bunu bir sızıntı kaynağı olarak sayıyor.
   Tekilleştirme bu sorunu **tek başına çözmez**: etiketi çelişen grupların iki satırı ana veride de aynı öznitelikleri taşır, tam veride ise aynı birleşim binlerce satırda tekrarlanır. Bunu önleyen, ayrımın satır değil grup bazında yapılmasıdır.

**Dikkat: iki adım da 14 sütunla çalışır, model ise 12 sütun görür.** Yalnızca süreç numaralarında (`processId`, `parentProcessId`) ayrışan iki satır ana veride ayrı satırlardır ve farklı gruplara, hatta eğitim ve doğrulama taraflarına düşebilir. Ama model için bunlar **aynı girdidir**. Bunun ne kadar sık olduğu §2.5'te ölçülüyor.

**Aynı görünen satırlar hata değil.** 3. hafta laboratuvarı, kimlik sütunu olmayan bir tabloda aynı görünen satırların farklı kişiler olabileceğini ve otomatik silinmemesi gerektiğini hatırlatıyor.
Bizde de durum böyle: bu satırlar farklı anlarda, farklı iş parçacıklarında ya da farklı sunucularda kaydedilmiş gerçek olaylar. Makale de bu doğal tekrarları korumuş. Bu yüzden ham veriyi silmiyoruz; ana analizde her farklı 14 öznitelik birleşimini bir kez kullanıyoruz ve kaç kez tekrarlandığını ayrı bir sütunda saklıyoruz.

**Karar (02.12.2026):**
- Ana analiz için 14 özniteliğe göre tekilleştirme yapılır (aşağıdaki tabloda seçenek b). Tekilleştirme anahtarı 14 sütundur (`FEATURES`); ana model ise bunlardan 12'sini kullanır (§2.5).
- Tekilleştirilmemiş veri duyarlılık analizi için saklanır.
- Aynı özniteliklere sahip olup etiketi farklı olan gruplarda keyfi olarak bir etiket seçilmez. Her (öznitelikler, `sus`) birleşimi ayrı bir satır olarak korunur. Bu yüzden tekilleştirme **etiketi kullanır**; bu, tam veride etiketi kullanan üç zorunlu adımdan biri.
- Bir birleşimin ham veride kaç kez geçtiği `n_events` sütununda saklanır. Bu sütun model girdisi değildir."""),
    code("""main = build_main(full)
# Tüm verinin şüpheli sayıları burada gösterilmez (test grupları dahil olurdu); sınıf oranları §3.2'de, yalnızca eğitimde.
dedup_table = pd.DataFrame({"kalan_kayit": [len(raw), len(raw) - dup_all16, len(main)]},
                           index=["ham veri", "(a) 16 sütunda birebir tekrar silinir", "(b) 14 öznitelik + sus'a göre tekilleştirme (ANA)"])
dedup_table["silinen_%"] = (100 * (1 - dedup_table.kalan_kayit / len(raw))).round(2)
print(f"Farklı öznitelik grubu: {full.feature_group.nunique():,}")
dedup_table"""),
    md("""**Ne bulduk?**
- (a) seçeneği, yani 16 sütunun hepsinde birebir tekrar silmek, hiçbir satırı silmiyor.
- (b) seçeneği kayıtların %96,12'sini birleştiriyor. **Ana veri 44.217 satır.**
- Tekilleştirmenin sınıf oranını nasıl değiştirdiği burada tüm veride (test grupları dahil) hesaplanmıyor; §3.2'de yalnızca eğitim gruplarında gösteriliyor.

**44.201 grup ile 44.217 satır neden farklı?** Bir **öznitelik grubu** (`feature_group`), 14 özniteliği aynı olan bütün ham kayıtlardır; veride 44.201 grup var.
Grupların 16'sında ham kayıtların bir kısmı `sus = 0`, bir kısmı `sus = 1` etiketli. Bu 16 grubun her biri ana veride iki satırla temsil ediliyor. Sonuç: 44.201 + 16 = **44.217 satır**.

**Projeye etkisi:** Modeller ana veride eğitilecek ve değerlendirilecek. PR-AUC'nin "beceri yok" referansı değerlendirilen verinin pozitif oranına eşittir: eğitim kümesinde ≈ **0,10** (§2.4), önerideki 0,15 değil."""),
    code("""groups = full.groupby("feature_group").sus.agg(["size", "nunique", "sum"])
conflicts = groups[groups["nunique"] > 1].rename(columns={"size": "ham_kayit", "sum": "ham_sus_1"}).drop(columns="nunique")
print(f"Etiketi çelişen grup: {len(conflicts)} | bu gruplardaki ham kayıt: {conflicts.ham_kayit.sum()} | ana veride bu gruplardan gelen satır: {int(main.label_conflict.sum())}")
conflict_rows = main[main.label_conflict][["feature_group", "eventName", "processName", "returnValue", "stackDepth", "sus", "n_events"]]
conflict_rows.head(10)"""),
    md("""**Etiketi çelişen 16 grup.** Bu gruplarda toplam 60 ham kayıt var. Örneğin `run-parts` sürecinin aynı özniteliklere sahip `stat` olayı, bazı kayıtlarda şüpheli, bazılarında değil olarak etiketlenmiş.
- **Neden iki etiketi de koruyoruz?** Hangisinin "doğru" olduğunu bilmiyoruz. Çoğunluk etiketini ya da ilk satırı seçmek keyfi bir karar olurdu ve veride gerçekten var olan belirsizliği gizlerdi.
- **Projeye etkisi:**
  - 14 öznitelikle hiçbir model bu 32 satırın hepsini doğru sınıflandıramaz, çünkü aynı girdiye iki farklı cevap bekleniyor. 44.217 satırın içinde bu pay çok küçük.
  - Grup bazlı ayrım (§2.4) bu iki satırın hep aynı tarafa düşmesini sağlıyor. Böylece aynı 14 öznitelik birleşimi bir etiketle eğitimde, öbür etiketle testte yer almıyor.
  - Modelin gördüğü 12 sütunda etiket çelişkisi çok daha geniş; eğitim kümesindeki boyutu §3.2'de."""),
    code("""# Tekrar sayısının dağılımı: bir (öznitelik, sus) birleşimi ham veride kaç kez geçiyor?
freq = main.n_events.describe(percentiles=[.5, .9, .99]).round(1)
top_share = main.n_events.nlargest(100).sum() / main.n_events.sum()
print(f"En sık 100 birleşim, ham kayıtların %{100*top_share:.1f}'ini oluşturuyor.")
freq.to_frame("n_events")"""),
    md("""**Ne bulduk?** Ana verideki satırların yarısı ham veride en fazla 2 kez geçiyor (ortanca 2). %99'u en fazla 277 kez geçiyor. Ama en sık birleşim tek başına 142.401 kez tekrarlanıyor ve en sık 100 birleşim ham kayıtların %20,7'sini oluşturuyor.

**Projeye etkisi:** Ham veri, az sayıda çok sık olayın ağırlığı altında. Tekilleştirme bu ağırlığı kaldırıyor. Bu yüzden iki veri, iki amaç için kullanılıyor:
- **Ana veri** (tekilleştirilmiş, 44.217 satır): Modelleme ve değerlendirme bu veride yapılır. Her farklı (14 öznitelik, `sus`) birleşimi bir kez yer alır. Modelin gördüğü 12 sütun açısından ise ana veride de çok sayıda tekrar var (§2.5).
- **Tam veri** (tekilleştirilmemiş, 1.141.078 satır): Duyarlılık analizi ve ham sıklığa göre betimlemeler için saklanır. `hostName` ve `timestamp` yalnızca bu veride var.

Tekrarların skoru ne kadar etkilediği henüz ölçülmedi. Ölçüm, §2.4'ün sonunda tanımlanan duyarlılık analizi tasarımıyla yapılacak."""),
    md("""**Neden önceki ön bakışta 39.060 satır çıkmıştı?** İlk hızlı hesapta `stackDepth`, listedeki virgüller sayılarak hesaplanmıştı (virgül sayısı + 1). Bu formül boş listeyi (`[]`) 1 sayar.
843.018 satırın gerçek derinliği 0 olduğu hâlde 1 sayıldı ve bu satırlar gerçek derinliği 1 olan satırlarla aynı gruba düştü. Grup sayısı azaldığı için kalan satır sayısı da azaldı. Aşağıdaki hücre, iki hesabı karşılaştırarak bunu yeniden üretiyor.
**Bu yüzden 39.060 sayısı kullanılmıyor.** Doğru tanımla ana veri 44.217 satırdır; raporda yalnızca bu sayı kullanılır."""),
    code("""# Virgül formülü = gerçek derinlik, ancak 0 yerine 1 (boş liste "[]" de 1 sayılır)
alt = full[FEATURES + [TARGET]].assign(stackDepth=full.stackDepth.clip(lower=1)).drop_duplicates()
alt_rows = len(alt)
print(f"Virgül formülüyle: {alt_rows:,} satır  (önceki ön bakış: 39.060)")
print(f"Doğru stackDepth ile: {len(main):,} satır")
assert alt_rows == 39_060
del alt"""),

    md("""### 2.3 İşlenmiş verinin kaydedilmesi
**Neden?** Sonraki notebook'lar ham CSV'leri yeniden işlemeden aynı veriyi kullanabilsin. Bütün sayılar tek bir dosyada toplansın ki rapordaki sayıların tek kaynağı olsun.

| Dosya | İçerik | Ne için? | Depoya girer mi? |
|---|---|---|---|
| `data/processed/main.parquet` | Ana veri: 14 öznitelik, `sus` ve yardımcı sütunlar | Modelleme ve değerlendirme | Hayır (yeniden üretilir) |
| `data/processed/full.parquet` | Tekilleştirilmemiş veri; `hostName`, `timestamp`, `evil` dahil | Duyarlılık analizi, sunucu bazlı EDA | Hayır |
| `results/data_audit.json` | Bu notebook'taki veri sayıları | Rapordaki sayıların tek kaynağı | Evet |
| `results/label_conflicts.json` | Etiketi çelişen 16 grup | Belgeleme | Evet |

Yardımcı sütunların (`n_events`, `n_evil`, `group_size`, `label_conflict` vb.) anlamı veri sözlüğünün 3. bölümünde. Hiçbiri model girdisi değildir."""),
    code("""PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
main.to_parquet(PROCESSED_DIR / "main.parquet", index=False)
full.to_parquet(PROCESSED_DIR / "full.parquet", index=False)

summary = audit(raw, full, main)
summary["exact_duplicate_rows_all_16_columns"] = dup_all16
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "data_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
conflicts.to_json(ROOT / "results" / "label_conflicts.json", orient="index", indent=2)
for p in ["main.parquet", "full.parquet"]:
    print(p, f"{(PROCESSED_DIR / p).stat().st_size / 1e6:.1f} MB")"""),

    md("""### 2.4 Ortak ayrım ve CV katmanları (dosyadan okunur)
**Neden?** Modeli eğitimde görmediği olaylarla değerlendirmek istiyoruz. Bunun için aynı 14 öznitelik birleşimi (öznitelik grubu) asla hem eğitim hem değerlendirme tarafında bulunmamalı. Ayrıca bütün modeller aynı katmanları kullanmalı ki karşılaştırma adil olsun.
Bu güvence 14 sütun içindir. Model 12 sütun gördüğü için, yalnızca süreç numaralarında ayrışan farklı gruplar modele aynı girdi olarak görünür ve iki tarafa düşebilir (§2.5).

**Ayrım nasıl yapıldı?** Proje Önerisi'nde tabakalı, satır bazlı bir %80/%20 ayrım öngörülmüştü. Tekilleştirme kararından sonra bu ayrım şöyle uyarlandı:
- **Ayrım birimi öznitelik grubudur (`feature_group`), satır değil.** Bir grubun bütün satırları aynı tarafa düşer. Etiketi çelişen 16 grubun iki satırı da, bir birleşimin tam verideki binlerce kaydı da hep birlikte hareket eder.
- **Tabakalama** (stratification), her parçada şüpheli oranının yaklaşık aynı kalmasını sağlar. `StratifiedGroupKFold` hem grupları bölmez hem de bu oranı korumaya çalışır.
- **Final test kümesi:** `StratifiedGroupKFold(5, shuffle=True, random_state=42)` ile ayrıldı; ilk katman final test kümesidir (≈ %20). Eğitim kısmında aynı yöntemle 5 CV katmanı üretildi.
- **Çapraz doğrulama** (CV): Eğitim kümesi 5 parçaya (katmana) bölünür. Her turda bir katman doğrulama için ayrılır, model diğer dördüyle eğitilir. Böylece her model 5 skor alır; bunların ortalaması ile standart sapması raporlanır.
- **Final test kümesinin kullanımı:** En sonda, bir kez kullanılır. Ekip dört modelin de bu tek değerlendirmede raporlanmasını istiyor. Bu, önerideki "yalnızca seçilen model" kuralından bir değişiklik ve hocanın teyidini bekliyor (`reports/final_test_protokolu.md`).

**Ayrım okunur, yeniden üretilmez.**
- Ortak ayrım 02.12.2026'da bir kez üretildi ve `results/group_splits.parquet` dosyasına kaydedildi.
- Aynı kod, farklı scikit-learn sürümlerinde farklı bir ayrım verebiliyor (denetim kaydı).
- Bu yüzden aşağıdaki hücre dosyayı **yalnızca okur** ve üç şeyi doğrular:
  1. Dosyanın parmak izi (SHA-256) kayıtlı değerle aynı mı?
  2. Dosyadaki gruplar, bu notebook'ta üretilen ana verinin gruplarıyla aynı mı?
  3. Grup numaraları aynı 14 öznitelik birleşimlerine mi karşılık geliyor (eşleme izi)?
- Dosya eksikse ya da bir kontrol başarısız olursa notebook **açık bir hata verir**; yeni ayrım üretmez ve dosyanın üzerine yazmaz."""),
    code("""# Ortak ayrımı YENİDEN ÜRETMEZ ve ÜZERİNE YAZMAZ: mevcut dosyayı okur, parmak izini ve grup eşlemesini doğrular.
# Dosya eksikse ya da doğrulama başarısızsa açık hata verir.
splits = load_verified_splits(main)
m = attach_splits(main, splits)
check_no_group_leakage(m)

# Final test kümesi için yalnızca satır sayısı (etiket özeti yok); şüpheli sayıları yalnızca eğitim kümesi ve CV katmanları için.
split_table = m.groupby("set").size().to_frame("kayit")
split_table["pay_%"] = (100 * split_table.kayit / len(m)).round(2)
tr_sus = m.loc[m.set == "train", "sus"]
print(f"Eğitim kümesi: {len(tr_sus):,} satır, {int(tr_sus.sum()):,} şüpheli (%{100 * tr_sus.mean():.2f})")
cv_table = m[m.set == "train"].groupby("cv_fold").sus.agg(kayit="size", sus_1="sum", sus_orani="mean")
display(split_table); display(cv_table.round(4))"""),
    md("""**Ne bulduk?** Üç doğrulama da geçti ve `check_no_group_leakage` hata vermedi: hiçbir grup iki tarafa bölünmemiş.
- Final test kümesi 8.843 satır (%20,00). Eğitim kümesi 35.374 satır; bunların 3.536'sı şüpheli (%10,00).
- CV katmanlarının her biri yaklaşık 7.075 satır ve 707–708 şüpheli içeriyor.

Final test kümesi için yalnızca satır sayısı yazdırılıyor; etiket özeti üretilmiyor.

**Projeye etkisi:** Bundan sonraki bütün notebook'lar katmanları `attach_splits()` ile bu dosyadan okur. Final test satırları bundan sonra hedef etiketli hiçbir analize girmiyor. §2.5'te yalnızca, korumaların test satırlarını reddettiğini göstermek ve 12 sütunluk girdileri saymak için (etiketsiz) kullanılıyorlar."""),
    code("""# Aynı katmanlar tam (tekilleştirilmemiş) veriye de uygulanabilir: her ham satır kendi grubunun tarafına düşer.
f = attach_splits(full[["feature_group", "sus"]], splits)
check_no_group_leakage(f)
full_split = f.groupby("set").size().to_frame("kayit")          # test için yalnızca satır sayısı
full_split.loc["train", "sus_orani"] = round(f.loc[f.set == "train", "sus"].mean(), 4)
full_split"""),
    md("""**Ne bulduk?** Her ham satır kendi grubunun tarafına düştü; tam veride eğitim tarafında 943.954, test tarafında 197.124 satır var. Tam verinin eğitim gruplarında şüpheli oranı %17,82; aynı grupların tekilleştirilmiş hâlinde (ana veri, eğitim kümesi) %10,00.
Bunun nedeni, bazı grupların ham veride çok sık tekrarlanması. Ayrım ana verideki satırlara göre tabakalandı; her grubu bir kez sayar, kaç kez tekrarlandığına bakmaz. Bu yüzden tam veride tarafların oranları ana veridekinden farklı olabilir. Örneğin ham veride 142.401 kez geçen şüpheli birleşim eğitim tarafına düştü (§3.4). Tam verinin test tarafı için oran hesaplanmıyor.

**Projeye etkisi: duyarlılık analizi tasarımı.** Ana veri ile tam verinin satır ağırlıkları ve pozitif oranları farklı. Bu yüzden "tekilleştirilmiş veride skor X, tam veride Y" karşılaştırması, farkı tek başına tekrarlara bağlamaya yetmez.
Tekilleştirmenin **eğitim** üzerindeki etkisini ölçmek için değerlendirme sabit tutulur, yalnızca eğitim verisi değişir:
1. İki model eğitilir; ikisi de aynı katmanları ve aynı hiperparametreleri kullanır:
   - **A:** tekilleştirilmiş eğitim satırlarıyla
   - **B:** aynı grupların tekilleştirilmemiş eğitim satırlarıyla
2. İki model de **aynı değerlendirme satırlarında ve aynı ağırlıklarla** puanlanır. İki ayrı değerlendirme yapılır:
   - (i) tekilleştirilmiş doğrulama satırları, ağırlıksız (her 14 öznitelik birleşimi bir kez)
   - (ii) aynı satırlar `n_events` ağırlığıyla, yani ham sıklık dağılımı
3. Her tabloda değerlendirme kümesinin pozitif oranı, yani PR-AUC'nin "beceri yok" referansı, birlikte verilir.

A ile B arasındaki fark bu durumda yalnızca eğitim verisinden kaynaklanır. Ekip kararıyla bu analiz model notebook'ları hazır olunca, yalnızca eğitim içindeki CV'de yapılacak."""),

    md("""### 2.5 Model girdileri ve sızıntı korumaları
**Neden?** Hangi sütunun modele girebileceğini kodla sınırlamak, yanlışlıkla bir sızıntı sütununun ya da sunucu kimliğinin modele girmesini engeller. Bu kurallar bütün model notebook'ları için ortak.

**Kurallar:**
- **Ana model girdileri** `src.features.MODEL_FEATURES` listesindeki 12 sütundur. `model_inputs()` bir izin listesiyle çalışır ve bu listenin dışındaki her sütunu reddeder. Bir model sahibi bu 12 sütunun belgelenmiş bir alt kümesini kullanabilir; alt küme de `model_inputs(df, [...])` ile alınır.
- **`FEATURES` (14 sütun)** verinin tanımı olarak kalır: tekilleştirme ve grup numaraları bununla üretildi. İki liste arasındaki fark süreç numaraları (`processId`, `parentProcessId`).
- **Ablation girdileri** yalnızca `ablation_inputs(drop=..., add=...)` ile alınır. `drop` yalnızca `MODEL_FEATURES` içinden olabilir; `add` yalnızca `processId`, `parentProcessId`, `hostName` ya da `timestamp` olabilir. Ek denemeler yalnızca CV içinde yapılır.
- **CV katmanları:** `cv_folds()` kullanılır. Bu fonksiyon test satırı içeren, katman değeri 0–4 dışında olan ya da eksik katmanlı girdiyi reddeder. Korumaların testleri `tests/test_guards.py` dosyasında.
- **Model girdisi olmayanlar:** `sus`, `evil`, `feature_group`, `row_id`, `n_*`, `group_size`, `label_conflict`, `eventName`, `hostName`, `timestamp` ve `source_file`.
- **Ön işleme:** Kategorik kodlama, ölçekleme ve dönüşümler model notebook'larında, `Pipeline` içinde yapılır ve her CV katmanında yalnızca eğitim kısmından öğrenilir. Ortak olan tek ayar nadir kategori eşiği: en az 20 kayıt. Eğitimde hiç görülmemiş değerlerin nasıl kodlandığı kodlayıcıya göre değişir (§3.8).

**Süreç numaraları neden ana modelde yok? (karar 12.12.2026)**
- **Numara olayın değil, oturumun etiketi:** İşletim sistemi 0, 1 ve 2 dışındaki numaraları süreç açılırken verir. Aynı numara başka bir sunucuda ya da başka bir zamanda bambaşka bir programa ait olabilir.
- **Anlamlı kısım modelde:** Numaranın anlamlı kısmı (0, 1, 2) `isOSProcess` ve `isOSParent` ile modelde kalıyor.
- **Ezberleme riski:** Şüpheliler büyük ölçüde tek bir saldırı oturumundan geliyor. Numaralar modele girerse model o oturumun numaralarını ezberleyebilir; skor yükselir ama öğrenilen şey genellenebilir bir örüntü olmaz.
- **Yalnızca ablation:** Numaralı modeller yalnızca ablation olarak denenir ve raporlanır.
- **Öneriden sapma:** Proje Önerisi bu iki sütunu kategorik öznitelik olarak listeliyordu. Karar Ece'nin ön denemesinde doğdu; o ön denemenin eğitim kümesi bugünkü final testin çoğunu içeriyordu (denetim kaydı). Bu yüzden asıl gerekçe yukarıdaki anlam gerekçesidir. Karar sabitlendi; yeni skorlara bakılarak geri alınmayacak.

Aşağıdaki hücre korumaların çalıştığını gösteriyor: model girdisi 12 sütun ve test satırları içeren bir girdi `cv_folds()` tarafından reddediliyor."""),
    code("""X_check = model_inputs(m[m.set == "train"])
assert list(X_check.columns) == MODEL_FEATURES and len(list(cv_folds(m[m.set == "train"]))) == 5
try:
    list(cv_folds(m))  # test satırları içeren girdi reddedilmeli
    raise AssertionError("cv_folds test satırlarını kabul etti!")
except ValueError as e:
    print("Beklenen koruma:", e)
try:
    model_inputs(m, MODEL_FEATURES + PROCESS_ID_FEATURES)  # süreç numaraları ana modele girmemeli
    raise AssertionError("model_inputs süreç numaralarını kabul etti!")
except ValueError as e:
    print("Beklenen koruma:", e)
print("Model girdisi sütunları:", list(X_check.columns))"""),
    md("""**Ne bulduk?** İki koruma da beklendiği gibi hata verdi: `cv_folds()` test satırlarını, `model_inputs()` süreç numaralarını reddetti. Model girdisi 12 sütun.

**Projeye etkisi:** Model notebook'ları girdilerini yalnızca bu fonksiyonlarla alır. Bir notebook yanlışlıkla `evil`, `hostName` ya da süreç numaralarını ana modele vermeye çalışırsa kod hata verir."""),
    md("""**14 sütunla tekilleştirme, 12 sütunla model: fark ne kadar büyük?**
**Neden?** Tekilleştirme ve grup bazlı ayrım 14 sütunla yapıldı; ana model ise 12 sütun görüyor. Yalnızca süreç numaralarında ayrışan satırlar ana veride ayrı satırlardır ve farklı katmanlara düşebilir, ama model için aynı girdidir. Bu hücre bunun ne kadar sık olduğunu ölçüyor.
- **Etiket kullanılmıyor.** Yalnızca girdilerin birebir aynı olup olmadığına bakılıyor.
- CV katmanları için hesaplanıyor. Final test satırlarının eğitimde eşi olup olmadığı burada hesaplanmıyor; o kırılım final test protokolünde önceden kayıtlı (§4.2)."""),
    code("""key12 = m.groupby(MODEL_FEATURES, sort=False, dropna=False).ngroup()   # 12 sütunluk girdi kimliği (etiketsiz)
print(f"Ana veri: {len(m):,} satır | 12 sütunluk farklı girdi: {key12.nunique():,} | "
      f"girdisi en az bir başka satırla aynı olan satır: {int(key12.duplicated(keep=False).sum()):,}")
tr_m = m[m.set == "train"].reset_index(drop=True)
k_tr = tr_m.groupby(MODEL_FEATURES, sort=False, dropna=False).ngroup().to_numpy()
twin = []
for k, (tr_idx, va_idx) in enumerate(cv_folds(tr_m)):
    seen = np.isin(k_tr[va_idx], k_tr[tr_idx])   # doğrulama satırının girdisi, katmanın eğitim kısmında birebir var mı?
    twin.append({"katman": k, "dogrulama_satiri": len(va_idx), "egitimde_ayni_girdisi_olan": int(seen.sum()),
                 "oran_%": round(100 * seen.mean(), 1)})
pd.DataFrame(twin).set_index("katman")"""),
    md("""**Ne bulduk?**
- Ana verideki 44.217 satır, modelin gördüğü 12 sütun açısından yalnızca **5.077 farklı girdiye** karşılık geliyor. 40.599 satırın girdisi en az bir başka satırla birebir aynı.
- Her CV katmanında doğrulama satırlarının **%90,6–91,1'inin** birebir aynı girdisi, o katmanın eğitim kısmında var. Eğitimde eşi olmayan doğrulama satırı her katmanda yalnızca ≈ 650.

**Projeye etkisi:**
- "Ana veri her farklı girdiyi bir kez içerir" ifadesi yalnızca 14 sütun için doğru. Model açısından bir girdi, kaç farklı süreç numarasıyla görüldüyse ana veride o kadar satırla temsil ediliyor; bu da o girdiye ağırlık veriyor.
- Grup bazlı ayrım, aynı 14 sütunluk birleşimin iki tarafa düşmesini engelliyor; **aynı model girdisinin iki tarafa düşmesini engellemiyor.** Bu yüzden CV skorları büyük ölçüde eğitimde birebir görülmüş girdiler üzerinde ölçülecek ve görülmemiş girdilere genellemeyi tek başına göstermeyecek.
- Model notebook'larında CV sonuçları ayrıca iki alt kümede raporlanacak: eğitimde aynı girdisi olan ve olmayan doğrulama satırları (proje_kararlari.md §7, madde 7; final test protokolü §4.2). Görülmemiş alt küme küçük olduğu için skorları daha oynak olacak.
- Ayrım ve tekilleştirme kararı değişmiyor; katman dosyası sabit. Bu durum bir sınırlılık olarak raporlanır (rapor §8.1, §10.2)."""),

    # ------------------------------------------------------------------------------------------ 3 EDA
    md("""## 3. Keşifsel veri analizi (yalnızca eğitim grupları)
**Bu bölümün sorusu.** Hangi öznitelikler şüpheli olaylarla ilişkili görünüyor ve bu ilişkiler model aşaması için ne anlama geliyor?
Yapı, 2. haftadaki keşif raporu örneğini izliyor: önce kullanılan veri, sonra tek değişkenli bulgular ve gruplara göre farklar, en sonda sınırlılıklar ve model aşamasına notlar.

**Sızıntıya karşı kural:** Bu bölümdeki **hedef etiketli bütün analizler yalnızca eğitim gruplarında** yapılıyor. Kaydedilen dosyalar yeniden okunuyor, final test gruplarının satırları hemen ayıklanıyor ve bellekten siliniyor.

**Kullanılan iki veri.** Her tablo ve şeklin başlığında hangisinin kullanıldığı yazıyor:
- **Tekil eğitim verisi:** Ana verinin eğitim kümesi, 35.374 satır. Her (14 öznitelik, `sus`) birleşimi **bir kez** sayılır. Modeller bu veriyle eğitilecek.
- **Tekrarlı eğitim verisi:** Tam verinin eğitim gruplarına ait bütün ham satırları, 943.954 satır. Her olay ham veride **kaç kez geçtiyse o kadar** sayılır. `hostName` gibi sunucu bilgileri yalnızca bu veride var.

İkisi aynı öznitelik gruplarını kapsıyor; yalnızca satırların ağırlığı farklı. Bu yüzden aynı soru iki veride farklı oranlar verebilir. Şekillerin içinde "tam veri, eğitim grupları" tekrarlı veriyi, "ana veri, eğitim kümesi" tekil veriyi gösteriyor.

Şekiller `reports/figures/` klasörüne numaralı olarak kaydedilir."""),
    code("""import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

FIG_DIR = ROOT / "reports" / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
C_NEG, C_POS, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"figure.dpi": 110, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10})
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight"); plt.show()

del raw, full, main, m, f, X_check                                   # tam veri ve test grupları bellekten çıkıyor
train = attach_splits(load_main(), splits)
train = train[train.set == "train"].reset_index(drop=True)          # tekil eğitim verisi
full_train = attach_splits(load_full(), splits)
full_train = full_train[full_train.set == "train"].reset_index(drop=True)   # tekrarlı eğitim verisi
assert (train.set == "train").all() and (full_train.set == "train").all()
print(f"Ana veri eğitim kümesi: {len(train):,} | tam veri, eğitim grupları: {len(full_train):,}")"""),

    md("""### 3.1 Şüpheli olaylar hangi sunucularda? (Veri: tekrarlı eğitim verisi)
**Neden?** Şüpheliler tek bir sunucuda yoğunlaşıyorsa, sunucu kimliği hedefle çok güçlü ilişkili olur ve modele girerse sızıntı gibi davranır. Sunucu adı (`hostName`) yalnızca tam veride var, çünkü ana verideki bir satır birden fazla sunucudan gelmiş olabilir.

**Tablo 1. Sunuculara göre kayıt ve şüpheli sayıları.** Yüzdelerin paydası farklı:
- `sus_orani_%` = o sunucudaki şüpheli kayıt / **o sunucudaki** bütün kayıtlar
- `tum_suslerin_payi_%` = o sunucudaki şüpheli kayıt / tekrarlı eğitim verisindeki **bütün şüpheli** kayıtlar"""),
    code("""host = full_train.groupby("hostName", observed=True).agg(dosya=("source_file", lambda s: ",".join(sorted(s.astype(str).unique()))),
                                                   kayit=("sus", "size"), sus_1=("sus", "sum"), evil_1=("evil", "sum"))
host["sus_orani_%"] = (100 * host.sus_1 / host.kayit).round(2)
host["tum_suslerin_payi_%"] = (100 * host.sus_1 / host.sus_1.sum()).round(2)
host = host.sort_values("sus_1", ascending=False)
host"""),
    code("""fig, ax = plt.subplots(figsize=(7, 4))
h = host.sort_values("tum_suslerin_payi_%")
ax.barh(h.index.astype(str), h["tum_suslerin_payi_%"], color=C_POS, height=0.6)
for y, v in enumerate(h["tum_suslerin_payi_%"]):
    if v >= 1: ax.text(v + 1, y, f"%{v:.1f}".replace(".", ","), va="center", color=INK, fontsize=9)
ax.set_xlabel("Tüm şüpheli olayların payı (%)"); ax.set_ylabel("")
ax.set_title("Şekil 1. Şüpheli olayların sunuculara dağılımı (tam veri, eğitim grupları)", loc="left", color=INK)
save(fig, "sekil_01_sunucu_sus_payi.png")"""),
    md("""*Şekil 1. Tekrarlı eğitim verisindeki şüpheli olayların %99,03'ü tek bir sunucudan (`ip-10-100-1-217`, testing dosyasının sunucusu) geliyor.*

- **Gözlem:** Bu sunucuda kayıtların %92,00'si şüpheli. Şüphelisi olan diğer 10 `hostName` değerinde grup içi oran %0,05 ile %2,30 arasında; bu değerlerin hiçbirinde `evil = 1` kayıt yok. `ubuntu` adlı kayıtlarda (264.008 kayıt) hiç şüpheli yok. Tabloda 12 farklı `hostName` değeri var; bu kesin olarak 12 farklı sunucu anlamına gelmiyor.
- **Yorum:** Sunucu kimliği hedefle çok güçlü ilişkili. `hostName` modele girerse model "şüpheli olay nedir?" yerine büyük ölçüde "hangi sunucu?" sorusunu öğrenebilir.
- **Sınanmamış açıklama:** Şüphelilerin bu kadar yoğun tek sunucuda olması, ana modele giren başka özniteliklerin de dolaylı olarak bu sunucuyu ya da bu tek saldırıyı temsil edebileceğini düşündürüyor. Bunu §3.6'da ve ablation denemelerinde ele alacağız.
- **Projeye etkisi:** `hostName` ve `timestamp` sütunlarını ana modele almama kararı öneriden geliyor. Bu şekil o kararı değiştirmiyor, gerekçesini görünür kılıyor."""),
    md(f"""**Testing dosyasının sunucusu dışındaki şüpheliler.** Ece'nin ön incelemesinde, testing dosyası dışındaki birkaç `hostName` değerinde şüpheli olay sayılarının birbirine çok yakın olduğu fark edilmişti; bu, her sunucuda tekrarlanan rutin bir işlemin şüpheli etiketlendiğini düşündürüyordu. Bu gözlemi eğitim gruplarında sınıyoruz: `ip-10-100-1-217` (testing dosyasının sunucusu) dışındaki şüpheli kayıtlar hangi süreçlerden geliyor ve bu süreçler kaç farklı `hostName` değerinde görülüyor?
Not: `hostName` değeri ile sunucu birebir aynı şey olmayabilir (`ubuntu` adı iki dosyada geçiyor, §1.1). Bu yüzden tabloda "sunucu" değil, "`hostName` değeri" sayılıyor.

**Tablo 1b.** Paydası: `ip-10-100-1-217` dışındaki bütün şüpheli kayıtlar (tekrarlı eğitim verisi).

{ECE} Gözlem Ece'nin notebook'undan; tablo burada yalnızca eğitim gruplarıyla üretildi."""),
    code("""attacked = host.index[0]   # en çok şüpheli kaydı olan hostName (Tablo 1'in ilk satırı; testing dosyasının sunucusu)
other_sus = full_train[(full_train.hostName != attacked) & (full_train.sus == 1)]
routine = other_sus.groupby("processName", observed=True).agg(sus_kayit=("sus", "size"), hostName_sayisi=("hostName", "nunique"))
routine["payi_%"] = (100 * routine.sus_kayit / len(other_sus)).round(1)
print(f"{attacked} dışındaki şüpheli kayıt: {len(other_sus):,}; görüldüğü hostName değeri: {other_sus.hostName.nunique()}; "
      f"bunlardan evil = 1 olan: {int(other_sus.evil.sum())}")
routine.sort_values("sus_kayit", ascending=False).head(8)"""),
    md("""- **Gözlem:** `ip-10-100-1-217` dışında 1.633 şüpheli kayıt var; bunlar 10 farklı `hostName` değerinde görülüyor ve hiçbiri `evil = 1` değil. Bu kayıtların %85,0'i `systemd` sürecinden geliyor; `systemd`, `sh` ve `run-parts` şüphelileri 7'şer farklı `hostName` değerinde görülüyor.
- **Sınanmamış açıklama:** `systemd` hizmetleri başlatan, `run-parts` ise zamanlanmış görevlerde bir klasördeki betikleri sırayla çalıştıran bir araç. Aynı süreçlerin birçok `hostName` değerinde şüpheli etiketlenmesi, her sunucuda tekrarlanan rutin bir işin etiketleme kuralı gereği (§3.6) şüpheli sayıldığını düşündürüyor. Bu tablo bir saldırı olup olmadığını göstermiyor; yalnızca bu kayıtlarda `evil = 1` olmadığını gösteriyor. Bunu bu projede doğrulamadık.
- **Projeye etkisi:**
  - Ece'nin "rutin işlem" gözlemi bu tabloyla uyumlu. Tablo aynı sayıları değil, aynı süreçlerin birçok `hostName` değerinde şüpheli etiketlendiğini gösteriyor. Şüpheli etiketli olayların hepsi kötü amaçlı olmayabilir.
  - Bu olaylar tekrarlı eğitim verisindeki şüphelilerin %1'inden azı (1.633 / 168.206), bu yüzden genel tabloyu değiştirmiyor.
  - Model aşamasındaki hata analizinde `systemd` ve `run-parts` kaynaklı şüpheliler ayrıca incelenebilir."""),

    md("""### 3.2 Tekrarlar sınıf oranını nasıl değiştiriyor? (Veri: ikisi birlikte)
**Neden?** PR-AUC'nin "beceri yok" referansı değerlendirilen verinin pozitif oranıdır. İki verinin oranı farklıysa, skorlar hangi veride hesaplandığı belirtilmeden karşılaştırılamaz.

**Tablo 2. Aynı eğitim grupları için tekrarlı ve tekil verinin sınıf oranı.** Oranın paydası, ilgili verideki satır sayısı."""),
    code("""rate = pd.DataFrame({
    "kayit": [len(full_train), len(train)],
    "sus_1": [int(full_train.sus.sum()), int(train.sus.sum())]},
    index=["tam veri — eğitim grupları (tekrarlı)", "ana veri — eğitim kümesi (tekilleştirilmiş)"])
rate["sus_orani_%"] = (100 * rate.sus_1 / rate.kayit).round(2)
rate"""),
    md("""- **Gözlem:** Tekrarlı veride şüpheli oranı %17,82, tekil veride %10,00. Tablodaki sayılardan: şüpheli bir birleşim ham veride ortalama ≈ 48 kez (168.206 / 3.536), normal bir birleşim ≈ 24 kez (775.748 / 31.838) geçiyor.
- **Yorum:** Şüpheli olaylar, daha az sayıda farklı 14 öznitelik birleşiminin çok kez tekrarlanmasından oluşuyor. Tekilleştirme bu tekrar ağırlığını kaldırıyor.
- **Projeye etkisi:** PR-AUC'nin "beceri yok" referansı tekil veride ≈ 0,10. Tekrarlı veride bu referans daha yüksek olurdu. Bu yüzden her skor tablosunda hangi verinin kullanıldığı ve pozitif oranı birlikte verilmeli."""),
    md("""**Modelin gördüğü 12 sütunda etiket çelişkisi (Veri: tekil eğitim verisi).** §2.2'de 14 sütunda yalnızca 16 grubun etiketi çelişiyordu. Model ise 12 sütun görüyor; süreç numaraları çıkınca daha fazla girdi iki etiketle birlikte görülebilir. Bu hücre bunu yalnızca eğitim kümesinde sayıyor."""),
    code("""k12 = train.groupby(MODEL_FEATURES, sort=False, dropna=False).ngroup()
c12 = train.groupby(k12).sus.agg(["nunique", "size"])
c12 = c12[c12["nunique"] > 1]
print(f"Tekil eğitim verisinde 12 sütunluk farklı girdi: {k12.nunique():,} | iki etiketle de görülen girdi: {len(c12):,} "
      f"| bu girdilerin satırı: {int(c12['size'].sum()):,} (eğitim kümesinin %{100 * c12['size'].sum() / len(train):.1f}'i)")"""),
    md("""- **Gözlem:** Tekil eğitim verisindeki 35.374 satır, 12 sütun açısından 4.371 farklı girdiye karşılık geliyor. Bunlardan 128'i iki etiketle de görülüyor; bu girdiler 10.781 satır, yani eğitim kümesinin %30,5'i. 14 sütunda ise tüm ana veride yalnızca 16 grup (32 satır) çelişkiliydi.
- **Yorum:** Bu çelişkiler, süreç numaraları girdiden çıkarıldığı için ortaya çıkıyor: aynı olay, farklı süreç numaralarıyla bir kayıtta şüpheli, başka bir kayıtta normal etiketlenmiş.
- **Projeye etkisi:**
  - Bu satırlarda aynı girdiye iki farklı cevap bekleniyor. Hiçbir 12 sütunluk model bu satırların hepsini doğru sınıflandıramaz; bu, numarasız modellerin skoruna bir üst sınır koyar.
  - Süreç numaralı ablation'da skor bu yüzden yükselebilir. Bu yükseliş genellenebilir bir örüntüden çok oturum kimliğinin ezberlenmesini gösterebilir (§2.5'teki gerekçe). Süreç numarası kararı değişmiyor."""),

    md("""### 3.3 Sayısal özniteliklerin dağılımı (Veri: tekil eğitim verisi)
**Neden?** Sayısal bir öznitelik iki sınıfta farklı dağılıyorsa modele bilgi taşır. Dağılımlar tamamen örtüşüyorsa tek başına işe yaramaz.

Şekil 2'de her sınıfın dağılımı **ayrı ayrı normalize** edildi: çizgilerin altındaki alan her sınıf için 1. Yani şekil sınıfların büyüklüğünü değil, dağılımların **şeklini** karşılaştırıyor.
`returnValue` çok geniş bir aralığa yayıldığı için işaretli logaritma ile çizildi: işaret korunur, büyüklük log10(1 + |değer|) olur. Bu dönüşüm yalnızca çizim içindir."""),
    code("""fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, col in zip(axes, NUMERIC_FEATURES):
    data = train[col] if col != "returnValue" else np.sign(train[col]) * np.log10(1 + train[col].abs())
    bins = np.arange(data.min(), data.max() + 2) - 0.5 if col != "returnValue" else 40
    for lab, c, name in [(0, C_NEG, "sus = 0"), (1, C_POS, "sus = 1")]:
        ax.hist(data[train.sus == lab], bins=bins, density=True, histtype="step", linewidth=2, color=c, label=name)
    ax.set_xlabel(col if col != "returnValue" else "returnValue (işaretli log10)")
    ax.set_ylabel("yoğunluk")
axes[0].legend(frameon=False)
fig.suptitle("Şekil 2. Sayısal özniteliklerin sınıflara göre dağılımı (ana veri, eğitim kümesi)", x=0.01, ha="left", color=INK)
save(fig, "sekil_02_sayisal_dagilimlar.png")
train.groupby("sus")[NUMERIC_FEATURES].describe().T.round(2)"""),
    md("""*Şekil 2. `argsNum` iki sınıfta neredeyse aynı dağılıyor; `stackDepth` şüphelilerde daha düşük, büyük pozitif `returnValue` değerleri şüphelilerde daha sık.*

- **Gözlem (Tablo 3, şeklin altındaki özet):**
  - `argsNum`: ortalama 2,68 ve 2,74; çeyrekler iki sınıfta aynı.
  - `stackDepth`: ortanca normal olaylarda 1, şüphelilerde 0; ortalama 1,39 ve 0,64.
  - `returnValue`: ortanca iki sınıfta da 0; üst çeyrek normal olaylarda 4, şüphelilerde 106,5.
- **Yorum:** Tek başına `argsNum` iki sınıfı ayırmıyor gibi görünüyor. `stackDepth` ve `returnValue` dağılımları kayıyor ama büyük ölçüde örtüşüyor. Bu yüzden tek bir sayısal öznitelikle iyi bir ayrım beklemiyoruz.
- **Projeye etkisi:** Modelin bu öznitelikleri diğerleriyle birlikte kullanması gerekecek. `returnValue`'nun çok geniş aralığı, ölçeğe duyarlı modellerde (LR) bir dönüşüm gerektirebilir; bu karar model notebook'unda verilir."""),

    md(f"""### 3.4 Argüman sayısı ve dönüş işareti: tekrar ağırlığı bulguyu değiştiriyor mu? (Veri: ikisi birlikte)
**Neden?** Ece'nin ön incelemesinde, tekrarlı tam veride "şüpheli olayların çoğu 3 argümanlı ve hatayla dönüyor" bulgusu çıkmıştı. §3.3'te ise tekil veride `argsNum` iki sınıfta neredeyse aynı dağılıyor. Aynı soruyu iki veride yan yana soruyoruz ki farkın tekrar ağırlığından gelip gelmediğini görelim.

Her çubuk, o sınıfın içindeki payı gösteriyor (sınıf içinde normalize). `returnSign` −1 hata, 0 başarı, 1 başarı + bilgi demek.

{ECE} Şekil fikri (`argsNum` ve dönüş işaretinin sınıf içi payları) Ece'nin notebook'undan. Burada yalnızca eğitim gruplarında ve iki ağırlıkla yeniden hesaplandı."""),
    code("""SIGN_NAMES = {-1: "hata (<0)", 0: "başarı (0)", 1: "bilgi (>0)"}
def class_share(data, col):
    t = pd.crosstab(data[col], data.sus, normalize="columns").mul(100).round(1)
    return t.rename(index=SIGN_NAMES) if col == "returnSign" else t
views = {"tekil eğitim verisi": train, "tekrarlı eğitim verisi": full_train}
fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
for r, (label, data) in enumerate(views.items()):
    for c, col in enumerate(["argsNum", "returnSign"]):
        t, ax = class_share(data, col), axes[r, c]
        x = np.arange(len(t))
        ax.bar(x - 0.2, t[0], width=0.4, color=C_NEG, label="sus = 0")
        ax.bar(x + 0.2, t[1], width=0.4, color=C_POS, label="sus = 1")
        ax.set_xticks(x, t.index.astype(str)); ax.set_ylabel("sınıf içindeki pay (%)")
        ax.set_title(f"{col} — {label}", loc="left", color=INK)
axes[0, 0].legend(frameon=False)
fig.suptitle("Şekil 3. Argüman sayısı ve dönüş işaretinin sınıf içi payı (eğitim grupları)", x=0.01, ha="left", color=INK)
save(fig, "sekil_03_args_donus_isareti.png")
for col in ["argsNum", "returnSign"]:
    print(f"\\nTablo 4{'a' if col == 'argsNum' else 'b'}. {col}: sınıf içi pay (%)")
    display(pd.concat({label: class_share(data, col) for label, data in views.items()}, axis=1))
# Tekrarlı veride şüphelilerin ne kadarı en sık birkaç şüpheli birleşimden geliyor? (n_events = ham veride tekrar sayısı)
top_sus = train[train.sus == 1].nlargest(3, "n_events")
top_sus = top_sus.assign(tekrarli_suslerin_payi_pct=(100 * top_sus.n_events / full_train.sus.sum()).round(1))
print("\\nTablo 4c. Tekrarlı eğitim verisinde en sık 3 şüpheli birleşim")
top_sus[["eventName", "processName", "argsNum", "returnValue", "n_events", "tekrarli_suslerin_payi_pct"]]"""),
    md("""*Şekil 3. Tekrarlı veride şüphelilerin %87,8'i 3 argümanlı ve %87,5'i hatayla dönüyor; her 14 öznitelik birleşimi bir kez sayılınca bu paylar %32,3 ve %9,2'ye düşüyor.*

- **Gözlem:**
  - **Tekrarlı veride** (Ece'nin ön incelemesindeki görünüm): şüphelilerin %87,8'i 3 argümanlı, %87,5'i hatayla dönüyor. Normal olaylarda bu paylar %2,3 ve %3,5.
  - **Tekil veride:** şüphelilerin %32,3'ü 3 argümanlı (normal olaylarda %16,5). Hatayla dönen şüpheli payı ise %9,2, normal olaylarda %13,5. Yani tekil veride şüpheliler normal olaylardan **daha az** hatayla dönüyor; yön tersine dönüyor.
  - **Farkın kaynağı (Tablo 4c):** `tsm` sürecinin `connect` çağrısına ait **tek bir 14 öznitelik birleşimi** (aynı süreç numarası, 3 argüman, dönüş değeri −114) ham veride 142.401 ayrı kayıt olarak geçiyor. Bu birleşimin kayıtları tekrarlı verideki şüphelilerin %84,7'sini oluşturuyor; tekil veride ise bu birleşim tek bir satır.
- **Yorum:** Ece'nin bulgusu tekrarlı veri için doğru, ama büyük ölçüde tek bir öznitelik birleşiminin çok kez kaydedilmesinden geliyor. Her birleşim bir kez sayılınca `argsNum` = 3 farkı küçülüyor, hata farkı ise tersine dönüyor.
- **Sınanmamış açıklama:** Aynı `connect` çağrısının aynı hata koduyla binlerce kez kaydedilmesi, saldırı sırasında bir sürecin tekrar tekrar bağlantı kurmaya çalışmasına karşılık geliyor olabilir. Bunu bu projede doğrulamadık.
- **Projeye etkisi:**
  - Modeller tekil veride eğitildiği için bu birleşim ana veride tek satır. "3 argüman + hata = şüpheli" örüntüsü modelde tekrarlı verideki kadar güçlü olmayacak.
  - Bu, tekilleştirme kararının somut bir sonucu: aynı soru iki veride farklı, hatta zıt yönde cevap veriyor. Raporda her bulgunun hangi veride hesaplandığı yazılmalı.
  - Değerlendirme `n_events` ağırlığıyla yapılırsa bu olayın ağırlığı geri gelir. Tekrar ağırlığının etkisi duyarlılık analizinde (§2.4) ölçülecek."""),

    md(f"""### 3.5 Türetilmiş öznitelikler sınıflara göre (Veri: ikisi birlikte)
**Neden?** Türetilmiş öznitelikler (§2.1) iki sınıfta farklı değerler alıyorsa modele bilgi taşırlar. İkili özniteliklerin ortalaması, o özelliğe sahip satırların payıdır; örneğin bir sınıfta `isSystemUser` ortalaması 0,25 ise o sınıftaki satırların %25'i işletim sistemi kullanıcısından geliyor.

**Tablo 5. Türetilmiş özniteliklerin sınıflara göre ortalaması.** Satırlar (veri, `sus`) çiftleri.

{ECE} Tablo fikri Ece'nin notebook'undan; orada tam veride hesaplanmıştı, burada yalnızca eğitim gruplarında ve iki ağırlıkla hesaplandı."""),
    code("""derived_by_class = pd.concat({label: data.groupby("sus")[DERIVED_FEATURES].mean() for label, data in views.items()}).round(3)
derived_by_class"""),
    md("""- **Gözlem:**
  - `isSystemUser`: normal olayların hepsi (1,000) işletim sistemi kullanıcısından geliyor. Şüphelilerde bu pay tekil veride 0,285, tekrarlı veride 0,050.
  - `isDefaultMount`: şüphelilerde neredeyse 1 (0,997 ve 1,000); normal olaylarda 0,763 ve 0,653.
  - `stackDepth`: şüphelilerde daha düşük (tekil veride şüphelilerde 0,64, normal olaylarda 1,39; tekrarlı veride 0,03 ve 0,67).
  - `returnSign`: tekil veride şüphelilerin ortalaması daha yüksek (şüphelilerde 0,316, normal olaylarda 0,187), tekrarlı veride çok daha düşük (−0,839 ve 0,246). Bu, §3.4'teki tersine dönmenin aynısı.
  - `isOSProcess` iki sınıfta da ≈ 0; `isOSParent` tekil veride iki sınıfta neredeyse aynı (0,102 ve 0,105).
- **Yorum:** İki ikili öznitelik, `isSystemUser` ve `isDefaultMount`, sınıflar arasındaki en büyük farkı gösteriyor. `isSystemUser = 0` olan hiçbir normal olay yok: harici kullanıcıdan gelen her olay şüpheli. Bu, §3.6'daki etiketleme kuralıyla uyumlu. `isOSProcess` ve `isOSParent` tek başına neredeyse hiç bilgi taşımıyor; bu, karşılıklı bilgi sonucuyla da uyumlu (§3.7).
- **Projeye etkisi:**
  - `isSystemUser` güçlü ama etiket tanımından gelen bir sinyal olabilir; model yorumlanırken (rapor §9.3, §10.2) bu belirtilmeli.
  - `returnSign`'ın yönü veriye göre değiştiği için, katsayı ya da önem yorumu modelin eğitildiği tekil veriye göre yapılmalı.
  - `isOSProcess` ve `isOSParent` ana modelde kalıyor (öneri kararı). Burada bilgi taşımamaları tek değişkenli bir gözlem; diğer özniteliklerle birlikte katkıları model aşamasında görülecek."""),

    md("""### 3.6 Gruplara göre şüpheli oranı (Veri: tekil eğitim verisi)
**Neden?** Bazı kategoriler (bir kullanıcı, bir süreç, bir olay türü) şüpheli etiketiyle neredeyse birebir örtüşüyorsa model bunları kolayca kullanır. Bu sinyallerin genellenebilir olup olmadığını model aşamasından önce tartışmak gerekiyor.

Her grup için iki farklı yüzde hesaplıyoruz. **Paydaları farklı olduğu için ikisi aynı şeyi söylemez:**
- **Grup içi şüpheli oranı** (`grup_ici_sus_%`) = gruptaki şüpheli satır / **gruptaki** bütün satırlar. "Bu gruptan bir olay seçersem şüpheli olma olasılığı ne?"
- **Şüphelilerin payı** (`suslerin_payi_%`) = gruptaki şüpheli satır / tekil eğitim verisindeki **bütün şüpheli** satırlar (3.536). "Şüphelilerin ne kadarı bu gruptan geliyor?"

Örnek: Bir süreç çok sık görülüyorsa grup içi oranı düşük olsa bile şüphelilerin büyük bir payını taşıyabilir. Tersine, nadir bir süreç %100 şüpheli olup küçük bir pay taşıyabilir.

**Tablo 6.** Her öznitelik için şüphelilerin payına göre sıralanmış ilk 10 grup. Sıralamaya yalnızca **en az 100 satırı olan** gruplar giriyor; daha küçük gruplarda yüzdeler birkaç satırla çok değişebilir.
`userGroup` ve `mountGroup`, `isSystemUser` ve `isDefaultMount` sütunlarının okunaklı adlarıdır; yalnızca bu tablo için eklendi."""),
    code("""train["userGroup"] = np.where(train.isSystemUser == 1, "OS (<1000)", "harici (≥1000)")
train["mountGroup"] = np.where(train.isDefaultMount == 1, "varsayılan (4026531840)", "diğer")
def group_rates(col, min_n=100, top=None):
    g = train.groupby(col, observed=True).sus.agg(kayit="size", sus_1="sum")
    g["grup_ici_sus_%"] = (100 * g.sus_1 / g.kayit).round(2)
    g["suslerin_payi_%"] = (100 * g.sus_1 / train.sus.sum()).round(2)
    g = g[g.kayit >= min_n].sort_values("suslerin_payi_%", ascending=False)
    return g.head(top) if top else g
tables = {c: group_rates(c, top=10) for c in ["userGroup", "mountGroup", "returnSign", "argsNum", "eventName", "processName"]}
for c, t in tables.items():
    print(f"\\n=== {c} (≥100 kayıt; ilk 10) ==="); display(t)"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, col in zip(axes, ["eventName", "processName"]):
    t = group_rates(col, top=8).iloc[::-1]
    ax.barh(t.index.astype(str), t["grup_ici_sus_%"], color=C_POS, height=0.6)
    for y, (v, n) in enumerate(zip(t["grup_ici_sus_%"], t.kayit)):
        ax.text(v + 1, y, f"%{v:.0f} (n={n:,})".replace(",", "."), va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 115); ax.set_xlabel("Grup içi şüpheli oranı (%)"); ax.set_title(col, loc="left", color=INK)
fig.suptitle("Şekil 4. Şüphelilerin en çok geldiği 8 sistem çağrısı ve süreç (≥100 kayıt, eğitim kümesi)", x=0.01, ha="left", color=INK)
save(fig, "sekil_04_grup_sus_oranlari.png")"""),
    md("""*Şekil 4. Bazı süreçler tamamen şüpheli (`tsm`, `sh` %100); `sshd` ise şüphelilerin %21,3'ünü taşımasına rağmen grup içi oranı yalnızca %6,4.* Çubuklar şüphelilerin payına göre seçildi; çubuk uzunluğu grup içi oranı gösteriyor.

**Gözlem (Tablo 6 ve Şekil 4):**
- **Kullanıcı:** `userId` ≥ 1000 olan 2.530 satırın **tamamı** şüpheli ve bunlar bütün şüphelilerin %71,55'ini oluşturuyor. İşletim sistemi kullanıcılarında grup içi oran %3,06.
- **Bağlama alanı:** Şüphelilerin %99,66'sı varsayılan bağlama alanında (grup içi oran %12,66). Diğer bağlama alanlarında oran %0,16.
- **Süreç:** `tsm` (842 satır) ve `sh` (375 satır) %100 şüpheli; ikisi birlikte şüphelilerin yaklaşık %34'ü. `systemd` %66,2, `run-parts` %75,9. `sshd` 11.764 satırla tablodaki en kalabalık grup; grup içi oranı %6,40 ama şüphelilerin %21,30'u ondan geliyor.
- **Olay:** `socket` olaylarının %36,27'si şüpheli ve şüphelilerin %21,30'u bu olaydan. Diğer sık olaylarda oran %4,5–18,6.
- **`returnSign` ve `argsNum`:** Grup içi oranlar %6–18 arasında; tek başına güçlü bir ayrım görünmüyor.

**Yorum:** Bazı kullanıcı ve süreç değerleri şüpheli etiketiyle neredeyse birebir örtüşüyor. Bunlar modelin kolayca yararlanabileceği güçlü sinyaller. Ancak genelleme açısından üç nedenle temkinli olmalıyız:
1. **Etiketleme kuralı.** Makaleye göre honeypot kapsamında her harici kullanıcı trafiği şüpheli sayılmış (Highnam vd. 2021, dipnot 4). `userId` ≥ 1000 → %100 şüpheli bulgusu bu kuralla uyumlu. Yani `userId` ve `isSystemUser` sinyalinin bir kısmı olayın davranışından değil, **etiketin tanımından** geliyor olabilir.
   Burada "harici kullanıcı" yalnızca `userId` ≥ 1000 olan, işletim sistemi hesabı olmayan kullanıcı demek; **saldırgan demek değil**. Aynı dipnota göre bu trafiğin bir kısmını bulut sağlayıcısı başlatmış. "Şüpheli" etiketi de kesin bir saldırı kanıtı değil.
2. **Tek saldırı.** Şüphelilerin neredeyse tamamı tek sunucudan geldiği için (Şekil 1) `tsm` ve `sh` gibi adlar bu saldırıya özgü olabilir. Başka bir saldırıda aynı adlar görülmeyebilir.
3. **Değiştirilebilir ad.** Makale, saldırganın süreç adını zararsız bir adla değiştirebileceğini belirtiyor.

**Sınanmamış açıklama:** `sshd`'nin şüphelilerde büyük pay alması, honeypot'un SSH üzerinden girişe açık bırakılmasıyla ilişkili olabilir (makale §2.1). Bunu bu projede doğrulamadık.

**Projeye etkisi:** `processName` ablation'ı (eklenip çıkarılarak deneme) ve raporun sınırlılıklar bölümü (§10.2) bu yüzden önemli."""),
    md(f"""**Tablo 7. `userId` değerlerine göre şüpheli oranı (tekil eğitim verisi, bütün değerler).** Tablo 6'daki `userGroup` iki gruba özetliyordu; burada 8 değerin her biri ayrı görünüyor.

{ECE} `userId` değerlerine göre şüpheli oranı fikri Ece'nin notebook'undan (orada tam veride, şekil olarak); burada yalnızca eğitim gruplarında, tablo olarak."""),
    code("""group_rates("userId", min_n=1)"""),
    md("""- **Gözlem:** `userId` 1001 (2.326 satır) ve 1000 (204 satır) %100 şüpheli; ikisi birlikte şüphelilerin %71,55'i. `userId` 0 (root) 31.842 satırla en kalabalık değer: grup içi oranı %3,05, ama şüphelilerin %27,49'u buradan geliyor. 100 (%12,12) ve 109 (%3,06) değerlerinde az sayıda şüpheli var; 101, 102 ve 103'te hiç yok.
- **Projeye etkisi:**
  - `userId`'nin bilgisinin büyük kısmı 1000 eşiğinde, yani `isSystemUser`'da.
  - Ama şüphelilerin yaklaşık dörtte biri root kullanıcısından geliyor. Modelin bunları yakalayabilmesi için `userId` dışındaki özniteliklere ihtiyacı var.
  - 8 değerin hepsi eğitim kümesinin tamamında en az 20 satırda görülüyor (Tablo 8). Bir değerin bir CV katmanında nadir sayılıp sayılmadığı, model notebook'unda katman bazında kontrol edilir."""),

    md("""### 3.7 Karşılıklı bilgi (Veri: tekil eğitim verisi)
**Neden?** Tablo ve şekiller öznitelikleri tek tek gösteriyor. Karşılıklı bilgi (mutual information, MI) ise her özniteliğin hedef hakkında ne kadar bilgi taşıdığını tek bir sayıyla özetliyor; böylece öznitelikleri aynı ölçekte sıralayabiliyoruz.

MI, bir özniteliğin değerini bilmenin `sus` hakkındaki belirsizliği ne kadar azalttığını ölçer. 0, öznitelik ile hedefin bağımsız olduğu anlamına gelir. Korelasyondan farklı olarak doğrusal olmayan ilişkileri de yakalar (4. hafta).
- **Birim:** **nat**'tır (doğal logaritma). İkili bir hedef için en yüksek değer hedefin entropisidir: şüpheli oranı %10 iken ≈ 0,325 nat.
- **Hesaplama:** Kategorik ve ikili öznitelikler kesikli kabul edilir ve MI sayım tablosundan hesaplanır. Üç sayısal öznitelik (`argsNum`, `returnValue`, `stackDepth`) için komşuluk tabanlı bir tahmin kullanılır. İki yöntemin değerlerini doğrudan karşılaştırırken dikkatli olmak gerekir.
- **Kapsam:** Burada 14 özniteliğin hepsine bakıyoruz; süreç numaraları ana modele girmiyor ama betimleme için tabloda duruyorlar.
- **`processName`:** Metin olduğu için sayısal koda çevrilir. Bu çevirme yalnızca bu hesap içindir, model kodlaması değildir."""),
    code("""X = train[FEATURES].copy()
X["processName"] = X["processName"].astype("category").cat.codes
discrete = [c in CATEGORICAL_FEATURES + BINARY_FEATURES for c in FEATURES]
mi = pd.Series(mutual_info_classif(X, train.sus, discrete_features=discrete, random_state=42), index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(mi.index, mi.values, color=C_NEG, height=0.6)
ax.set_xlabel("Karşılıklı bilgi (nat)")
ax.set_title("Şekil 5. Özniteliklerin sus ile karşılıklı bilgisi (eğitim kümesi)", loc="left", color=INK)
save(fig, "sekil_05_karsilikli_bilgi.png")
mi.sort_values(ascending=False).round(4).to_frame("MI")"""),
    md("""*Şekil 5. Tek başına en çok bilgi taşıyan öznitelikler `parentProcessId`, `processName` ve `userId`; `returnSign`, `isOSProcess` ve `isOSParent` neredeyse hiç bilgi taşımıyor.*

- **Gözlem:** İlk sıralar `parentProcessId` (0,268), `processName` (0,236), `userId` (0,198), `isSystemUser` (0,198) ve `processId` (0,165). `returnValue` 0,059. `argsNum` ve `stackDepth` ≈ 0,01; `returnSign`, `isOSProcess` ve `isOSParent` ≈ 0.
- **Yorum:**
  - `userId` ile `isSystemUser` neredeyse aynı değeri alıyor. Yani `userId`'nin taşıdığı bilginin neredeyse tamamı 1000 eşiğinde; bu da §3.6'daki etiketleme kuralı bulgusuyla uyumlu.
  - `parentProcessId` (257 farklı değer) ve `processId` (592 farklı değer) çok sayıda değeri olan kimlik sütunları. Kesikli MI tahmini bu tür sütunlarda bilgiyi olduğundan fazla gösterebilir, çünkü birçok değer yalnızca birkaç satırda ve tek bir sınıfta görülür. Bu yüksek değerler, yeni olaylara genellenecek bir örüntüden çok bu eğitim kümesindeki numaraları yansıtıyor olabilir.
- **MI ne söylemez?** MI her özniteliği **tek başına** değerlendirir. İki öznitelik aynı bilgiyi taşıyorsa (`userId` ve `isSystemUser` gibi) ikisi de yüksek görünür, ama birlikte kullanıldıklarında bilgi toplanmaz. MI nedensellik göstermez ve bir modelin başarısını tek başına öngörmez.
- **Projeye etkisi:**
  - Bu sıralama öznitelik seçimi için kullanılmıyor. Ana model 12 öznitelik kullanıyor; süreç numaraları anlamları yüzünden çıkarıldı (§2.5), MI değerleri yüzünden değil. Seçim yapılsaydı, 4. haftadaki kural gereği her CV katmanında `Pipeline` içinde yapılması gerekirdi.
  - Model aşamasında bu sıralamayı permütasyon önemiyle karşılaştıracağız. 11. hafta laboratuvarı da raporda safsızlık tabanlı önem yerine permütasyon önemini öneriyor."""),

    md("""### 3.8 Kategorik sütunların kardinalitesi ve ortak nadir eşiği (Veri: tekil eğitim verisi, etiket kullanılmıyor)
**Neden?** **Kardinalite**, bir sütundaki farklı değer sayısıdır. 3 değerli bir sütun ile 592 değerli bir sütun aynı şekilde kodlanamaz. Kodlamanın kendisi modele özel ve model notebook'larında yapılıyor; ama ekip **nadir kategori eşiğini ortak** tutuyor: bir değer, CV katmanının eğitim kısmında 20'den az geçiyorsa nadir sayılır ve diğer nadir değerlerle tek bir koda ya da sütuna toplanır. Eğitimde hiç görülmemiş (bilinmeyen) değerlerin nasıl kodlandığı ise kodlayıcıya göre değişir (aşağıda). Bu tablo ortak eşiğin dayanağı.

**Tablo 8. Kategorik sütunların kardinalitesi (eğitim kümesi, 35.374 satır).** Sütunların anlamı:
- `farkli_deger`: sütundaki farklı değer sayısı.
- `ilkN_kapsama_%`: en sık N değerin satırların yüzde kaçını kapsadığı.
- `en_az_N_kayitli`: en az N satırda görülen değer sayısı. Bunlar kodlamada ayrı kategori olarak kalabilecek değerler.
- `katman0_val_gorulmemis_%`: örnek olarak 0. katmanın doğrulama satırlarında, aynı katmanın eğitim kısmında hiç görülmemiş değerlerin oranı."""),
    code("""folds = list(cv_folds(train))
card_rows = []
tr0, va0 = folds[0]
for c in CATEGORICAL_FEATURES:   # süreç numaraları da betimleme için tabloda (etiket kullanılmıyor)
    vc = train[c].value_counts()
    r = {"sutun": c, "farkli_deger": len(vc)}
    for n in (10, 20, 50):
        r[f"ilk{n}_kapsama_%"] = round(100 * vc.head(n).sum() / len(train), 1)
    for mn in (20, 50, 100):
        r[f"en_az_{mn}_kayitli"] = int((vc >= mn).sum())
    r["katman0_val_gorulmemis_%"] = round(100 * (~train[c].iloc[va0].isin(set(train[c].iloc[tr0]))).mean(), 1)
    card_rows.append(r)
cardinality = pd.DataFrame(card_rows).set_index("sutun")
print("Ortak nadir kategori eşiği (MIN_FREQUENCY):", MIN_FREQUENCY)
cardinality"""),
    md("""**Ne bulduk?**
- **Az değerli sütunlar:** `userId` (8), `mountNamespace` (6) ve `returnSign` (3) az değerli; değerlerinin hepsi en az 20 satırda görülüyor.
- **`eventId`:** 45 değerli; 29'u en az 20 satırda görülüyor ve ilk 20 değer satırların %97,4'ünü kapsıyor.
- **`processName`:** 227 değerli ama yalnızca 54'ü en az 20 satırda görülüyor; uzun bir seyrek değerler kuyruğu var. Yine de ilk 20 değer satırların %93,7'sini kapsıyor.
- **Süreç numaraları:** `processId` 592 değerli ve en sık 50 değer satırların yalnızca %28,5'ini kapsıyor; `parentProcessId` 257 değerli. Ana modele girmiyorlar (§2.5).
- **Görülmemiş değerler:** Doğrulama satırlarında eğitimde hiç görülmemiş değer oranı düşük: `processName` için %0,4.

**Karar (02.12.2026; ekip tarafından ortak eşik olarak korundu): nadir kategori eşiği en az 20 kayıt.** Değerlendirilen seçenekler en az 20 kayıt, en az 50 kayıt ve en sık 20 değerdi.
- **Neden sabit bir "en sık N değer" değil?** Sütunların kuyrukları çok farklı. En sık 20 değer `eventId` için satırların %97,4'ünü kapsıyor; `processName` için ise en az 20 satırda görülen 54 değerden 34'ünü "diğer" grubuna atıyor. Eşik kuralı her sütunda yeterince sık olan değerleri tutuyor.
- **Neden 50 değil de 20?** 50 eşiği `processName` için ayrı kategori sayısını 54'ten 34'e düşürür; daha çok bilgi "diğer" grubunda kaybolur. 20'nin altındaki değerler ise birkaç satırdan ibaret; bunlar için öğrenilecek bir katsayı ya da bölme güvenilir olmaz.
- **Önemli not:** Eşik bir model skoruna bakılarak seçilmedi; kardinalite tablosuna dayanan bir varsayılan olarak seçildi.

**Projeye etkisi:** Model sahipleri kodlamayı kendi `Pipeline`'larında yapacak ve eşiği her CV katmanının yalnızca eğitim kısmından öğrenecek. `src/features.py` içindeki hazır kodlayıcılar bu eşiği kullanıyor ve gerektiğinde kullanılabilir. Nadir ve bilinmeyen değerleri farklı biçimlerde kodluyorlar:

| Kodlayıcı (`src/features.py`) | Nadir değer (eğitim kısmında < 20) | Eğitimde hiç görülmemiş değer |
|---|---|---|
| `make_linear_preprocessor` (LR, one-hot) | O sütunun tek "infrequent" (diğer) sütunu | O katmanda "infrequent" sütunu varsa ona gider; yoksa o sütunun bütün one-hot değerleri 0 olur |
| `make_tree_preprocessor` (DT/RF) | Yalnızca `processName`: tek ortak sıra kodu | `processName`: −1 (nadir koddan ayrı). Diğer kategorik sütunlar (`userId`, `mountNamespace`, `eventId`, `returnSign`) ham değerle geçer; onlara nadir eşiği uygulanmaz |
| `make_hgb_preprocessor` (HGB) | Tek ortak kategori kodu | Eksik değer (NaN); HGB bunu eksik değer kutusuna koyar |

Testleri `tests/test_preprocessing.py` dosyasında."""),

    md("""### 3.9 EDA'nın sınırlılıkları ve model aşamasına notlar
**Sınırlılıklar:**
- **Etiketler.** Etiketler tek bir değerlendiricinin elle verdiği etiketlerdir (makale, dipnot 3) ve harici kullanıcı trafiği tanım gereği şüpheli sayılmıştır (dipnot 4). Etiket hataları ya da etiket tanımından gelen ilişkiler bulguları etkileyebilir.
- **Tek saldırı, tek sunucu.** Şüphelilerin %99'u tek sunucudan geliyor. Bu bölümdeki farklar bu tek saldırının özelliklerini yansıtıyor olabilir; başka sunuculara ve saldırılara genellenip genellenmediğini bilmiyoruz.
- **İki veri, iki ağırlık.** Tekil ve tekrarlı veride oranlar farklı (Tablo 2, §3.4). Her bulgu yalnızca kullanıldığı veri için geçerli.
- **Tek değişkenli bakış.** Bu bölüm öznitelikleri tek tek inceliyor; özniteliklerin birlikte nasıl çalıştığını göstermiyor.
- **Gözlemsel veri.** Buradaki ilişkiler birliktelik ilişkileridir; neden-sonuç ilişkisi göstermez.
- **Önceki tam veri incelemesi.** Hedef etiketli bazı özetler daha önce test grupları dahil görüldü (denetim kaydı). EDA'nın eğitimle sınırlandırılması o incelemeyi geri almıyor.

**Model aşamasına notlar:**
- **Dengesizlik:** Tekil eğitim verisinde şüpheli oranı ≈ %10. Dengesizlik var ama aşırı değil; `class_weight` ve PR-AUC uygun seçimler. PR-AUC'nin "beceri yok" referansı ≈ 0,10.
- **Sunucu kimliği:** `hostName` sunucu kimliği taşıyor (Şekil 1). Ana modele girmez, yalnızca ablation'da kullanılır.
- **Dolaylı kimlik riski:** `userId` ≥ 1000, `tsm` ve `sh` eğitim kümesinde %100 şüpheli (§3.6). Bunlar `hostName` kadar açık olmasa da dolaylı bir "sunucu / saldırı kimliği" ya da etiket tanımı bilgisi taşıyor olabilir. Yüksek skorlar bu yüzden iyimser olabilir; `processName` ablation'ı ve raporun §10.2 bölümü bunu ele almalı.
- **Sayısal öznitelikler:** Sınıflar arasında kayma var ama dağılımlar büyük ölçüde örtüşüyor (Şekil 2). Tekrar ağırlığı bazı bulguları değiştirebiliyor (§3.4).
- **Süreç numaraları:** MI'da üst sıralarda (Şekil 5), ama ana modele girmiyor (§2.5).
- **Kodlama:** Kimlik sütunlarının çok sayıda değeri olması kodlama kararını doğrudan etkiliyor (Tablo 8); kodlama model notebook'larında.
- **Aynı girdi iki tarafta:** Model 12 sütun gördüğü için CV doğrulama satırlarının ≈ %91'inin birebir aynı girdisi eğitimde var (§2.5) ve eğitimde birçok girdi iki etiketle görülüyor (§3.2). CV sonuçları eşi olan / olmayan satırlar için ayrıca verilmeli."""),

    # ------------------------------------------------------------------------------------------ 4 temel model
    md("""## 4. Temel model: DummyClassifier (`strategy="prior"`)
**Neden?** Yönerge her modelin yanında basit bir temel model raporlanmasını istiyor. Temel model "hiçbir şey öğrenmeden ne kadar skor alınır?" sorusunu yanıtlar. Gerçek bir modelin işe yaradığını söyleyebilmek için bu skorları açıkça geçmesi gerekir.

**`prior` stratejisi ne yapar?** Girdilere hiç bakmaz. Her olaya, eğitimdeki şüpheli oranını (≈ 0,10) şüpheli olma skoru olarak verir. 0,5 eşiğinde bu skor her zaman "şüpheli değil" tahminine dönüşür; yani tahminleri çoğunluk sınıfıdır. 9. hafta laboratuvarı da temel modeli bu stratejiyle kuruyor.
- **Neden `prior`?** Ekip kararı (12.12.2026). Önceki sürümde `most_frequent` kullanılmıştı. İkisi de her olaya aynı skoru verdiği için PR-AUC, F1, recall, precision ve accuracy aynı çıkar.
- **Fark nerede?** `prior` olasılık olarak sınıf oranını verdiği için, ileride kalibrasyon ya da log loss gibi olasılık ölçütlerine bakılırsa daha anlamlı bir referanstır.

**Metrikler (şüpheli sınıf için).** Bir olayı şüpheli diye işaretleyip haklı çıkmaya "doğru pozitif" diyoruz.
- **Recall (duyarlılık)** = yakalanan şüpheli / bütün şüpheliler. "Şüphelilerin ne kadarını yakaladık?"
- **Precision (kesinlik)** = doğru işaretlenen şüpheli / şüpheli diye işaretlenen bütün olaylar. "Alarm verdiğimiz olayların ne kadarı gerçekten şüpheli?"
- **F1** = precision ile recall'un harmonik ortalaması. İkisinden biri düşükse F1 de düşük çıkar.
- **Accuracy (doğruluk)** = doğru tahmin / bütün tahminler. Dengesiz veride yanıltıcıdır.
- **PR-AUC:** Precision–recall eğrisinin özeti; eşik seçmeden skorların sıralamasını değerlendirir. Kodda `average_precision_score` ile hesaplanıyor. Bu hesap teknik olarak **Average Precision (AP)**: recall'daki her artışı o noktadaki precision ile çarpıp toplar. Raporda "PR-AUC" dediğimiz değer bu AP'dir; 9. hafta laboratuvarı da aynı adlandırmayı kullanıyor. "Beceri yok" referansı, değerlendirilen verinin pozitif oranıdır.

**Beklenen sonuç:**
- Model hiç pozitif tahmin etmediği için doğru pozitif sayısı 0. Bu yüzden recall ve F1 0 çıkar. Precision aslında tanımsızdır (0 / 0); kod bu durumda 0 yazıyor.
- Accuracy yaklaşık %90 çıkar, çünkü olayların %90'ı zaten şüpheli değil.
- Her olaya aynı skor verildiği için PR-AUC pozitif orana eşit çıkar.

Eşik olarak 0,5 kullanılır. OOF (out-of-fold: her satırın, eğitimine katılmadığı katmandaki modelden aldığı) tahminlerden eşik seçimi gerçek modellerde yapılacak. Final test kümesi kullanılmıyor."""),
    code("""from sklearn.dummy import DummyClassifier
X, y = model_inputs(train), train.sus.to_numpy()   # ana model girdileri: MODEL_FEATURES (12 sütun)
fold_metrics, fold_info = [], []
for k, (tr_idx, va_idx) in enumerate(folds):
    model = DummyClassifier(strategy="prior").fit(X.iloc[tr_idx], y[tr_idx])
    score = model.predict_proba(X.iloc[va_idx])[:, 1]
    fold_metrics.append(compute_metrics(y[va_idx], score))
    fold_info.append({"katman": k, "val_satir": len(va_idx), "val_pozitif_orani": y[va_idx].mean()})
per_fold = pd.concat([pd.DataFrame(fold_info), pd.DataFrame(fold_metrics)], axis=1).set_index("katman")
baseline_summary = summarize_folds(fold_metrics)
print("Tablo 9. Katman bazında temel model skorları"); display(per_fold.round(4))
print("Tablo 10. Ortalama ± standart sapma (5 katman)"); display(baseline_summary.round(5))"""),
    code("""out_dir = ROOT / "results" / "cv"; out_dir.mkdir(parents=True, exist_ok=True)
record = {
    "model": "DummyClassifier(strategy='prior')",
    "data": "main (deduplicated) — training set only, shared group folds",
    "threshold": 0.5,
    "per_fold": per_fold.reset_index().to_dict(orient="records"),
    "mean": baseline_summary["mean"].to_dict(),
    "std": baseline_summary["std"].to_dict(),
}
(out_dir / "baseline_dummy.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print("kaydedildi: results/cv/baseline_dummy.json")"""),
    md("""**Ne bulduk?** 5 katmanın ortalaması ± standart sapması (Tablo 10):
- PR-AUC (AP): 0,09996 ± 0,00005. Her katmanda doğrulama kümesinin pozitif oranına eşit.
- Accuracy: 0,90004 ± 0,00005.
- F1, recall ve precision: her katmanda 0.

Standart sapmanın bu kadar küçük olması, tabakalı katmanların pozitif oranlarının neredeyse aynı olmasından kaynaklanıyor (her katmanda yaklaşık 7.075 satırın 707–708'i şüpheli).

**Projeye etkisi:**
- %90 accuracy, hiçbir şüpheliyi yakalamayan bir modelden geliyor. Bu yüzden accuracy bu projede başarı ölçütü değil.
- Gerçek bir modelin PR-AUC değeri 0,5 ile değil, **0,10** ile karşılaştırılmalı.
- Bu sonuçlar karşılaştırma tablosunun referans satırı olacak ve `results/cv/baseline_dummy.json` dosyasında saklanıyor.
- Başarı ölçütü (önerideki §3.6) sabit kalıyor: PR-AUC temel modelin açıkça üzerinde olmalı ve şüpheli sınıfta F1 ≥ 0,80 olmalı."""),

    # ------------------------------------------------------------------------------------------ 5 günlük, 6 özet
    md("""## 5. Hazırlık günlüğü
**Neden?** 3. haftadaki "preparation log" örneğini izleyerek her işlemi, gerekçesini ve veriden ne öğrendiğini tek tabloda topluyoruz. İşlemleri ikiye ayırıyoruz:
- **Sabit kurallar** hiçbir satırdan istatistik öğrenmez; ayrımdan önce yapılabilir.
- **Veriden öğrenilen adımlar** her CV katmanında yalnızca o katmanın eğitim kısmından öğrenilir ve `Pipeline` içinde uygulanır.

**A. Sabit kurallar ve veri tanımı kararları (bu notebook)**

| Sütun / işlem | Uygulanan işlem | Gerekçe | Eğitimden öğrenilen bilgi | Kullanım |
|---|---|---|---|---|
| Üç CSV dosyası | Birleştirildi; `source_file` ve `source_row` eklendi | Training dosyasında yalnızca 1.269 şüpheli (%0,17), validation dosyasında 786 (%0,42); hiçbiri `evil` değil. Şüphelilerin ≈ %98,8'i testing dosyasında. Orijinal ayrımla model az sayıda şüpheli örnek görür, testteki saldırıdan hiç örnek görmezdi | Yok | Bütün sonraki adımlar |
| `args`, `threadId` | Okunmadı (yalnızca sözlük ve tekrar kontrolünde) | Yapılandırılmamış metin / rastgele kimlik (öneri) | Yok | Kullanılmaz |
| `evil` | Model girdisinden çıkarıldı | `evil = 1` ⇒ `sus = 1`: hedef sızıntısı | Yok | Yalnızca betimleme (`n_evil`) |
| `eventName` | Model girdisinden çıkarıldı | `eventId` ile birebir | Yok | Okunabilirlik |
| `hostName`, `timestamp` | Ana model girdisinden çıkarıldı | Sunucu kimliği taşıyor; şüpheliler tek sunucuda yoğun | Yok | Yalnızca ablation (tasarım açık) |
| `processId`, `parentProcessId` | Ana model girdisinden çıkarıldı (12.12.2026) | 0, 1, 2 dışındaki numaralar süreç açılırken veriliyor; olayın değil oturumun etiketi (§2.5) | Yok | Türetme kaynağı; yalnızca ablation |
| `stackAddresses` → `stackDepth` | Liste ayrıştırılıp uzunluğu alındı; `[]` = 0 | Adresler yorumlanamıyor; virgül saymak `[]` için hatalı | Yok (satır bazlı) | Model girdisi |
| `returnValue` → `returnSign` | İşaret: −1 / 0 / 1 | Makale Ek A; işaret ortak anlam taşıyor | Yok (satır bazlı) | Model girdisi |
| `processId`, `parentProcessId` → `isOSProcess`, `isOSParent` | Değer ∈ {0, 1, 2} ise 1 | Makale Ek A; diğer numaralar süreç açılırken veriliyor | Yok (satır bazlı) | Model girdisi |
| `userId` → `isSystemUser` | `userId` < 1000 ise 1 | Makale Ek A; işletim sistemi / oturum kullanıcısı ayrımı | Yok (satır bazlı) | Model girdisi |
| `mountNamespace` → `isDefaultMount` | Değer = 4026531840 ise 1 | Makale Ek A | Yok (satır bazlı) | Model girdisi |
| Tekilleştirme | Her (14 öznitelik, `sus`) birleşimi bir satır; tekrar sayısı `n_events`'te | Çok sık tekrarlanan girdilerin ağırlığını kaldırmak; çelişen etiketlerde keyfi seçim yapmamak | Öğrenen bir adım değil; ama **tüm veride ve etiket kullanılarak** yapıldı (denetim kaydı) | Ana veri (44.217 satır) |
| Ayrım ve CV katmanları | `feature_group` bazında `StratifiedGroupKFold`; ilk katman final test, eğitimde 5 CV katmanı; dosyadan okunur ve doğrulanır | Aynı 14 öznitelik birleşiminin eğitim ile değerlendirme tarafına birlikte düşmesini engellemek (12 sütunluk model girdisi için bu güvence yok, §2.5); sınıf oranını korumak; bütün modellerde aynı katmanları kullanmak | Öğrenen bir adım değil; tüm veri incelemesinden sonra tasarlandı (denetim kaydı) | `results/group_splits.parquet` |

**B. Veriden öğrenilen adımlar (model notebook'larında, `Pipeline` içinde)**

| İşlem | Nerede | Ortak kural | Eğitimden öğrenilen bilgi |
|---|---|---|---|
| Kategorik kodlama (one-hot, sıra kodu ya da HGB'nin kategorik bölmesi) | Her model sahibinin notebook'u; DT'de one-hot ile sıra kodu karşılaştırılacak (yalnızca CV) | Nadir kategori eşiği en az 20 kayıt; eğitimde görülmemiş değerlerin kodlanışı kodlayıcıya göre değişir (§3.8) | Kategori listesi, hangi kategorilerin sık olduğu |
| Ölçekleme ve dönüşümler (ör. log) | İlgili model notebook'u (özellikle LR) | Her katmanda yalnızca eğitim kısmından | Ortalama, standart sapma vb. |
| Sınıf dengesizliği | Bütün modeller | `class_weight` (planlandı) | `"balanced"` seçilirse sınıf oranları |
| Karar eşiği | Bütün modeller | OOF tahminlerinden seçilir, final testte değiştirilmez | Eğitim katmanlarının OOF skorları |

Bu tablo, model notebook'ları ilerledikçe güncellenecek."""),
    md("""## 6. Özet ve sonraki notebook'lar için kurallar
**Bu notebook'un ürettikleri:**
- `data/processed/main.parquet` ve `full.parquet` (depoya girmez; bu notebook yeniden üretir)
- `results/data_audit.json`, `results/label_conflicts.json`, `results/cv/baseline_dummy.json`
- `reports/figures/sekil_01` … `sekil_05`

**Ana sayılar:**
- Ham veri: 1.141.078 kayıt, %15,21 şüpheli.
- Ana veri: 44.217 satır (14 öznitelik + `sus`); modelin gördüğü 12 sütunda 5.077 farklı girdi.
- Eğitim kümesi: 35.374 satır, %10,00 şüpheli.
- Final test kümesi: 8.843 satır (yalnızca satır sayısı). Eğitimde 5 CV katmanı.
- Temel model CV PR-AUC: 0,09996 ± 0,00005.

**Model notebook'ları için kurallar:**
1. **Veri ve katmanlar:** Veri `load_main()` ile, katmanlar `attach_splits()` ile okunur. Katman dosyası değiştirilmez.
2. **Girdiler:** Ana model girdileri `model_inputs()` ile alınır (12 sütun ya da belgelenmiş bir alt küme). Ek denemeler yalnızca `ablation_inputs()` ile ve yalnızca CV içinde yapılır.
3. **CV:** `cv_folds()` kullanılır; ön işleme `Pipeline` içinde yapılır ve her katmanda yalnızca eğitim kısmından öğrenilir.
4. **Final test:** Model notebook'larında kullanılmaz. Final test, `reports/final_test_protokolu.md` dosyasındaki sabitlemeler tamamlandıktan sonra karşılaştırma notebook'unda bir kez çalıştırılır."""),
    code("""print(f"Çalışma süresi: {time.time() - T0:.0f} sn")"""),
]

if __name__ == "__main__":
    import sys
    (sync_markdown if "--md-only" in sys.argv[1:] else write)("1", shared)
