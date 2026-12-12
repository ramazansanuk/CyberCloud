"""Ortak notebook'ları (1 veri hazırlığı, 2 EDA, 3 temel model) üretir.

    python scripts/build_notebooks.py 2 3          # seçilen notebook'ları yeniden yazar (çıktısız; sonra çalıştırın)
    python scripts/build_notebooks.py --md-only 1  # yalnızca metin hücrelerini günceller, kod ve çıktıları korur
Argümansız çalıştırılırsa üç notebook da yeniden yazılır.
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


# ---------------------------------------------------------------- 1: veri hazırlığı
prep = [
    md("""# 1 · Veri hazırlığı
**CyberCloud · FET445 Veri Madenciliği** — Ramazan Sanuk (21040301028)

**Araştırma sorusu.** Bulut sunucularından toplanan çekirdek düzeyindeki süreç kayıtlarında, bir olayın şüpheli olup olmadığını olayın kendi öznitelikleriyle tahmin edebilir miyiz?

**Bir satır neyi temsil ediyor?** Her satır, bir honeypot sunucusunda çekirdek düzeyinde kaydedilmiş **tek bir olay kaydıdır**. Olayın türü `eventName` sütununda yazar (örneğin `openat`, `close`, `socket`, `clone`); olayı üreten süreç ise `processName` sütununda. Hedef sütun `sus`: 1 = şüpheli (pozitif sınıf), 0 = değil.

Bu notebook modeli eğitmeden önce veriyi hazırlıyor. Sırasıyla şu soruları yanıtlıyor:
1. İndirdiğimiz dosyalar makaledeki sayılarla aynı mı? (§1.1)
2. Veride eksik değer, tekrar ya da hedefi sızdıran bir sütun var mı? (§1.2)
3. Öneride tanımlanan 6 öznitelik nasıl türetiliyor? (§1.3)
4. Model açısından birbirinin aynısı olan satırlarla ne yapıyoruz? (§1.4)
5. Eğitim, test ve çapraz doğrulama (CV) kümeleri nasıl ayrılıyor? (§1.6)

Bu notebook model eğitmez; final test kümesinde tahmin ya da skor üretmez. Ham CSV dosyaları değiştirilmez.

**Tam veri incelemesi (açıklama).** §1.1–§1.5 bölümleri ayrımdan **önce**, test kümesine düşecek satırlar da dahil olmak üzere **tüm veride** çalışıyor ve hedef etiketinin özetlerini gösteriyor: `sus` sayıları, oranlar ve çelişkili gruplar.
Tekilleştirme politikası, çelişkili grupların ele alınışı ve grup bazlı ayrım kararları bu özetler görüldükten sonra alındı. Bu bir yöntemsel sınırlılıktır: bu kararların test bilgisinden hiç etkilenmediğini kesin olarak gösteremeyiz.
§1.6 ise ayrımın doğruluğunu kontrol etmek için test kümesinin boyutunu, şüpheli sayısını ve grup ayrılığını gösteriyor. Ayrıntılar: `reports/test_bagimsizligi_denetimi.md`."""),
    md("""## 1.0 Veriyi tanıyalım

**Orijinal üç dosya ve bizim final test kümemiz farklı şeylerdir.** Veri setinin yazarları kayıtları üç dosyaya ayırmış: `training`, `validation` ve `testing`.
Biz bu üç dosyayı birleştirip kendi ayrımımızı yapıyoruz (§1.6). Bu notebook'ta ve sonrakilerde:
- **"testing dosyası"**, yazarların `labelled_testing_data.csv` dosyasıdır. Kayıtların hangi dosyadan geldiği `source_file` sütununda tutulur.
- **"final test kümesi"**, bizim ayırdığımız %20'lik kümedir (`set == "test"`). Yalnızca seçilen modelin son değerlendirmesinde, bir kez kullanılacak.

**Veri sözlüğü.** Bütün sütunların anlamı, türü, ölçüm düzeyi, geçerli değerleri ve projedeki rolü [`data_dictionary.md`](../data_dictionary.md) dosyasında.
Sözlükteki aralık ve örnekler yalnızca eğitim gruplarından hesaplandı. Aşağıdaki özet, kalite kontrollerine geçmeden önce hangi sütunun ne işe yaradığını gösteriyor.

| Sütun | Kısa anlam | Tür · ölçüm düzeyi | Projedeki rolü |
|---|---|---|---|
| `timestamp` | Sistem açılışından beri geçen saniye | zaman · oran | yalnızca ablation |
| `processId` | Süreç numarası | kategorik · nominal (kimlik) | girdi (LR hariç); `isOSProcess` kaynağı |
| `threadId` | İş parçacığı numarası | kategorik · nominal (kimlik) | kullanılmaz |
| `parentProcessId` | Üst süreç numarası | kategorik · nominal (kimlik) | girdi (LR hariç); `isOSParent` kaynağı |
| `userId` | Kullanıcı kimliği | kategorik · nominal (kimlik) | girdi; `isSystemUser` kaynağı |
| `mountNamespace` | Bağlama alanı kimliği | kategorik · nominal (kimlik) | girdi; `isDefaultMount` kaynağı |
| `processName` | Komut adı | kategorik · nominal (metin) | girdi; ablation'da çıkarılarak denenir |
| `hostName` | Sunucu adı | kategorik · nominal | yalnızca ablation |
| `eventId` | Olay kimliği | kategorik · nominal (kod) | girdi |
| `eventName` | Olay adı (`eventId` ile birebir) | kategorik · nominal (metin) | okunabilirlik |
| `stackAddresses` | Bellek adresleri listesi | metin (liste) | yalnızca `stackDepth` kaynağı |
| `argsNum` | Argüman sayısı | sayısal · kesikli sayım | girdi |
| `returnValue` | Dönüş değeri (çıkış durumu) | sayısal · kesikli | girdi; `returnSign` kaynağı |
| `args` | Argüman listesi | metin | kullanılmaz |
| `sus` | Şüpheli etiketi | ikili | **hedef** |
| `evil` | Kötü amaçlı etiketi | ikili | **sızıntı**: asla girdi olmaz |
| `stackDepth` | Stack listesinin uzunluğu | sayısal · kesikli sayım | girdi (türetilmiş) |
| `returnSign` | `returnValue` işareti (−1/0/1) | kategorik · nominal | girdi (türetilmiş) |
| `isOSProcess`, `isOSParent` | Süreç / üst süreç numarası 0, 1 ya da 2 mi? | ikili | girdi (türetilmiş) |
| `isSystemUser` | `userId` < 1000 mü? | ikili | girdi (türetilmiş) |
| `isDefaultMount` | `mountNamespace` = 4026531840 mı? | ikili | girdi (türetilmiş) |

**Kimlik sütunları hakkında.** `processId`, `userId`, `eventId` ve `mountNamespace` tamsayı olarak saklanıyor ama birer etikettir. 381 numaralı süreç 190 numaralı süreçten "büyük" değildir; bu sütunların ortalaması da anlamsızdır.
Bu ayrım, notebook 3'teki kodlama kararının temelidir."""),
    code(SETUP + """
from src.features import FEATURES, RAW_FEATURES, DERIVED_FEATURES, META_COLUMNS, TARGET
from src.data import load_raw, build_full, build_main, audit, RAW_DIR, PROCESSED_DIR, RAW_COLUMNS, RAW_FILES
from src.evaluate import load_verified_splits, attach_splits, check_no_group_leakage, SPLITS_PATH"""),

    md("""## 1.1 Ham verinin yüklenmesi ve doğrulanması
**Neyi kontrol ediyoruz?** İndirdiğimiz dosyaların kayıt, sunucu adı, `sus` ve `evil` sayılarını makaledeki tabloyla karşılaştırıyoruz.
**Neden?** Yanlış ya da eksik indirilmiş bir dosya sonraki bütün sonuçları bozar. Sayılar eşleşmezse `assert` satırı notebook'u durdurur.

Üç dosya birleştirilir ve her satıra hangi dosyadan geldiğini gösteren `source_file` sütunu eklenir.
**Neden birleştiriyoruz?** Yazarlar veriyi gözetimsiz anomali tespiti için ayırmış: eğitim ve doğrulama dosyalarında saldırı yok, şüpheli olayların neredeyse tamamı testing dosyasında.
Orijinal ayrımla gözetimli bir model eğitseydik, model eğitimde neredeyse hiç şüpheli örnek görmeyecekti.

`args` (yapılandırılmamış metin) ve `threadId` (rastgele kimlik) projede kullanılmadığı için okunmaz."""),
    code("""raw = load_raw()
EXPECTED = {"training": (763_144, 8, 1_269, 0), "validation": (188_967, 4, 786, 0), "testing": (188_967, 1, 171_459, 158_432)}
file_table = raw.groupby("source_file", observed=True).agg(
    kayit=("sus", "size"), sunucu=("hostName", "nunique"), sus_1=("sus", "sum"), evil_1=("evil", "sum"))
file_table["sus_orani_%"] = (100 * file_table["sus_1"] / file_table["kayit"]).round(2)
file_table["makaleyle_eslesiyor"] = [tuple(file_table.loc[f, ["kayit", "sunucu", "sus_1", "evil_1"]]) == EXPECTED[f] for f in file_table.index]
assert file_table["makaleyle_eslesiyor"].all()
print(f"Toplam: {len(raw):,} kayıt, {raw.hostName.nunique()} sunucu, sus oranı %{100*raw.sus.mean():.2f}")
file_table"""),

    md("""**Ne çıktı?** Üç dosyanın bütün sayıları makaleyle eşleşiyor. Toplam 1.141.078 kayıt var ve bunların %15,21'i şüpheli.
- Testing dosyasında kayıtların %90,73'ü şüpheli. Training dosyasında bu oran %0,17, validation dosyasında %0,42.
- Bütün şüpheli kayıtların yaklaşık %98,8'i (171.459 / 173.514) testing dosyasında. `evil = 1` olan kayıtların hepsi de bu dosyada.

**Tablodaki "sunucu" sütunu** farklı `hostName` değeri sayısını gösteriyor. Birleşik veride **12 farklı `hostName` değeri** var, çünkü `ubuntu` adı hem training hem validation dosyasında geçiyor.
Aynı adın iki dosyada bulunması, bu kayıtların aynı fiziksel ya da sanal sunucudan geldiğini kanıtlamaz. Bu yüzden makaledeki 13 sunucu sayısıyla bir çelişki olarak yorumlanmamalı.

**Bunun anlamı ve birleştirmenin sınırlılığı.** Testing dosyası, saldırıya uğramış **tek bir sunucudan** geliyor. Birleştirme modelin şüpheli örnek görmesini sağlıyor; ama şüpheli olaylar büyük ölçüde tek bir sunucuya ve tek bir saldırıya ait kalıyor.
Model "şüpheli olay nedir?" yerine "bu olay o sunucudan mı geliyor?" sorusunu öğrenebilir. Bu yüzden `hostName` ve `timestamp` ana modele girmiyor; bu risk raporun sınırlılıklar bölümünde de ele alınacak."""),
    md("""## 1.2 Veri kalitesi
**Neyi kontrol ediyoruz, neden?**
- **Eksik ve boş hücreler:** Eksik değer varsa doldurma (atama) stratejisi seçmemiz gerekir.
- **Birebir yinelenen satırlar:** Aynı satır hem eğitim hem test kümesine düşerse test skoru iyimser olur.
- **`eventId`–`eventName` eşleşmesi:** İki sütun aynı bilgiyi taşıyorsa yalnızca biri modele girmeli.
- **`evil`–`sus` ilişkisi:** Hedefi açığa vuran bir sütun modele girerse skor yapay olarak yükselir (hedef sızıntısı).

Birebir tekrar kontrolü **16 ham sütunun hepsiyle** yapılmalı. Bu yüzden bu kontrol için dosyalar bir kez de tüm sütunlarla okunur."""),
    code("""raw_cols = [c for c in raw.columns if c not in ("source_file", "source_row")]
missing = raw[raw_cols].isna().sum()
blank = {c: int(raw[c].str.fullmatch(r"\\s*").fillna(False).sum()) for c in raw_cols if raw[c].dtype == "string"}

# 16 sütunun tamamıyla birebir tekrar (args ve threadId dahil)
all16 = pd.concat([pd.read_csv(RAW_DIR / f) for f in RAW_FILES.values()], ignore_index=True)
assert list(all16.columns) == RAW_COLUMNS
dup_all16 = int(all16.duplicated().sum())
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
quality.to_frame()"""),
    md("""**Ne çıktı ve bunun anlamı ne?**
- Eksik ya da boş hücre yok. Bu yüzden eksik değer ataması gerekmiyor (rapor §6.2).
- 16 sütunun hepsine bakınca birebir tekrar yok: iki kayıt en az bir sütunda farklı. Kullanmadığımız `args` ve `threadId` çıkarılınca yalnızca bir çift aynı hâle geliyor.
- `evil = 1` olan her kayıt aynı zamanda `sus = 1`. Yani `evil` hedefi doğrudan sızdırıyor ve **hiçbir zaman model girdisi olmaz**.
- `eventName` ile `eventId` birebir eşleşiyor. Modele yalnızca `eventId` girer; `eventName` okunabilirlik için tutulur.

**İki tekrar tanımı.** Bütün ham sütunları karşılaştırdığımızda birebir tekrar bulmadık. Ancak modelin kullanacağı 14 özniteliğe baktığımızda çok sayıda tekrar göreceğiz (§1.4).
Bunun nedeni, `timestamp`, `threadId`, `hostName` ve `args` gibi model dışı sütunların satırları birbirinden ayırması. Model bu sütunları görmediği için, ham veride farklı olan iki olay modele aynı girdi olarak gelir.
Bu yüzden iki tekrar tanımını ayrı değerlendiriyoruz."""),

    md("""## 1.3 Türetilmiş öznitelikler
Proje Önerisi'ndeki 6 öznitelik, makalenin Ek A'sındaki eşlemelerle türetiliyor:

| Öznitelik | Tanım | Neden? |
|---|---|---|
| `stackDepth` | `stackAddresses` listesinin uzunluğu | Adreslerin kendisi yorumlanamıyor; listenin uzunluğu basit bir özet. |
| `returnSign` | `returnValue` işareti: −1 hata, 0 başarı, 1 başarı + bilgi | Dönüş değerinin büyüklüğü olaya göre değişiyor; işareti ortak bir anlam taşıyor. |
| `isOSProcess` | `processId` ∈ {0, 1, 2} | Bu numaralar işletim sistemine ayrılmış, diğerleri rastgele veriliyor. |
| `isOSParent` | `parentProcessId` ∈ {0, 1, 2} | Aynı mantık, üst süreç için. |
| `isSystemUser` | `userId` < 1000 | Linux'ta işletim sistemi kullanıcıları 1000'in altında. |
| `isDefaultMount` | `mountNamespace` = 4026531840 | En yaygın bağlama alanı. |

Bu öznitelikler **sabit kurallarla** hesaplanır ve veriden bir şey öğrenmez: her satır yalnızca kendi değerlerine bakar. Bu yüzden ayrımdan önce hesaplanmaları sızıntı yaratmaz (3. hafta: satır bazlı işlemler ayrımdan önce güvenlidir).

`stackDepth` hesabına dikkat: listeyi gerçekten ayrıştırıyoruz. Virgül saymak boş listeyi (`[]`) yanlışlıkla 1 sayar."""),
    code("""full = build_full(raw)
derived_summary = full[DERIVED_FEATURES].describe().T[["min", "max", "mean"]]
derived_summary["farklı_değer"] = full[DERIVED_FEATURES].nunique()
print("Boş stack listesi (stackDepth = 0):", f"{(full.stackDepth == 0).sum():,}")
derived_summary"""),

    md("""**Ne çıktı?** Ham kayıtların yaklaşık %74'ünde (843.018 kayıt) stack listesi boş, yani `stackDepth` = 0. `stackDepth` en fazla 20.
İkili özniteliklerin ortalaması, o özelliğe sahip kayıtların payını gösteriyor: örneğin kayıtların %85,7'si işletim sistemi kullanıcısından (`isSystemUser` = 1) geliyor.
Bu özet tüm veride hesaplandı ama hedef etiketini kullanmıyor."""),
    md("""## 1.4 Tekilleştirme
**Sorun.** Ön bakışta satırların çok büyük kısmının, 14 öznitelik açısından birbirinin aynısı olduğunu görmüştük. Bu tekrarlar iki ayrı soruna yol açar ve her birini ayrı bir adım çözer:
1. **Ağırlık sorunu → tekilleştirme (bu bölüm).** Bazı girdiler ham veride binlerce kez geçiyor. Bu haliyle hem eğitimde hem skorlamada az sayıdaki çok sık girdi baskın olur. Tekilleştirme her farklı girdiyi bir kez sayarak bu ağırlığı kaldırır; kaç kez geçtiği bilgisi `n_events` sütununda saklanır.
2. **Aynı girdinin iki tarafa düşmesi → grup bazlı ayrım (§1.6).** Satır bazlı bir ayrımda aynı girdinin bir kopyası eğitimde, bir kopyası testte bulunabilir. O zaman test skoru yeni olaylara genellemeyi değil, görülmüş girdileri hatırlamayı ölçebilir. 3. haftadaki laboratuvar bunu bir sızıntı kaynağı olarak sayıyor. Tekilleştirme bu sorunu **tek başına çözmez**: etiketi çelişen grupların iki satırı ana veride de aynı öznitelikleri taşır, tam veride ise aynı girdi binlerce satırda tekrarlanır. Bunu önleyen, ayrımın satır değil grup bazında yapılmasıdır.

Tekrarların skoru ne kadar etkilediği henüz ölçülmedi. Ölçümü, §1.6'nın sonunda tanımlanan duyarlılık analizi tasarımıyla yapacağız.

**Aynı görünen satırlar hata değil.** 3. hafta laboratuvarı, kimlik sütunu olmayan bir tabloda aynı görünen satırların farklı kişiler olabileceğini ve otomatik silinmemesi gerektiğini hatırlatıyor.
Bizde de durum böyle: bu satırlar farklı anlarda, farklı iş parçacıklarında ya da farklı sunucularda kaydedilmiş gerçek olaylar. Makale de bu doğal tekrarları gerçek kayıtları yansıttığı için korumuş.
Bu yüzden ham veriyi silmiyoruz. Ana analizde her farklı girdiyi bir kez kullanıyoruz ve kaç kez tekrarlandığını ayrı bir sütunda saklıyoruz.

**Karar (02.12.2026):**
- Ana analiz için 14 model özniteliğine göre tekilleştirme yapılır (aşağıdaki tabloda seçenek b).
- Tekilleştirilmemiş veri duyarlılık analizi için saklanır.
- Aynı özniteliklere sahip olup etiketi farklı olan gruplarda keyfi olarak bir etiket seçilmez. Her (öznitelikler, `sus`) birleşimi ayrı bir satır olarak korunur. Bu yüzden tekilleştirme **etiketi kullanır**.
- Bir birleşimin ham veride kaç kez geçtiği `n_events` sütununda saklanır. Bu sütun model girdisi değildir."""),
    code("""main = build_main(full)
dedup_table = pd.DataFrame({
    "kalan_kayit": [len(raw), len(raw) - dup_all16, len(main)],
    "sus_1": [int(raw.sus.sum()), int(raw.sus.sum()), int(main.sus.sum())],
}, index=["ham veri", "(a) 16 sütunda birebir tekrar silinir", "(b) 14 öznitelik + sus'a göre tekilleştirme (ANA)"])
dedup_table["sus_orani_%"] = (100 * dedup_table.sus_1 / dedup_table.kalan_kayit).round(2)
dedup_table["silinen_%"] = (100 * (1 - dedup_table.kalan_kayit / len(raw))).round(2)
print(f"Farklı öznitelik grubu: {full.feature_group.nunique():,}")
dedup_table"""),
    md("""**Ne çıktı?**
- (a) seçeneği, yani 16 sütunun hepsinde birebir tekrar silmek, hiçbir satırı silmiyor.
- (b) seçeneği kayıtların %96,12'sini birleştiriyor. **Ana veri 44.217 satır**, bunların 4.420'si şüpheli (%10,00).
- Şüpheli oranı %15,21'den %10,00'a düşüyor. Yani şüpheli olaylar, normal olaylara göre daha az sayıda farklı girdinin çok kez tekrarlanmasından oluşuyor.

**44.201 grup ile 44.217 satır neden farklı?** Bir **öznitelik grubu** (`feature_group`), 14 özniteliği aynı olan bütün ham kayıtlardır; veride 44.201 grup var.
Grupların 16'sında ham kayıtların bir kısmı `sus = 0`, bir kısmı `sus = 1` etiketli. Bu 16 grubun her biri ana veride iki satırla temsil ediliyor. Sonuç: 44.201 + 16 = **44.217 satır**."""),
    code("""groups = full.groupby("feature_group").sus.agg(["size", "nunique", "sum"])
conflicts = groups[groups["nunique"] > 1].rename(columns={"size": "ham_kayit", "sum": "ham_sus_1"}).drop(columns="nunique")
print(f"Etiketi çelişen grup: {len(conflicts)} | bu gruplardaki ham kayıt: {conflicts.ham_kayit.sum()} | ana veride bu gruplardan gelen satır: {int(main.label_conflict.sum())}")
conflict_rows = main[main.label_conflict][["feature_group", "eventName", "processName", "returnValue", "stackDepth", "sus", "n_events"]]
conflict_rows.head(10)"""),
    md("""**Etiketi çelişen 16 grup.** Bu gruplarda toplam 60 ham kayıt var. Örneğin `run-parts` sürecinin aynı özniteliklere sahip `stat` olayı, bazı kayıtlarda şüpheli, bazılarında değil olarak etiketlenmiş.
- **Neden iki etiketi de koruyoruz?** Hangisinin "doğru" olduğunu bilmiyoruz. Çoğunluk etiketini ya da ilk satırı seçmek keyfi bir karar olurdu ve veride gerçekten var olan belirsizliği gizlerdi.
- **Bunun anlamı.** Bu 14 öznitelikle hiçbir model bu 32 satırın hepsini doğru sınıflandıramaz, çünkü aynı girdiye iki farklı cevap bekleniyor. 44.217 satırın içinde bu pay çok küçük.
- Grup bazlı ayrım (§1.6) bu iki satırın hep aynı tarafa düşmesini sağlıyor. Böylece aynı girdi bir etiketle eğitimde, öbür etiketle testte yer almıyor."""),
    code("""# Tekrar sayısının dağılımı: bir (öznitelik, sus) birleşimi ham veride kaç kez geçiyor?
freq = main.n_events.describe(percentiles=[.5, .9, .99]).round(1)
top_share = main.n_events.nlargest(100).sum() / main.n_events.sum()
print(f"En sık 100 birleşim, ham kayıtların %{100*top_share:.1f}'ini oluşturuyor.")
freq.to_frame("n_events")"""),

    md("""**Tekrar sayılarının dağılımı (`n_events`).** Ana verideki satırların yarısı ham veride en fazla 2 kez geçiyor (ortanca 2). %99'u en fazla 277 kez geçiyor.
Ama en sık birleşim tek başına 142.401 kez tekrarlanıyor ve en sık 100 birleşim ham kayıtların %20,7'sini oluşturuyor.
**Bunun anlamı.** Ham veri az sayıda çok sık olayın ağırlığı altında. Tekilleştirme bu ağırlığı kaldırıyor. Ayrıca satır bazlı bir ayrımda bu sık olayların binlerce kopyası hem eğitim hem test kümesine düşerdi; bunu önleyen adım grup bazlı ayrım (§1.6).

**İki veri, iki amaç.**
- **Ana veri** (tekilleştirilmiş, 44.217 satır): Modelleme ve değerlendirme bu veride yapılır. Her farklı girdi bir kez yer alır.
- **Tam veri** (tekilleştirilmemiş, 1.141.078 satır): Duyarlılık analizi ve ham sıklığa göre betimlemeler için saklanır. `hostName` ve `timestamp` yalnızca bu veride var."""),
    md("""### Neden önceki ön bakışta 39.060 satır çıkmıştı?
İlk hızlı hesapta `stackDepth`, listedeki virgüller sayılarak hesaplanmıştı (virgül sayısı + 1). Bu formül boş listeyi (`[]`) 1 sayar.
843.018 satırın gerçek derinliği 0 olduğu halde 1 sayıldı ve bu satırlar gerçek derinliği 1 olan satırlarla aynı gruba düştü. Grup sayısı azaldığı için kalan satır sayısı da azaldı. Aşağıdaki hücre, iki hesabı karşılaştırarak bunu yeniden üretiyor.

**Bu yüzden 39.060 sayısı kullanılmıyor.** O sayı hatalı bir öznitelik tanımına dayanıyordu. Doğru tanımla ana veri 44.217 satırdır; raporda yalnızca bu sayı kullanılır."""),
    code("""# Virgül formülü = gerçek derinlik, ancak 0 yerine 1 (boş liste "[]" de 1 sayılır)
alt = full[FEATURES + [TARGET]].assign(stackDepth=full.stackDepth.clip(lower=1)).drop_duplicates()
alt_rows, alt_sus = len(alt), int(alt.sus.sum())
print(f"Virgül formülüyle: {alt_rows:,} satır, sus oranı %{100*alt_sus/alt_rows:.2f}  (önceki ön bakış: 39.060)")
print(f"Doğru stackDepth ile: {len(main):,} satır, sus oranı %{100*main.sus.mean():.2f}")
assert alt_rows == 39_060
del alt"""),

    md("""## 1.5 İşlenmiş verinin kaydedilmesi
| Dosya | İçerik | Ne için? | Depoya girer mi? |
|---|---|---|---|
| `data/processed/main.parquet` | Ana veri: 14 öznitelik, `sus` ve yardımcı sütunlar | Modelleme ve değerlendirme | Hayır (yeniden üretilir) |
| `data/processed/full.parquet` | Tekilleştirilmemiş veri; `hostName`, `timestamp`, `evil` dahil | Duyarlılık analizi, sunucu bazlı EDA | Hayır |
| `results/data_audit.json` | Bu notebook'taki bütün sayılar | Rapordaki sayıların tek kaynağı | Evet |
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

    md("""## 1.6 Grup bütünlüğünü koruyan ayrım ve CV katmanları
**Amaç.** Modeli eğitimde görmediği olaylarla değerlendirmek. Bunun için aynı girdi asla hem eğitim hem değerlendirme tarafında bulunmamalı.

Proje Önerisi'nde tabakalı, satır bazlı bir %80/%20 ayrım öngörülmüştü. Tekilleştirme kararından sonra bu ayrım şu şekilde uyarlanır:
- **Ayrım birimi öznitelik grubudur (`feature_group`), satır değil.** Bir grubun bütün satırları aynı tarafa düşer. Etiketi çelişen 16 grubun iki satırı da, tam verideki bir olayın binlerce tekrarı da hep birlikte hareket eder.
- **Tabakalama** (stratification), her parçada şüpheli oranının yaklaşık aynı kalmasını sağlar. `StratifiedGroupKFold` hem grupları bölmez hem de bu oranı korumaya çalışır.
- Test kümesi `StratifiedGroupKFold(5, shuffle=True, random_state=42)` ile ayrılır: ilk katman test kümesidir (≈ %20). Eğitim kısmında aynı yöntemle 5 CV katmanı üretilir.
- **Çapraz doğrulama** (CV): Eğitim kümesi 5 parçaya (katmana) bölünür. Her turda bir katman doğrulama için ayrılır, model diğer dördüyle eğitilir. Böylece her model 5 skor alır ve bunların ortalaması ile standart sapması raporlanır.
- Katmanlar `results/group_splits.parquet` dosyasına bir kez kaydedilir. **Bütün modeller bu dosyayı kullanır**, böylece karşılaştırma adil olur.
- Test kümesi yalnızca seçilen model için, en sonda, bir kez kullanılır.

**Ayrım okunur, yeniden üretilmez (12.12.2026).** Ortak ayrım 02.12.2026'da bir kez üretildi. Aynı kod, farklı scikit-learn sürümlerinde farklı bir ayrım verebiliyor (1.8 öncesi sürümlerde `shuffle=True` davranışı farklı; denetim kaydı). Bu yüzden aşağıdaki hücre dosyayı **yalnızca okur** ve üç şeyi doğrular:
1. Dosyanın parmak izi (SHA-256) kayıtlı değerle aynı mı?
2. Dosyadaki gruplar, bu notebook'ta üretilen ana verinin gruplarıyla aynı mı?
3. Grup numaraları aynı 14 öznitelik birleşimlerine mi karşılık geliyor (eşleme izi)?

Dosya eksikse ya da bir kontrol başarısız olursa notebook **açık bir hata verir**; yeni ayrım üretmez ve dosyanın üzerine yazmaz. Venv ya da Anaconda fark etmez, ama paket sürümleri `requirements.txt` ile aynı olmalı."""),
    code("""# Ortak ayrımı YENİDEN ÜRETMEZ ve ÜZERİNE YAZMAZ: mevcut dosyayı okur, parmak izini ve grup eşlemesini doğrular.
# Dosya eksikse ya da doğrulama başarısızsa açık hata verir.
splits = load_verified_splits(main)
m = attach_splits(main, splits)
check_no_group_leakage(m)

split_table = m.groupby("set").sus.agg(kayit="size", sus_1="sum", sus_orani="mean")
cv_table = m[m.set == "train"].groupby("cv_fold").sus.agg(kayit="size", sus_1="sum", sus_orani="mean")
print(f"Test oranı: %{100 * (m.set == 'test').mean():.2f}")
display(split_table.round(4)); display(cv_table.round(4))"""),
    md("""**Ne çıktı?** `check_no_group_leakage` hata vermedi: hiçbir grup iki tarafa bölünmemiş.
- Final test kümesi: 8.843 satır (884 şüpheli). Eğitim kümesi: 35.374 satır (3.536 şüpheli). İkisinde de şüpheli oranı ≈ %10.
- CV katmanlarının her biri yaklaşık 7.075 satır ve 707–708 şüpheli içeriyor.

Bu tablo, ayrımın doğru yapıldığını kontrol etmek için test kümesinin boyutunu ve şüpheli sayısını gösteriyor. Test kümesinde başka bir analiz yapılmıyor; denetim kaydında belgelendi.

*Not (12.12.2026):* Yukarıdaki hücrenin kodu bu tarihte "üret ve kaydet" yerine "oku ve doğrula" olarak değiştirildi. Görünen çıktı 02.12.2026'daki ilk çalıştırmadan kalıyor; notebook yeniden çalıştırılmadı. Okunan dosya o çalıştırmada kaydedilen dosyanın aynısı (parmak izi aynı), bu yüzden tablolar değişmez. Notebook bir sonraki tam çalıştırmada bu yolla yeniden üretilecek."""),
    code("""# Aynı katmanlar tam (tekilleştirilmemiş) veriye de uygulanabilir: her ham satır kendi grubunun tarafına düşer.
f = attach_splits(full[["feature_group", "sus"]], splits)
check_no_group_leakage(f)
f.groupby("set").sus.agg(kayit="size", sus_orani="mean").round(4)"""),
    md("""**Not (duyarlılık analizi için).** Ayrım, ana verideki satırlara göre tabakalandığı için tam veride eğitim ve test kümelerinin şüpheli oranı birbirinden farklı çıkıyor: eğitimde %17,82, testte %2,69. Bunun nedeni, bazı grupların ham veride çok sık tekrarlanması: ayrım her grubu bir kez sayar, kaç kez tekrarlandığına bakmaz. Örneğin ham veride 142.401 kez geçen şüpheli birleşim eğitim tarafına düştü (veri sözlüğü, `n_events`).

**Duyarlılık analizi tasarımı.** Ana veri ile tam verinin satır ağırlıkları ve pozitif oranları farklı. Bu yüzden "tekilleştirilmiş veride skor X, tam veride Y" karşılaştırması, farkı tek başına tekrarlara bağlamaya yetmez. Tekilleştirmenin **eğitim** üzerindeki etkisini ölçmek için değerlendirme sabit tutulur, yalnızca eğitim verisi değişir:
1. İki model eğitilir; ikisi de aynı katmanları ve aynı hiperparametreleri kullanır:
   - **A:** tekilleştirilmiş eğitim satırlarıyla
   - **B:** aynı grupların tekilleştirilmemiş eğitim satırlarıyla
2. İki model de **aynı değerlendirme satırlarında ve aynı ağırlıklarla** puanlanır. İki ayrı değerlendirme yapılır:
   - (i) tekilleştirilmiş doğrulama/test satırları, ağırlıksız (her farklı olay bir kez)
   - (ii) aynı satırlar `n_events` ağırlığıyla, yani ham sıklık dağılımı
3. Her tabloda değerlendirme kümesinin pozitif oranı, yani PR-AUC'nin "beceri yok" referansı, birlikte verilir.

A ile B arasındaki fark bu durumda yalnızca eğitim verisinden kaynaklanır. Grup bazlı ayrım, iki tarafta da aynı girdinin eğitim ve değerlendirmeye birlikte düşmesini engeller."""),

    md("""## 1.7 Özet ve model notebook'ları için kurallar
- **Model girdileri yalnızca** `src.features.MODEL_FEATURES` listesindeki 12 sütundur. `model_inputs()` bir izin listesiyle çalışır: `MODEL_FEATURES` dışındaki her sütunu reddeder.
- `FEATURES` (14 sütun) verinin tanımı olarak kalır: tekilleştirme ve grup numaraları bununla üretildi. İki liste arasındaki fark süreç numaraları (`processId`, `parentProcessId`).
- Ablation girdileri yalnızca `ablation_inputs(drop=..., add=...)` ile alınır. `drop` yalnızca `MODEL_FEATURES` içinden olabilir; `add` yalnızca `processId`, `parentProcessId`, `hostName` ya da `timestamp` olabilir.
- CV için `cv_folds()` kullanılır. Bu fonksiyon test satırı içeren, katman değeri 0–4 dışında olan ya da eksik katmanlı girdiyi reddeder. Korumaların testleri `tests/test_guards.py` dosyasında.
- `sus`, `evil`, `feature_group`, `row_id`, `n_*`, `group_size`, `label_conflict`, `eventName`, `hostName`, `timestamp` ve `source_file` **model girdisi değildir.** `processId` ve `parentProcessId` ana model girdisi değildir.
- `hostName` ve `timestamp` yalnızca ablation içindir. Ana veride bu sütunlar yoktur, çünkü bir satır birden fazla sunucudan gelmiş olabilir. Ablation tasarımı ekip kararı bekliyor (CLAUDE.md §5.5).
- Ana verideki şüpheli oranı yaklaşık %10'dur, yani PR-AUC'nin "beceri yok" referansı ≈ 0,10'dur (önerideki 0,15 değil).
- Kategorik kodlama ve ölçekleme model aşamasında `Pipeline` içinde yapılır ve her CV katmanında yalnızca eğitim kısmından öğrenilir. Kodlama kararı ve gerekçesi notebook 3'te.

**Süreç numaraları neden ana modelde yok? (karar 12.12.2026)**
- İşletim sistemi 0, 1 ve 2 dışındaki numaraları süreç açılırken verir. Aynı numara başka bir sunucuda ya da başka bir zamanda bambaşka bir programa ait olabilir. Yani numara olayın bir özelliği değil, o oturumdaki sürecin etiketidir.
- Numaranın anlamlı kısmı (0, 1, 2) `isOSProcess` ve `isOSParent` ile modelde kalıyor.
- Şüpheliler büyük ölçüde tek bir saldırı oturumundan geliyor. Numaralar modele girerse model o oturumun numaralarını ezberleyebilir; skor yükselir ama öğrenilen şey genellenebilir bir örüntü olmaz.
- Numaralı modeller yalnızca ablation olarak denenir ve raporlanır.
- **Bu karar öneriden bir sapma.** Proje Önerisi bu iki sütunu kategorik öznitelik olarak listeliyordu. Karar Ece'nin ön denemesinde doğdu; o ön denemenin eğitim kümesi bugünkü final testin çoğunu içeriyordu (denetim kaydı). Bu yüzden asıl gerekçe yukarıdaki anlam gerekçesidir. Karar şimdi sabitlendi; ortak katmanlardaki yeni skorlara bakılarak geri alınmayacak.

Aşağıdaki hücre bu korumaların çalıştığını gösteriyor: test satırları içeren bir girdi `cv_folds()` tarafından reddediliyor.

*Not (12.12.2026):* Hücrenin kodu bu karar için güncellendi; notebook yeniden çalıştırılmadı. Görünen çıktı 02.12.2026'daki çalıştırmadan kalıyor. O tarihte model girdisi 14 sütundu; şimdi 12 sütun (`MODEL_FEATURES`). Diğer çıktılar (koruma mesajı, veri özeti) değişmez. Karar `tests/test_guards.py` ile denetleniyor."""),
    code("""from src.features import model_inputs, MODEL_FEATURES
from src.evaluate import cv_folds
X_train = model_inputs(m[m.set == "train"])
assert list(X_train.columns) == MODEL_FEATURES and len(list(cv_folds(m[m.set == "train"]))) == 5
try:
    list(cv_folds(m))  # test satırları içeren girdi reddedilmeli
    raise AssertionError("cv_folds test satırlarını kabul etti!")
except ValueError as e:
    print("Beklenen koruma:", e)
print("Model girdisi sütunları:", list(X_train.columns))
print(json.dumps({k: v for k, v in summary.items() if k not in ("files", "feature_columns")}, indent=1, ensure_ascii=False))
print(f"Çalışma süresi: {time.time() - T0:.0f} sn")"""),
    md("""## 1.8 Hazırlık günlüğü
3. haftadaki "preparation log" örneğini izleyerek her işlemi, gerekçesini ve veriden ne öğrendiğini tek tabloda topluyoruz.
İşlemleri ikiye ayırıyoruz:
- **Sabit kurallar** hiçbir satırdan istatistik öğrenmez; ayrımdan önce yapılabilir.
- **Veriden öğrenilen adımlar** her CV katmanında yalnızca o katmanın eğitim kısmından öğrenilir ve `Pipeline` içinde uygulanır.

**A. Sabit kurallar ve veri tanımı kararları (bu notebook)**

| Sütun / işlem | Uygulanan işlem | Gerekçe | Eğitimden öğrenilen bilgi | Kullanım |
|---|---|---|---|---|
| Üç CSV dosyası | Birleştirildi; `source_file` ve `source_row` eklendi | Şüphelilerin ≈ %98,8'i testing dosyasında; orijinal ayrımla model şüpheli örnek görmezdi | Yok | Bütün sonraki adımlar |
| `args`, `threadId` | Okunmadı | Yapılandırılmamış metin / rastgele kimlik (öneri) | Yok | Kullanılmaz |
| `evil` | Model girdisinden çıkarıldı | `evil = 1` ⇒ `sus = 1`: hedef sızıntısı | Yok | Yalnızca betimleme (`n_evil`) |
| `eventName` | Model girdisinden çıkarıldı | `eventId` ile birebir | Yok | Okunabilirlik |
| `hostName`, `timestamp` | Ana model girdisinden çıkarıldı | Sunucu kimliği taşıyor; şüpheliler tek sunucuda yoğun | Yok | Yalnızca ablation (tasarım açık) |
| `processId`, `parentProcessId` | Ana model girdisinden çıkarıldı (12.12.2026) | 0, 1, 2 dışındaki numaralar süreç açılırken veriliyor; olayın değil oturumun etiketi (§1.7) | Yok | Türetme kaynağı; yalnızca ablation |
| `stackAddresses` → `stackDepth` | Liste ayrıştırılıp uzunluğu alındı; `[]` = 0 | Adresler yorumlanamıyor; virgül saymak `[]` için hatalı | Yok (satır bazlı) | Model girdisi |
| `returnValue` → `returnSign` | İşaret: −1 / 0 / 1 | Makale Ek A; işaret ortak anlam taşıyor | Yok (satır bazlı) | Model girdisi |
| `processId`, `parentProcessId` → `isOSProcess`, `isOSParent` | Değer ∈ {0, 1, 2} ise 1 | Makale Ek A; diğer numaralar rastgele | Yok (satır bazlı) | Model girdisi |
| `userId` → `isSystemUser` | `userId` < 1000 ise 1 | Makale Ek A; işletim sistemi / oturum kullanıcısı ayrımı | Yok (satır bazlı) | Model girdisi |
| `mountNamespace` → `isDefaultMount` | Değer = 4026531840 ise 1 | Makale Ek A | Yok (satır bazlı) | Model girdisi |
| Tekilleştirme | Her (14 öznitelik, `sus`) birleşimi bir satır; tekrar sayısı `n_events`'te | Çok sık tekrarlanan girdilerin ağırlığını kaldırmak; çelişen etiketlerde keyfi seçim yapmamak | Öğrenen bir adım değil; ama **tüm veride ve etiket kullanılarak** yapıldı (denetim kaydı) | Ana veri (44.217 satır) |
| Ayrım ve CV katmanları | `feature_group` bazında `StratifiedGroupKFold`; ilk katman final test, eğitimde 5 CV katmanı | Aynı girdinin eğitim ile değerlendirme tarafına birlikte düşmesini engellemek; sınıf oranını korumak; bütün modellerde aynı katmanları kullanmak | Öğrenen bir adım değil; tüm veri incelemesinden sonra tasarlandı (denetim kaydı) | `results/group_splits.parquet` |

**B. Veriden öğrenilen adımlar (notebook 3 ve model notebook'ları, `Pipeline` içinde)**

| Sütun / işlem | Uygulanan işlem | Gerekçe | Eğitimden öğrenilen bilgi | Kullanım |
|---|---|---|---|---|
| `userId`, `mountNamespace`, `eventId`, `returnSign`, `processName` (LR) | One-hot; eğitimde 20'den az geçen ya da hiç görülmemiş değerler tek bir "diğer" sütununa | Kimlik numaraları doğrusal modelde sayı gibi kullanılamaz | Kategori listesi ve hangi kategorilerin sık olduğu | Lojistik regresyon |
| `argsNum`, `returnValue`, `stackDepth` (LR) | `StandardScaler` | Katsayılar ve düzenlileştirme ölçeğe duyarlı | Her sütunun ortalaması ve standart sapması | Lojistik regresyon |
| `processId`, `parentProcessId` | Ana modelde yok (A tablosu). Ablation'da ağaçlara ham değerle girer; LR ön işleyicisi onları atar | Yüzlerce rastgele numara | Yok | Yalnızca ablation |
| `processName` (DT, RF) | Sıra kodu; nadir değerler tek kod, bilinmeyen −1 | Ağaç metin kabul etmiyor; kodların sırası yapay (notebook 3) | Kategori listesi ve kodlar | Karar ağacı, random forest |
| `userId`, `mountNamespace`, `eventId`, `returnSign`, `processName` (HGB) | Kategorik kod; nadir değerler tek kod, bilinmeyen = eksik; kategori sınırı denetimi | HGB'nin kategorik bölmesi sıra varsaymaz | Kategori listesi, kategori sayısı | Gradient boosting |
| Sınıf dengesizliği | `class_weight` (planlandı, model aşaması) | Şüpheli sınıf ≈ %10 | `"balanced"` seçilirse sınıf oranları | Bütün modeller |
| Karar eşiği | OOF tahminlerinden F1'i en büyük yapan eşik (planlandı) | 0,5 eşiği dengesiz veride uygun olmayabilir | Eğitim katmanlarının OOF skorları | Seçilen model |

Bu tablo, model notebook'ları ilerledikçe güncellenecek."""),
]

# ---------------------------------------------------------------- 2: EDA
eda = [
    md("""# 2 · Keşifsel veri analizi (EDA)
**CyberCloud · FET445 Veri Madenciliği** — Ramazan Sanuk (21040301028)

**Bu notebook'un sorusu.** Hangi öznitelikler şüpheli olaylarla ilişkili görünüyor ve bu ilişkiler model aşaması için ne anlama geliyor?
Yapı, 2. haftadaki keşif raporu örneğini izliyor: önce kullanılan veri, sonra tek değişkenli bulgular ve gruplara göre farklar, en sonda sınırlılıklar ve model aşamasına notlar.

Önce `…_FET445_1.ipynb` notebook'unu çalıştırın; bu notebook onun ürettiği parquet ve katman dosyalarını kullanır.

**Kullanılan iki veri.** Bu notebook'ta iki farklı veri var ve her tablo ile şeklin başlığında hangisinin kullanıldığı yazıyor:
- **Tekil eğitim verisi:** Ana verinin eğitim kümesi, 35.374 satır. Her (öznitelikler, `sus`) birleşimi **bir kez** sayılır. Modeller bu veriyle eğitilecek.
- **Tekrarlı eğitim verisi:** Tam verinin, eğitim gruplarına ait bütün ham satırları, 943.954 satır. Her olay ham veride **kaç kez geçtiyse o kadar** sayılır. `hostName` gibi sunucu bilgileri yalnızca bu veride var.

İkisi aynı öznitelik gruplarını kapsıyor; yalnızca satırların ağırlığı farklı. Bu yüzden aynı soru iki veride farklı oranlar verebilir.
Şekillerin içindeki başlıklarda "tam veri, eğitim grupları" tekrarlı eğitim verisini, "ana veri, eğitim kümesi" tekil eğitim verisini gösteriyor.

**Sızıntıya karşı kural (03.12.2026 güncellemesi):** Bu notebook'taki **hedef etiketli bütün analizler yalnızca eğitim gruplarında** yapılıyor. Final test gruplarının satırları yüklendikten hemen sonra ayıklanıyor ve hiçbir analize girmiyor.

Önceki sürümde Şekil 1 ve sınıf oranı tablosu tam veride, yani test grupları dahil hesaplanmıştı. Bu tam veri incelemesi `reports/test_bagimsizligi_denetimi.md` dosyasında belgelendi. EDA'yı sonradan eğitimle sınırlamak, o önceki incelemeyi geri almıyor; yalnızca bundan sonraki analizleri koruyor.

**Okuma kılavuzu.** Bulguları üç düzeyde yazıyoruz:
- **Gözlem:** Tabloda ya da şekilde doğrudan görülen sayı.
- **Yorum:** Gözlemin model aşaması için olası anlamı.
- **Sınanmamış açıklama:** Akla yatkın ama bu projede doğrulanmamış bir neden.

Şekiller `reports/figures/` klasörüne numaralı olarak kaydedilir."""),
    code(SETUP + """
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif
from src.data import load_main, load_full
from src.evaluate import attach_splits
from src.features import FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES, NUMERIC_FEATURES

FIG_DIR = ROOT / "reports" / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
C_NEG, C_POS, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0"
plt.rcParams.update({"figure.dpi": 110, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "font.size": 10})
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight"); plt.show()

main = attach_splits(load_main())
train = main[main.set == "train"].copy()
full_train = attach_splits(load_full())
full_train = full_train[full_train.set == "train"].copy()   # tam verinin yalnızca eğitim gruplarına ait satırları
del main                                                    # test grupları bundan sonra bellekte bile tutulmuyor
assert (train.set == "train").all() and (full_train.set == "train").all()
print(f"Ana veri eğitim kümesi: {len(train):,} | tam veri, eğitim grupları: {len(full_train):,}")"""),

    md("""## 2.1 Şüpheli olaylar hangi sunucularda? (Veri: tekrarlı eğitim verisi)
Sunucu adı (`hostName`) yalnızca tam veride var, çünkü ana verideki bir satır birden fazla sunucudan gelmiş olabilir. Bu yüzden bu bölüm tekrarlı eğitim verisini kullanıyor.

**Tablo 1. Sunuculara göre kayıt ve şüpheli sayıları.** Yüzdelerin paydası farklı:
- `sus_orani_%` = o sunucudaki şüpheli kayıt / **o sunucudaki** bütün kayıtlar
- `tum_suslerin_payi_%` = o sunucudaki şüpheli kayıt / tekrarlı eğitim verisindeki **bütün şüpheli** kayıtlar (168.206)"""),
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

- **Gözlem:** Bu sunucuda kayıtların %92,00'si şüpheli. Diğer 10 sunucuda grup içi oran %0,05 ile %2,30 arasında. `ubuntu` adlı kayıtlarda (264.008 kayıt) hiç şüpheli yok. Tabloda 12 farklı `hostName` değeri var; bu kesin olarak 12 farklı sunucu anlamına gelmiyor.
- **Yorum:** Sunucu kimliği hedefle çok güçlü ilişkili. `hostName` modele girerse model "şüpheli olay nedir?" yerine büyük ölçüde "hangi sunucu?" sorusunu öğrenebilir. `hostName` ve `timestamp` sütunlarını ana modele almama kararı öneriden geliyor; bu şekil o kararı değiştirmiyor, gerekçesini görünür kılıyor.
- **Sınanmamış açıklama:** Şüphelilerin bu kadar yoğun tek sunucuda olması, ana modele giren başka özniteliklerin de dolaylı olarak bu sunucuyu ya da bu tek saldırıyı temsil edebileceğini düşündürüyor. Bunu §2.4'te ve ablation denemelerinde ele alacağız."""),

    md("""## 2.2 Tekrarlar sınıf oranını nasıl değiştiriyor? (Veri: ikisi birlikte)
**Tablo 2. Aynı eğitim grupları için tekrarlı ve tekil verinin sınıf oranı.** Oranın paydası, ilgili verideki satır sayısı."""),
    code("""rate = pd.DataFrame({
    "kayit": [len(full_train), len(train)],
    "sus_1": [int(full_train.sus.sum()), int(train.sus.sum())]},
    index=["tam veri — eğitim grupları (tekrarlı)", "ana veri — eğitim kümesi (tekilleştirilmiş)"])
rate["sus_orani_%"] = (100 * rate.sus_1 / rate.kayit).round(2)
rate"""),

    md("""- **Gözlem:** Tekrarlı veride şüpheli oranı %17,82, tekil veride %10,00. Tablodaki sayılardan: şüpheli bir birleşim ham veride ortalama ≈ 48 kez (168.206 / 3.536), normal bir birleşim ≈ 24 kez (775.748 / 31.838) geçiyor.
- **Yorum:** Şüpheli olaylar daha az sayıda farklı girdinin çok kez tekrarlanmasından oluşuyor. Tekilleştirme bu tekrar ağırlığını kaldırıyor.
- **Bunun anlamı:** PR-AUC'nin "beceri yok" referansı, değerlendirilen verinin pozitif oranıdır: tekil veride ≈ 0,10. Tekrarlı veride bu referans daha yüksek olurdu. Bu yüzden her skor tablosunda hangi verinin kullanıldığı ve pozitif oranı birlikte verilmeli."""),
    md("""## 2.3 Sayısal özniteliklerin dağılımı (Veri: tekil eğitim verisi)
Şekil 2'de her sınıfın dağılımı **ayrı ayrı normalize** edildi: çizgilerin altındaki alan her sınıf için 1. Yani şekil sınıfların büyüklüğünü değil, dağılımların **şeklini** karşılaştırıyor.
`returnValue` çok geniş bir aralığa yayıldığı için işaretli logaritma ile çizildi: işaret korunur, büyüklük log10(1 + |değer|) olur. Bu dönüşüm yalnızca çizim içindir; model ham değeri görür."""),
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
- **Yorum:** Tek başına `argsNum` iki sınıfı ayırmıyor gibi görünüyor. `stackDepth` ve `returnValue` dağılımları kayıyor ama büyük ölçüde örtüşüyor. Bu yüzden tek bir sayısal öznitelikle iyi bir ayrım beklemiyoruz; modelin bu öznitelikleri diğerleriyle birlikte kullanması gerekecek.
- **Dikkat:** Bu dağılımlar tekil veride; her farklı birleşim bir kez sayılıyor. Tekrarlı veride oranlar farklı olabilir."""),

    md("""## 2.4 Gruplara göre şüpheli oranı (Veri: tekil eğitim verisi)
Her grup için iki farklı yüzde hesaplıyoruz. **Paydaları farklı olduğu için ikisi aynı şeyi söylemez:**
- **Grup içi şüpheli oranı** (`grup_ici_sus_%`) = gruptaki şüpheli satır / **gruptaki** bütün satırlar. "Bu gruptan bir olay seçersem şüpheli olma olasılığı ne?"
- **Şüphelilerin payı** (`suslerin_payi_%`) = gruptaki şüpheli satır / tekil eğitim verisindeki **bütün şüpheli** satırlar (3.536). "Şüphelilerin ne kadarı bu gruptan geliyor?"

Örnek: Bir süreç çok sık görülüyorsa grup içi oranı düşük olsa bile şüphelilerin büyük bir payını taşıyabilir. Tersine, nadir bir süreç %100 şüpheli olup küçük bir pay taşıyabilir.

**Tablo 4.** Her öznitelik için şüphelilerin payına göre sıralanmış ilk 10 grup. Sıralamaya yalnızca **en az 100 satırı olan** gruplar giriyor; daha küçük gruplarda yüzdeler birkaç satırla çok değişebilir.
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
fig.suptitle("Şekil 3. Şüphelilerin en çok geldiği 8 sistem çağrısı ve süreç (≥100 kayıt, eğitim kümesi)", x=0.01, ha="left", color=INK)
save(fig, "sekil_03_grup_sus_oranlari.png")"""),
    md("""*Şekil 3. Bazı süreçler tamamen şüpheli (`tsm`, `sh` %100); `sshd` ise şüphelilerin %21,3'ünü taşımasına rağmen grup içi oranı yalnızca %6,4.* Çubuklar şüphelilerin payına göre seçildi; çubuk uzunluğu grup içi oranı gösteriyor.

**Gözlem (Tablo 4 ve Şekil 3):**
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

Bu yüzden `processName` ablation'ı (eklenip çıkarılarak deneme) ve raporun sınırlılıklar bölümü (§10.2) önemli."""),

    md("""## 2.5 Karşılıklı bilgi (Veri: tekil eğitim verisi)
**Karşılıklı bilgi** (mutual information, MI), bir özniteliğin değerini bilmenin `sus` hakkındaki belirsizliği ne kadar azalttığını ölçer. 0, öznitelik ile hedefin bağımsız olduğu anlamına gelir. Korelasyondan farklı olarak doğrusal olmayan ilişkileri de yakalar (4. hafta).
- Birim **nat**'tır (doğal logaritma). İkili bir hedef için en yüksek değer hedefin entropisidir: şüpheli oranı %10 iken ≈ 0,325 nat.
- Kategorik ve ikili öznitelikler kesikli kabul edilir ve MI sayım tablosundan hesaplanır. Üç sayısal öznitelik (`argsNum`, `returnValue`, `stackDepth`) için komşuluk tabanlı bir tahmin kullanılır. İki yöntemin değerlerini doğrudan karşılaştırırken dikkatli olmak gerekir.
- `processName` metin olduğu için sayısal koda çevrilir; bu çevirme yalnızca bu hesap için yapılır, model kodlaması değildir."""),
    code("""X = train[FEATURES].copy()
X["processName"] = X["processName"].astype("category").cat.codes
discrete = [c in CATEGORICAL_FEATURES + BINARY_FEATURES for c in FEATURES]
mi = pd.Series(mutual_info_classif(X, train.sus, discrete_features=discrete, random_state=42), index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(mi.index, mi.values, color=C_NEG, height=0.6)
ax.set_xlabel("Karşılıklı bilgi (nat)")
ax.set_title("Şekil 4. Özniteliklerin sus ile karşılıklı bilgisi (eğitim kümesi)", loc="left", color=INK)
save(fig, "sekil_04_karsilikli_bilgi.png")
mi.sort_values(ascending=False).round(4).to_frame("MI")"""),
    md("""*Şekil 4. Tek başına en çok bilgi taşıyan öznitelikler `parentProcessId`, `processName` ve `userId`; `returnSign`, `isOSProcess` ve `isOSParent` neredeyse hiç bilgi taşımıyor.*

- **Gözlem:** İlk sıralar `parentProcessId` (0,268), `processName` (0,236), `userId` (0,198), `isSystemUser` (0,198) ve `processId` (0,165). `returnValue` 0,059. `argsNum` ve `stackDepth` ≈ 0,01; `returnSign`, `isOSProcess` ve `isOSParent` ≈ 0.
- **Yorum:**
  - `userId` ile `isSystemUser` neredeyse aynı değeri alıyor. Yani `userId`'nin taşıdığı bilginin neredeyse tamamı 1000 eşiğinde; bu da §2.4'teki etiketleme kuralı bulgusuyla uyumlu.
  - `parentProcessId` (257 farklı değer) ve `processId` (592 farklı değer) çok sayıda değeri olan kimlik sütunları. Kesikli MI tahmini bu tür sütunlarda bilgiyi olduğundan fazla gösterebilir, çünkü birçok değer yalnızca birkaç satırda ve tek bir sınıfta görülür. Bu yüksek değerler, yeni olaylara genellenecek bir örüntüden çok bu eğitim kümesindeki numaraları yansıtıyor olabilir.
- **MI ne söylemez?** MI her özniteliği **tek başına** değerlendirir. İki öznitelik aynı bilgiyi taşıyorsa (`userId` ve `isSystemUser` gibi) ikisi de yüksek görünür, ama birlikte kullanıldıklarında bilgi toplanmaz. MI nedensellik göstermez ve bir modelin başarısını tek başına öngörmez.
- **Kullanım:** Bu sıralama öznitelik seçimi için kullanılmıyor; 14 özniteliğin hepsi modele giriyor. Seçim yapılsaydı, 4. haftadaki kural gereği her CV katmanında `Pipeline` içinde yapılması gerekirdi.

Model aşamasında bu sıralamayı permütasyon önemiyle karşılaştıracağız. 11. hafta laboratuvarı da raporda safsızlık tabanlı önem yerine permütasyon önemini öneriyor."""),

    md("""## 2.6 Sınırlılıklar
- **Etiketler.** Etiketler tek bir değerlendiricinin elle verdiği etiketlerdir (makale, dipnot 3) ve harici kullanıcı trafiği tanım gereği şüpheli sayılmıştır (dipnot 4). Etiket hataları ya da etiket tanımından gelen ilişkiler bulguları etkileyebilir.
- **Tek saldırı, tek sunucu.** Şüphelilerin %99'u tek sunucudan geliyor. Bu notebook'taki farklar bu tek saldırının özelliklerini yansıtıyor olabilir; başka sunuculara ve saldırılara genellenip genellenmediğini bilmiyoruz.
- **İki veri, iki ağırlık.** Tekil ve tekrarlı veride oranlar farklı (Tablo 2). Her bulgu yalnızca kullanıldığı veri için geçerli.
- **Tek değişkenli bakış.** Bu notebook öznitelikleri tek tek inceliyor; özniteliklerin birlikte nasıl çalıştığını göstermiyor.
- **Gözlemsel veri.** Buradaki ilişkiler birliktelik ilişkileridir; neden-sonuç ilişkisi göstermez.
- **Önceki tam veri incelemesi.** Hedef etiketli bazı özetler daha önce test grupları dahil görüldü (denetim kaydı). Bu notebook'un eğitimle sınırlandırılması o incelemeyi geri almıyor."""),

    md("""## 2.7 Model aşamasına notlar
- Tekil eğitim verisinde şüpheli oranı ≈ %10. Dengesizlik var ama aşırı değil; `class_weight` ve PR-AUC uygun seçimler. PR-AUC'nin "beceri yok" referansı ≈ 0,10.
- `hostName` sunucu kimliği taşıyor (Şekil 1). Ana modele girmez, yalnızca ablation'da kullanılır.
- `userId` ≥ 1000, `tsm` ve `sh` eğitim kümesinde %100 şüpheli (§2.4). Bunlar `hostName` kadar açık olmasa da dolaylı bir "sunucu / saldırı kimliği" ya da etiket tanımı bilgisi taşıyor olabilir. Yüksek skorlar bu yüzden iyimser olabilir; `processName` ablation'ı ve raporun §10.2 bölümü bunu ele almalı.
- Sayısal özniteliklerde sınıflar arasında kayma var ama dağılımlar büyük ölçüde örtüşüyor (Şekil 2).
- Kimlik sütunlarının çok sayıda değeri olması, kodlama kararını doğrudan etkiliyor (notebook 3).
- `parentProcessId` ve `processId` karşılıklı bilgide üst sıralarda (Şekil 4). Bu değerler büyük ölçüde bu eğitim kümesindeki numaraları yansıtıyor olabilir. Karar (12.12.2026): süreç numaraları ana modele girmez, yalnızca ablation'da denenir (notebook 1 §1.7)."""),
    code("""print(f"Çalışma süresi: {time.time() - T0:.0f} sn")"""),
]

# ---------------------------------------------------------------- 3: temel model + ortak ön işleme
base = [
    md("""# 3 · Temel model ve ortak ön işleme
**CyberCloud · FET445 Veri Madenciliği** — Ramazan Sanuk (21040301028)

Bu notebook iki ortak işi yapıyor. İkisi de bütün model notebook'larının üzerine kurulacağı zemin:
1. **Kategorik kodlama.** Modeller metin ya da kimlik numarası yerine sayısal girdi bekler. Kategorik sütunların modele nasıl verileceğini (kodlama kararı, 02.12.2026) uyguluyor ve her CV katmanında kodlayıcının **yalnızca o katmanın eğitim kısmından** ne öğrendiğini gösteriyor.
2. **Temel model.** Hiçbir şey öğrenmeyen bir modelin skorlarını ölçüyor. Gerçek modeller bu skorların açıkça üzerine çıkmalı.

**Neden ön işleme `Pipeline` içinde?** Kodlama ve ölçekleme veriden bir şey öğrenir: kategori listesi, ortalama, standart sapma. 3. haftadaki kurala göre bu bilgiler yalnızca eğitim verisinden öğrenilmeli; aksi hâlde doğrulama verisinin bilgisi modele sızar.
`Pipeline`, kodlayıcıyı ve modeli tek bir nesnede birleştirir. Her CV katmanında `fit` çağrıldığında kodlayıcı da yalnızca o katmanın eğitim kısmından öğrenir.

**Sınırlar:**
- Yalnızca ana verinin eğitim kümesi kullanılır. **Final test kümesine dokunulmaz**; o, seçilen modelin son değerlendirmesi için saklanıyor.
- Duyarlılık analizi şimdilik yapılmıyor (ekip kararı)."""),
    code(SETUP + """
from sklearn.dummy import DummyClassifier
from src.data import load_main
from src.evaluate import attach_splits, cv_folds, compute_metrics, summarize_folds
from src.features import (FEATURES, MODEL_FEATURES, CATEGORICAL_FEATURES, model_inputs, MIN_FREQUENCY, LINEAR_ONEHOT, TREE_ORDINAL,
                          HGB_CATEGORICAL, HGB_MAX_CATEGORIES, make_linear_preprocessor, make_tree_preprocessor,
                          make_hgb_preprocessor)

main = attach_splits(load_main())
train = main[main.set == "train"].reset_index(drop=True)   # test kümesi burada bırakılıyor
assert (train.set == "train").all()
X, y = model_inputs(train), train.sus.to_numpy()   # ana model girdileri: MODEL_FEATURES (12 sütun)
assert list(X.columns) == MODEL_FEATURES
folds = list(cv_folds(train))
print(f"Eğitim kümesi: {len(train):,} satır, sus oranı %{100*y.mean():.2f}; {len(folds)} katman")
print("Model girdisi sütunları:", list(X.columns))"""),

    md("""## 3.1 Kodlama kararının dayanağı: kardinalite (yalnızca eğitim kümesi)
**Kardinalite**, bir sütundaki farklı değer sayısıdır. Kodlama yöntemini seçerken önce buna bakıyoruz: 3 değerli bir sütun ile 592 değerli bir sütun aynı şekilde kodlanamaz.
Tablo yalnızca ana verinin eğitim kümesinden hesaplanıyor ve **hedef etiketini kullanmıyor**. İlk olarak oturum sırasında geçici bir komutla hesaplanmıştı; burada kalıcı ve yeniden üretilebilir hâle getirildi.

**Tablo 1. Kategorik sütunların kardinalitesi (eğitim kümesi, 35.374 satır).** Sütunların anlamı:
- `farkli_deger`: sütundaki farklı değer sayısı.
- `ilkN_kapsama_%`: en sık N değerin satırların yüzde kaçını kapsadığı.
- `en_az_N_kayitli`: en az N satırda görülen değer sayısı. Bunlar kodlamada ayrı kategori olarak kalabilecek değerler.
- `katman0_val_gorulmemis_%`: örnek olarak 0. katmanın doğrulama satırlarında, aynı katmanın eğitim kısmında hiç görülmemiş değerlerin oranı."""),
    code("""card_rows = []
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
cardinality"""),
    md("""**Tablo ne gösteriyor?**
- `userId` (8), `mountNamespace` (6) ve `returnSign` (3) az değerli; değerlerinin hepsi en az 20 satırda görülüyor. Bunlar sorunsuz biçimde ayrı kategoriler olarak kodlanabilir.
- `eventId` 45 değerli; 29'u en az 20 satırda görülüyor ve ilk 20 değer satırların %97,4'ünü kapsıyor.
- `processName` 227 değerli ama yalnızca 54'ü en az 20 satırda görülüyor: uzun bir seyrek değerler kuyruğu var. Yine de ilk 20 değer satırların %93,7'sini kapsıyor.
- `processId` 592 değerli ve en sık 50 değer satırların yalnızca %28,5'ini kapsıyor. Makaleye göre bu numaralar (0, 1, 2 dışında) rastgele veriliyor. Her numarayı ayrı bir kategori yapmak yüzlerce seyrek sütun üretir.
- Doğrulama satırlarında eğitimde hiç görülmemiş değer oranı düşük: `processName` için %0,4, `processId` için %0,1.

**Karar (02.12.2026, Ramazan): nadir kategori eşiği en az 20 kayıt.** Değerlendirilen seçenekler en az 20 kayıt, en az 50 kayıt ve en sık 20 değerdi.
- **Neden sabit bir "en sık N değer" değil?** Sütunların kuyrukları çok farklı. En sık 20 değer `eventId` için satırların %97,4'ünü kapsıyor; `processName` için ise en az 20 satırda görülen 54 değerden 34'ünü "diğer" grubuna atıyor. Eşik kuralı her sütunda yeterince sık olan değerleri tutuyor.
- **Neden 50 değil de 20?** 50 eşiği `processName` için ayrı kategori sayısını 54'ten 34'e düşürür; daha çok bilgi "diğer" grubunda kaybolur. 20'nin altındaki değerler ise birkaç satırdan ibaret; bunlar için öğrenilecek bir katsayı ya da bölme güvenilir olmaz.
- **Önemli not:** Eşik bir model skoruna bakılarak seçilmedi; kardinalite tablosuna dayanan bir varsayılan olarak seçildi. Eşiğin model başarısını nasıl etkilediği, istenirse model notebook'larında yalnızca CV ile denenebilir.

Yüksek kardinaliteli `processId` (592 değer) ve `parentProcessId` (257 değer) **hiçbir ana modele verilmiyor** (karar 12.12.2026, notebook 1 §1.7). Tabloda yalnızca betimleme için duruyorlar. Ana model girdileri `MODEL_FEATURES` listesindeki 12 sütun; süreç numaraları yalnızca ablation'da denenir."""),

    md("""## 3.2 Kategorik kodlama kararı
Nadir kategori eşiği **en az 20 kayıt**. Bir değer, o katmanın eğitim kısmında 20'den az geçiyorsa ya da hiç geçmiyorsa tek bir "diğer" grubuna gider.

**Neden her model ailesi için farklı ön işleme?** Modeller veriyi farklı biçimde kullanıyor:
- **Lojistik regresyon** her girdi için bir katsayı öğrenir ve girdileri toplar. Bir kimlik numarasını sayı olarak verirsek model "numara büyüdükçe şüphe artar" gibi anlamsız bir doğrusal ilişki arar. Bu yüzden kategoriler **one-hot** kodlanır: her kategori için 0/1 değerli ayrı bir sütun. Katsayılar ve düzenlileştirme sayıların ölçeğine duyarlı olduğu için sayısal sütunlar ölçeklenir (9. hafta).
- **Karar ağacı ve random forest** bir sütunu bir eşikle böler ("değer ≤ t mi?"). Ölçekleme bölmeyi değiştirmez, bu yüzden gerekmez (3. hafta). Ağaç metin kabul etmediği için `processName` sayısal koda çevrilir. 11. hafta laboratuvarı ağaçlar için okunaklı kurallar veren one-hot kodlamayı da gösteriyor; biz sıra kodunu seçtik, çünkü daha az sütun üretiyor. Bu seçimin bedeli aşağıdaki yapay sıralama sorunu.
- **HGB** (`HistGradientBoostingClassifier`) kategorik sütunları sıra varsaymadan bölebiliyor. Bunun için hangi sütunların kategorik olduğu ona açıkça söylenir. Kategori sayısı 254 ile sınırlı; sınır her katmanda denetlenir.

**Tablo 2. Model ailelerine göre kodlama.**

| Model ailesi | Kategorik sütunlar | Nasıl |
|---|---|---|
| Lojistik regresyon | `userId`, `mountNamespace`, `eventId`, `returnSign`, `processName` | One-hot, nadir ve bilinmeyen değerler "diğer" sütununa gider. Sayısal sütunlar `StandardScaler` ile ölçeklenir, ikili sütunlar olduğu gibi girer. |
| | `processId`, `parentProcessId` | Ana modelde yok; ablation girdisinde bulunsalar bile LR ön işleyicisi onları atar. Yerine türetilmiş `isOSProcess` ve `isOSParent` girer. |
| Karar ağacı, random forest | sayısal kimlikler (`userId`, `mountNamespace`, `eventId`) | Ham değer. Süreç numaraları ana modelde yok; ablation'da ham değerle girer. |
| | `processName` | Sıra kodu: nadir değerler tek kod alır, bilinmeyen −1 olur. |
| HGB | `userId`, `mountNamespace`, `eventId`, `returnSign`, `processName` | **Açıkça kategorik** olarak verilir ve doğal kategorik bölme kullanılır. Nadir değerler tek kod alır, bilinmeyen değerler HGB'nin "eksik" kutusuna gider. Kategori sınırı (254) her katmanda denetlenir. |
| | `processId`, `parentProcessId` | Ana modelde yok. Ablation'da sayısal girer, çünkü kategori olarak sınırı aşar. |

**Ağaçlarda yapay sıralama uyarısı.** Kimlik numaralarının (`userId`, `eventId`, `mountNamespace`; ablation'da süreç numaraları) ve `processName` sıra kodlarının gerçek bir büyüklüğü ya da sırası yok. Bir karar ağacı "`eventId` ≤ 250" gibi bir eşikle böldüğünde, birbirine yakın kodları anlamca benzermiş gibi aynı tarafa koyar.
3. haftadaki liman örneği aynı sorunu gösteriyor: limanlara 0, 1, 2 kodu verilirse ortadaki liman öbür ikisinin "arasında" sayılır, oysa böyle bir sıra yok.
Bizde `processName` kodları alfabetik sırayla veriliyor. Adı alfabede yakın olan iki süreç yakın kodlar alır; bu, iki sürecin davranışının benzer olduğu anlamına gelmez.
Ağaç bunu ek bölmelerle telafi edebilir. Ama ağaç kuralları ve safsızlık tabanlı önem yorumlanırken kodların sırası anlamlı kabul edilmemeli. Bu sınırlılık raporun §6.3 ve §9.3 bölümlerinde belirtilecek. HGB'de bu sorun yok, çünkü kategorik sütunlar sırasız bölünüyor.

**Aşağıdaki kontrol.** Her katmanda üç ön işleyici de yalnızca o katmanın eğitim kısmıyla eğitiliyor (`fit`), sonra doğrulama kısmına uygulanıyor. **Tablo 3**, her katmanda ne öğrenildiğini gösteriyor."""),
    code("""rows = []
for k, (tr_idx, va_idx) in enumerate(folds):
    lin = make_linear_preprocessor().fit(X.iloc[tr_idx])
    hgb = make_hgb_preprocessor().fit(X.iloc[tr_idx])       # kategori sınırı burada denetlenir
    tree = make_tree_preprocessor().fit(X.iloc[tr_idx])
    enc = lin.named_transformers_["onehot"]
    row = {"katman": k, "LR_sutun_sayisi": len(lin.get_feature_names_out())}
    for c in LINEAR_ONEHOT:
        i = list(enc.feature_names_in_).index(c)
        cats = set(enc.categories_[i]) - set(enc.infrequent_categories_[i] if enc.infrequent_categories_[i] is not None else [])
        row[f"{c}_sik"] = len(cats)
        row[f"{c}_digerde_val_%"] = round(100 * (~X.iloc[va_idx][c].isin(cats)).mean(), 2)
    row["HGB_processName_kategori"] = hgb.named_steps["limit"].n_categories_["processName"]
    row["agac_processName_bilinmeyen_val"] = int((tree.transform(X.iloc[va_idx])["processName"] == -1).sum())
    rows.append(row)
enc_table = pd.DataFrame(rows).set_index("katman")
enc_table.T"""),
    md("""**"Her katmanda yalnızca eğitim kısmından öğrenmek" ne demek?** 2. katmanı düşünelim: kodlayıcı yalnızca 0, 1, 3 ve 4. katmanların satırlarını görür. Hangi kategorilerin sık olduğuna bu satırlara bakarak karar verir.
2. katmanın doğrulama satırlarında eğitimde görmediği bir süreç adı çıkarsa, o değer "diğer" grubuna (LR), −1 koduna (ağaç) ya da eksik kutusuna (HGB) gider. Bu, modelin gerçek kullanımda yeni bir süreç adıyla karşılaşmasına benziyor.

**Tablo 3'te ne görüyoruz?**
- Kodlayıcı her katmanda farklı satırlardan öğrendiği için sık kategori sayıları katmandan katmana biraz değişiyor: `processName` için 45–48, `eventId` için 27–28. LR'nin toplam sütun sayısı 98 ile 102 arasında.
- `*_digerde_val_%`: doğrulama satırlarının yüzde kaçının "diğer" grubuna düştüğü. `processName` için ≈ %2,1–2,5, `eventId` için %0,2–0,4. `userId`, `mountNamespace` ve `returnSign` için 0.
- HGB'deki `processName` kategori sayısı (46–49) her katmanda 254 sınırının çok altında.
- Ağaç ön işleyicisinde, eğitimde hiç görülmemiş `processName` değeri taşıyan doğrulama satırı sayısı 18–29; her katman yaklaşık 7.075 satır.

**Bunun anlamı.** Kodlama, doğrulama satırlarının çok küçük bir kısmını "diğer" grubunda topluyor. Kodlayıcıların öğrendiği bilgi katmana göre değiştiği için, ön işlemenin gerçekten katman içinde yapıldığını da görmüş oluyoruz."""),

    md("""## 3.3 Temel model: DummyClassifier (en sık sınıf)
**Temel model ne yapar?** `DummyClassifier(strategy="most_frequent")` girdilere hiç bakmaz. Eğitimde en sık görülen sınıfı, yani "şüpheli değil"i her olay için tahmin eder; şüpheli olma skoru her olay için 0'dır.
Amacı, "hiçbir şey öğrenmeden ne kadar skor alınır?" sorusunu yanıtlamak. Gerçek bir modelin işe yaradığını söyleyebilmek için bu skorları açıkça geçmesi gerekir. Bu yüzden temel model gerçek modellerin yerine geçmez; yalnızca karşılaştırma tablosundaki alt sınırı verir.

**Metrikler (şüpheli sınıf için).** Bir olayı şüpheli diye işaretleyip haklı çıkmaya "doğru pozitif" diyoruz.
- **Recall (duyarlılık)** = yakalanan şüpheli / bütün şüpheliler. "Şüphelilerin ne kadarını yakaladık?"
- **Precision (kesinlik)** = doğru işaretlenen şüpheli / şüpheli diye işaretlenen bütün olaylar. "Alarm verdiğimiz olayların ne kadarı gerçekten şüpheli?"
- **F1** = precision ile recall'un harmonik ortalaması. İkisinden biri düşükse F1 de düşük çıkar.
- **Accuracy (doğruluk)** = doğru tahmin / bütün tahminler. Dengesiz veride yanıltıcıdır.
- **PR-AUC:** Precision–recall eğrisinin özeti; eşik seçmeden skorların sıralamasını değerlendirir. Kodda `average_precision_score` ile hesaplanıyor. Bu hesap teknik olarak **Average Precision (AP)**: eğrinin altındaki alanı yamuk yöntemiyle değil, recall'daki her artışı o noktadaki precision ile çarpıp toplayarak özetler. Raporda "PR-AUC" dediğimiz değer bu AP'dir; 9. hafta laboratuvarı da aynı adlandırmayı kullanıyor. "Beceri yok" referansı, değerlendirilen verinin pozitif oranıdır.

**Beklenen sonuç.** Model hiç pozitif tahmin etmediği için doğru pozitif sayısı 0. Bu yüzden recall ve F1 0 çıkar. Precision aslında tanımsızdır (0 / 0); kod bu durumda 0 yazıyor.
Accuracy ise yaklaşık %90 çıkar, çünkü olayların %90'ı zaten şüpheli değil. Her olaya aynı skor verildiği için PR-AUC da pozitif orana eşit çıkar.

Eşik olarak 0,5 kullanılır. OOF (out-of-fold: her satırın, eğitimine katılmadığı katmandaki modelden aldığı) tahminlerden eşik seçimi gerçek modellerde yapılacak.

*Not:* 9. hafta laboratuvarında temel model `strategy="prior"` ile kuruluyor; öneride "çoğunluk sınıfı" yazdığı için biz `most_frequent` kullanıyoruz. İkisi de her olaya aynı skoru verdiği için PR-AUC, F1 ve recall aynı çıkar."""),
    code("""fold_metrics, fold_info = [], []
for k, (tr_idx, va_idx) in enumerate(folds):
    model = DummyClassifier(strategy="most_frequent").fit(X.iloc[tr_idx], y[tr_idx])
    score = model.predict_proba(X.iloc[va_idx])[:, 1]
    fold_metrics.append(compute_metrics(y[va_idx], score))
    fold_info.append({"katman": k, "val_satir": len(va_idx), "val_pozitif_orani": y[va_idx].mean()})
per_fold = pd.concat([pd.DataFrame(fold_info), pd.DataFrame(fold_metrics)], axis=1).set_index("katman")
baseline_summary = summarize_folds(fold_metrics)
display(per_fold.round(4)); display(baseline_summary.round(4))"""),
    code("""out_dir = ROOT / "results" / "cv"; out_dir.mkdir(parents=True, exist_ok=True)
record = {
    "model": "DummyClassifier(strategy='most_frequent')",
    "data": "main (deduplicated) — training set only, shared group folds",
    "threshold": 0.5,
    "per_fold": per_fold.reset_index().to_dict(orient="records"),
    "mean": baseline_summary["mean"].to_dict(),
    "std": baseline_summary["std"].to_dict(),
}
(out_dir / "baseline_dummy.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print("kaydedildi: results/cv/baseline_dummy.json")"""),
    md("""**Ne çıktı?** 5 katmanın ortalaması ± standart sapması (Tablo 4):
- PR-AUC (AP): 0,09996 ± 0,00005. Her katmanda doğrulama kümesinin pozitif oranına eşit.
- Accuracy: 0,90004 ± 0,00005.
- F1, recall ve precision: her katmanda 0.

Standart sapmanın bu kadar küçük olması, tabakalı katmanların pozitif oranlarının neredeyse aynı olmasından kaynaklanıyor (her katmanda yaklaşık 7.075 satırın 707–708'i şüpheli).

**Bunun anlamı.**
- %90 accuracy, hiçbir şüpheliyi yakalamayan bir modelden geliyor. Bu yüzden accuracy bu projede başarı ölçütü değil.
- Gerçek bir modelin PR-AUC değeri 0,5 ile değil, **0,10** ile karşılaştırılmalı.
- Bu sonuçlar karşılaştırma tablosunun referans satırı olacak ve `results/cv/baseline_dummy.json` dosyasında saklanıyor. Final test kümesi kullanılmadı.

Başarı ölçütü (önerideki §3.6) sabit kalıyor: PR-AUC temel modelin açıkça üzerinde olmalı ve şüpheli sınıfta F1 ≥ 0,80 olmalı."""),
    code("""print(f"Çalışma süresi: {time.time() - T0:.0f} sn")"""),
]

if __name__ == "__main__":
    import sys
    notebooks = {"1": prep, "2": eda, "3": base}
    args = sys.argv[1:]
    md_only = "--md-only" in args
    names = [a for a in args if a != "--md-only"] or list(notebooks)
    for n in names:
        (sync_markdown if md_only else write)(n, notebooks[n])
