<div align="center">

# 🩺 SepsisAI

### Yoğun bakımda sepsisi, klinik tanıdan saatler önce tahmin etmek

Gerçek yoğun bakım verisi üzerinde uçtan uca bir makine öğrenmesi projesi: veri mühendisliği, geleceği görmeyen
özellik mühendisliği, gradient boosting ve derin dizi modelleri, dürüst dış doğrulama, SHAP açıklamaları,
alarm yükü analizi ve etkileşimli bir yoğun bakım paneli.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2a78d6)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-panel-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Testler](https://img.shields.io/badge/testler-29%20ge%C3%A7ti-0ca30c)](#testler)
[![Veri](https://img.shields.io/badge/veri-PhysioNet%202019-52514e)](https://physionet.org/content/challenge-2019/1.0.0/)

[Sonuçlar](#sonuçlar) · [Ana bulgular](#ana-bulgular) · [Neler yapıldı](#neler-yapıldı) · [Panel](#yoğun-bakım-paneli) · [Kurulum](#kurulum) · [Yol haritası](#yol-haritası)

**🇬🇧 [English](README.md)** · 🇹🇷 Türkçe

</div>

<br>

![SepsisAI yoğun bakım paneli](reports/figures/panel.png)

<p align="center"><sub>Panel, test setindeki bir hastanın yoğun bakım sürecini saat saat oynatıyor: modelin risk skoru, klinik sepsis anından (kırmızı çizgi) 7 saat önce alarm eşiğini geçiyor (▲). Yeşil bant, alarmın gelmesi gereken ideal aralık.</sub></p>

> [!WARNING]
> Bu proje eğitim ve araştırma amaçlıdır. Klinik karar vermek için kullanılamaz.

---

## Öne çıkanlar

- 🏆 **LightGBM, yaygın klinik tarama kuralını açık ara geçiyor:** normalize utility **0,451**; SIRS kuralında bu değer **0,083** (AUROC 0,85 ve 0,64).
- 🏥 **Model yeni bir hastaneye taşınınca ciddi kayıp yaşıyor:** A hastanesinde eğitilen LightGBM, A'nın test hastalarında 0,422 alırken hiç görmediği **B hastanesinde 0,262**'ye düşüyor. Düşüşün asıl sebebi eğitim verisinin azlığı değil, hastanenin değişmesi.
- 🔍 **SHAP ile veri setinde gizli bir kısayol bulundu:** Sepsis hastalarının kaydı sepsis anından ~3 saat sonra kesiliyor, sepsis olmayan hastaların kayıtlarının ise %99,4'ü 60 saatten kısa. Bu yüzden **72. saatte hâlâ kayıtta olan hastaların %83'ü sepsis hastası** ve tam modelin alarmlarının %40'ında en büyük gerekçe "yoğun bakımdaki saat". Bu bir sızıntı değil, ama gerçek bir yoğun bakımda geçerli olmayacak bir ilişki.
- 📉 **...ve etkisi ölçüldü:** Kısayolun çalışamadığı **ilk 48 saat** değerlendirildiğinde LightGBM'in utility'si yarıya iniyor (**0,451 → 0,234**); hiç görülmemiş hastanede ise bütün modeller klinik kural seviyesine düşüyor (LightGBM 0,012, SIRS 0,023). Yine de altta yatan sinyal gerçek: saat sabit tutulduğunda AUROC **0,79–0,84** arasında kalıyor.
- 🧪 **Kısayolu kaldırmak taşınmayı düzeltmiyor (olumsuz bir sonuç):** Sadece ilk 48 saatin verisiyle, zaman bilgili ya da zaman bilgisiz eğitilen modeller B hastanesinin ilk 48 saatinde **0,009–0,036** alıyor (3 tohumun ortalaması); SIRS **0,023**. Aynı hastanede bedelleri küçük; yani yeni bir hastaneye geçiş hâlâ çözülmemiş sorun.
- 🏥 **...ama yerel veriyle uyarlama işe yarıyor:** A modeline B hastanesinin verisiyle ince ayar yapılınca B'nin ilk 48 saatinde utility, B'den 5.000 hastayla **0,023'ten 0,134'e**, 10.000 hastayla **0,173'e** çıkıyor; bu, modelin kendi hastanesindeki skorunun (0,149) da üstünde. Sadece alarm eşiğini ayarlamak hiçbir şey değiştirmiyor; ~2.500 hastanın altında kazanç şansa bağlı.
- 🔔 **Neredeyse hiçbir bedel ödemeden daha az alarm:** Risk skorunun son 3 saatlik ortalamasına bakmak yeni alarmları **%29 azaltıyor**, utility 0,450'de kalıyor.
- 📏 **İddialar göz kararı değil, test edilerek doğrulandı:** Hasta bazlı bootstrap güven aralıkları ve farklı rastgele tohumlar, ilk bakışta görünen "Transformer B hastanesinde LightGBM'den iyi" sonucunun aslında gürültü olduğunu gösterdi.

<div align="center">

| 🏥 Hasta | ⏱️ Saatlik kayıt | 🧪 Girdi | 🤖 Model | 📄 Rapor | ✅ Test |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **40.336** | **1,55 milyon** | **40 değişken → 194 özellik** | **6** | **11** | **29** |

</div>

---

## Neden bu proje?

**Sepsis**, vücudun bir enfeksiyona verdiği kontrolsüz tepkinin organlara zarar vermesidir ve yoğun bakımdaki başlıca ölüm nedenlerinden biridir. Tedavideki her saatlik gecikme ölüm riskini artırır; ama ilk belirtiler, düzensiz aralıklarla ölçülen onlarca gürültülü sinyalin içinde gizlidir.

Proje iki soruya cevap arıyor:

> 1. *Bir hastanın sepsise gireceğini, doktorlar fark etmeden **saatler önce**, sadece rutin saatlik ölçümlerden (nabız, tansiyon, ateş, kan tahlilleri) tahmin edebilir miyiz?*
> 2. *Böyle bir model **hiç görmediği bir hastanede** de çalışır mı, ve alarm verdiğinde **neden** verdiğini açıklayabilir miyiz?*

---

## Sonuçlar

![Modellerin utility skorları ve güven aralıkları](reports/figures/readme/tr/results.png)

Ölçüt, [PhysioNet/CinC 2019 yarışmasının](https://physionet.org/content/challenge-2019/1.0.0/) resmi **normalize utility** skoru. Sepsisten 12 ile 6 saat önce verilen alarmı en yüksek puanla ödüllendirir, geç kalan alarma daha az puan verir; kaçırılan sepsisi ağır, gereksiz alarmı hafif cezalandırır. **1** kusursuz zamanlama, **0** ise hiç alarm vermemenin skorudur.

| Model | İç test | A → A | A → B (dış doğrulama) |
|---|:---:|:---:|:---:|
| **LightGBM** (194 özellik) | **0,451** <sub>[0,414–0,489]</sub> | **0,422** <sub>[0,374–0,468]</sub> | 0,262 <sub>[0,237–0,290]</sub> |
| LightGBM (zaman bilgisi yok) | 0,419 <sub>[0,378–0,458]</sub> | 0,364 <sub>[0,319–0,414]</sub> | 0,240 <sub>[0,215–0,264]</sub> |
| Nedensel Transformer | 0,365 <sub>[0,324–0,401]</sub> | 0,380 <sub>[0,329–0,426]</sub> | **0,272** <sub>[0,245–0,299]</sub> |
| GRU | 0,369 <sub>[0,328–0,408]</sub> | 0,325 <sub>[0,269–0,373]</sub> | 0,164 <sub>[0,137–0,191]</sub> |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| SIRS (klinik kural) | 0,083 | 0,053 | −0,014 |

<sub>Köşeli parantez: %95 hasta bazlı bootstrap güven aralığı (1.000 çekiliş). **İç test:** iki hastane karışık, hasta bazlı %70/%15/%15 bölme. **A → A / A → B:** model sadece A hastanesinde eğitildi; A'nın test hastalarında ve B hastanesinin tamamında ölçüldü. Yarışmanın kazanan skoru (~0,36), eğitimde bulunmayan üçüncü bir hastaneyi de içeren gizli bir test setinden geldiği için doğrudan karşılaştırılamaz.</sub>

> [!IMPORTANT]
> Bunlar, bu veri setinin standart değerlendirme şekli olan **tam kayıt** skorları. Kayıt uzunluğu kısayolu yüzünden iyimserler: her hastanın ilk 48 saatinde LightGBM iç testte **0,234**, B hastanesinde **0,012** alıyor. Bkz. [9. aşama](#9-kısayolun-etkisini-ölçmek).

---

## Ana bulgular

| # | Bulgu | Kanıt |
|:---:|---|---|
| 1 | Makine öğrenmesi klinik kuralı açık ara geçiyor | LightGBM 0,451, SIRS 0,083 (iç test); AUROC 0,852 ve 0,642 |
| 2 | Bu veri setinde elle hazırlanmış özellikler hâlâ kazanıyor | LightGBM − Transformer = −0,086 [−0,113, −0,060] (iç test) |
| 3 | Yeni bir hastaneye geçmek 0,11–0,16 puana mal oluyor | Aynı A modeli: A'da 0,422, B'de 0,262; EtCO2, A hastanesinde hiç ölçülmemiş |
| 4 | Hiç görülmemiş hastanede Transformer ile LightGBM **berabere** | Fark +0,010 [−0,007, +0,026]; 3 tohumun ortalaması ikisinde de 0,268 |
| 5 | Tam kayıtta Transformer hastane değişince daha az kaybediyor ve daha kararlı | Kayıp 0,107 ve 0,159 (fark +0,052 [+0,012, +0,091]); tohumlar arası std 0,005 ve 0,013 |
| 6 | Veri setinde yatış süresine dayalı bir kısayol var | 72. saatte kayıtta kalanların %83'ü sepsis hastası; alarmların %40'ını "yoğun bakımdaki saat" tetikliyor |
| 7 | Risk skorunu yumuşatmak alarm yorgunluğunu azaltıyor | 3 saatlik ortalama: yeni alarm −%29, utility 0,451 → 0,450 |
| 8 | İlk alarmların çoğu çok erken geliyor | Sepsis hastalarının %57'sinde ilk alarm sepsisten 12 saatten daha önce |
| 9 | **Tam kayıt skorları iyimser** | İlk 48 saat: LightGBM 0,451 → 0,234 (iç test); B hastanesinde 0,012, SIRS'ten ayırt edilemiyor (−0,012 [−0,041, +0,018]) |
| 10 | **Sinyalin kendisi gerçek** | Saat sabitken ilk 48 saatin her 12 saatlik diliminde LightGBM'in AUROC'u 0,79–0,84; "sadece saat" 0,48–0,56 |
| 11 | **Kısayolsuz eğitim taşınmayı düzeltmiyor** | B'nin ilk 48 saatinde, 3 tohumun ortalaması: dört LightGBM sürümü 0,009–0,036, SIRS 0,023 |
| 12 | **Tek tohumlu güven aralıkları yanıltabilir** | B'de tohum 42 ile bulunan "anlamlı" fark (+0,037 [+0,022, +0,053]) üç tohumda tutarlı çıkmadı |
| 13 | **Yerel veriyle ince ayar taşınmayı düzeltiyor** | B'nin ilk 48 saati: 0,023 → 0,134 ± 0,007 (B'den 5.000 hasta) → 0,173 ± 0,020 (10.000); sadece eşik ayarı: 0,011–0,022 |
| 14 | **Yaklaşık 5.000 hasta (~190 sepsis) gerekiyor** | B'den 2.500'den az hastayla ince ayarın skoru tekrarlar arasında ±0,04–0,06 oynuyor |

---

## Nasıl çalışır?

```mermaid
flowchart LR
    A["📥 PhysioNet 2019<br/>40.336 hasta"] --> B["🧱 Tek tablo<br/>1,55 milyon saat"]
    B --> C["✂️ Hasta bazlı bölme<br/>iç test · A→A · A→B"]
    B --> D["🧮 194 nedensel özellik"]
    B --> E["📈 Ham saatlik diziler<br/>109 girdi"]
    D --> F["🌳 LightGBM"]
    E --> G["🧠 GRU · Transformer"]
    F --> H["📏 Değerlendirme<br/>utility · bootstrap · 3 tohum"]
    G --> H
    C --> H
    H --> I["🔍 SHAP açıklamaları"]
    H --> J["🔔 Alarm dengesi"]
    H --> L["🏥 Hastaneye uyarlama"]
    I --> K["🩺 Yoğun bakım paneli"]
    J --> K
```

---

## Neler yapıldı?

Proje on bir aşamada geliştirildi. Her aşamanın kendi script'i, yazılı bir raporu ve gerektiğinde testleri var.

### 1. Veri hattı

- **Kaldığı yerden devam eden indirici** (`scripts/01`): PhysioNet'teki ~40.000 ayrı hasta dosyasını indirir. Her dosya diske tek tek kaydedildiği için indirme yarıda kesilirse kaldığı yerden sürer; istekler kısa zaman aşımı ve birkaç tekrar deneme turuyla yapılır. Ardından dosyalar hastane başına tek bir zip arşivinde toplanır.
- **Tek analiz tablosu** (`scripts/02`): Tüm hastalar tek bir Parquet dosyasında birleştirilir (1.552.210 satır × 44 sütun, 16,5 MB).
- **Keşif analizi** (`scripts/03`): Veri boyutu, eksik veri, etiket dengesi ve sepsisin başlama zamanı incelenir.

| | A hastanesi | B hastanesi | Toplam |
|---|:---:|:---:|:---:|
| Hasta | 20.336 | 20.000 | **40.336** |
| Saatlik kayıt | 790.215 | 761.995 | **1.552.210** |
| Sepsis hastası | %8,8 | %5,7 | **%7,3** |

Saatlerin yalnızca **%1,8**'i pozitif etiketli; yani aranan şey samanlıkta iğne gibi. Sepsis başlangıcının medyanı yoğun bakımın 34. saati ve sepsis hastalarının %14,5'inde sepsis ilk 6 saat içinde başlıyor. Bu hastalarda modelin öğrenebileceği neredeyse hiç geçmiş yok.

![Değişken bazında eksik veri](reports/figures/readme/tr/missingness.png)

### 2. Değerlendirme düzeni (model kurmadan önce)

- **Resmi utility skoru**, vektörel bir NumPy hesabı olarak yeniden yazıldı ve yarışmanın referans kodunun satır satır aktarımıyla binlerce rastgele hastada karşılaştırılarak doğrulandı. Vektörel hesap **31 kat daha hızlı** (191 sn → 6 sn); eşik aramayı pratik hale getiren de bu.

  | Alarmın sepsis anına göre zamanı | Puan |
  |---|---|
  | 12 saatten daha önce | küçük ceza (−0,05), yanlış alarm gibi sayılır |
  | 12 saat önce → 6 saat önce | doğrusal olarak en yüksek puana (+1) çıkar |
  | 6 saat önce → 3 saat sonra | tekrar 0'a iner |
  | Kaçırılan sepsis | −2'ye kadar büyüyen ceza |
  | Sepsis olmayan hastada yanlış alarm | saat başına −0,05 |

- **Hasta bazlı bölmeler** (%70/%15/%15; hastane ve sepsis oranı korunarak: 28.235 / 6.050 / 6.051 hasta). Bölmeler Git'te saklanır, böylece her deney aynı hastalarla yapılır.
- **Dış doğrulama:** A hastanesinde eğit, modelin hiç görmediği B hastanesinde test et.
- **Eşikler sadece doğrulama setinde seçilir**, test setine asla bakılmaz.
- **Klinik referanslar** (SIRS, iki bileşenli qSOFA, şok indeksi): modellerin geçmesi gereken çıtayı belirler. A hastanesinde ayarlanan SIRS eşiği B'de saatlerin %26'sında alarm çaldırdı ve skoru sıfırın altına itti. Yani eşikler hastaneden hastaneye taşınmıyor.

### 3. Özellik mühendisliği

194 saatlik özellik (`src/sepsisai/features.py`); her biri **yalnızca o saate kadarki veriden** hesaplanıyor:

| Grup | Sayı | Örnekler |
|---|:---:|---|
| Son ölçülen değer | 34 | nabız, laktat, trombosit (son değer ileri taşınır) |
| Ölçüm geçmişi | 94 | son ölçümden beri geçen saat, ölçüm sayısı, ölçüm sıklığı |
| Vital trendleri | 48 | 6 saatlik ortalama / std / min / maks, 6 saatlik değişim, hastanın kendi ortalamasından sapma |
| Lab farkları | 5 | laktat, kreatinin, trombosit, lökosit ve bilirubinde son iki sonuç arasındaki değişim |
| Klinik skorlar | 7 | şok indeksi, nabız basıncı, BUN/kreatinin, SIRS, qSOFA, SOFA-lite, 24 saatlik SOFA artışı (Sepsis-3) |
| Demografi ve yatış | 6 | yaş, cinsiyet, yoğun bakım ünitesi, hastaneye yatıştan yoğun bakıma geçen süre, yoğun bakımdaki saat |

**Sızıntı testleri** (`tests/test_features.py`), kaydı *t* saatinde kesip özellikleri yeniden hesaplar ve *t* saatindeki değerlerin değişmediğini, hastaların da birbirini etkilemediğini doğrular.

Tek tek özelliklere bakan analiz bir tuzağı ortaya çıkardı: ölçüm **sayıları** en güçlü sinyaller gibi görünüyordu. Oysa sadece "kaçıncı saat" bilgisi bile 0,638 AUROC veriyor, çünkü sayılar yatış süresiyle birlikte büyüyor. Sayıları geçen süreye bölünce gerçek sinyal yalnızca **FiO2, pH, PaCO2 ve laktatta** kalıyor: kan gazı, oksijen desteği ve sepsis şüphesinde istenen laktat tahlili.

### 4. Gradient boosting ve referans modeller

- **Lojistik regresyon** (medyanla doldurma, standartlaştırma, L2 düzenlileştirme): doğrusal bir referans.
- **LightGBM** (öğrenme oranı 0,05, 63 yaprak, özellik ve satır alt örneklemesi, doğrulama AUPRC'sinde erken durdurma). Bir laptop işlemcisinde yaklaşık 40 saniyede eğitiliyor.
- **Zaman bilgisi olmayan LightGBM** (yoğun bakımdaki saat ve ölçüm sayıları çıkarılmış hali): modelin yatış süresine ne kadar yaslandığını ölçmek için.

Üç düzen (iç test, A → A, A → B) iki etkiyi birbirinden ayırıyor: **hastanenin değişmesi** ve **eğitim verisinin küçülmesi**. A'da eğitilen aynı model A ile B arasında 0,16 puan kaybederken verinin yarıya inmesi sadece ~0,03 puana mal oluyor.

![Aynı model: aynı hastane ve hiç görülmemiş hastane](reports/figures/readme/tr/hospital_shift.png)

### 5. Derin dizi modelleri

Elle hazırlanmış özellikler yerine her saat **109 ham girdiyle** temsil ediliyor: 34 değişken için son değer, "bu saatte ölçüldü mü?" maskesi ve son ölçümden geçen sürenin logaritması (GRU-D yaklaşımına benzer şekilde), artı 7 sabit bilgi.

| Model | Mimari |
|---|---|
| **GRU** | doğrusal gömme (128) → 2 katmanlı, tek yönlü GRU (128) → her saat için bir risk logiti |
| **Nedensel Transformer** | doğrusal gömme (64) + öğrenilen konum bilgisi → 2 encoder katmanı, 4 dikkat başlığı, nedensel dikkat maskesi → her saat için bir risk logiti |

Eğitim: saatlik ağırlıklı ikili çapraz entropi, AdamW, benzer uzunluktaki hastaları gruplayan batch'ler, gradyan kırpma ve doğrulama AUPRC'sinde erken durdurma. İşlemcide model başına yaklaşık 10 dakika. Testler iki modelin de nedensel olduğunu doğruluyor: gelecek saatleri değiştirmek ya da sona dolgu eklemek, önceki saatlerin çıktısını asla değiştirmiyor.

**Sonuç:** Aynı hastanelerde ikisi de LightGBM'i geçemiyor (0,365–0,369 ve 0,451); LightGBM ile GRU'yu birleştirmek de işe yaramadı (0,422). Bu veri boyutunda özellik mühendisliği hâlâ belirleyici.

### 6. Açıklanabilirlik: kısayolun bulunması

60.000 rastgele test saati ve tüm alarm saatleri için kesin **TreeSHAP** değerleri hesaplandı (LightGBM'in kendi uygulaması).

![SHAP özellik önemi](reports/figures/readme/tr/shap.png)

En güçlü gerçek sinyal, bir tahlilin **en son ne zaman istendiği**: yakın zamanda FiO2 ya da laktat ölçülmüş olması riski artırıyor. Model aslında klinisyenin şüphesini okuyor. Ama tam modelin alarmlarının **%40'ında** en büyük tek gerekçe "yoğun bakımdaki saat"ti. Bu, veriye daha yakından bakmayı gerektirdi:

![Kayıtta kalan hastalar arasında sepsis oranı](reports/figures/readme/tr/shortcut.png)

- Sepsis hastalarının kaydı **sepsis anından en fazla ~3 saat sonra bitiyor** (hastaların %64'ünde tam 3 saat, %27'sinde 2 saat sonra). Bu, utility skorunun penceresinin tam bittiği yer.
- **Sepsis olmayan hastaların kayıtlarının %99,4'ü 60 saatten kısa.**
- Sonuç olarak **72. saatte hâlâ kayıtta olan hastaların %83'ü sepsis hastası**; "yoğun bakımda uzun süredir yatıyor olmak" güçlü bir sinyale dönüşüyor.

Bu bir sızıntı değil, çünkü model bir kaydın ne zaman biteceğini göremez. Ama veri setinin nasıl oluşturulduğundan kaynaklanan bir özellik ve gerçek bir yoğun bakımda geçerli olmaz. Zaman bilgisi olmayan model ise klinik olarak anlamlı gerekçelerle alarm veriyor (FiO2 ve laktat ölçümü, ateş, SIRS); bunun bedeli 0,03 puan. Zaman özelliklerini çıkarınca skorun az düşmesi bu durumu gizlemişti; ancak tek tek alarmlara bakınca ortaya çıktı.

### 7. Alarm yükü

Utility saatleri sayar, ama hemşireler **alarmları** duyar. Bu yüzden klinik açıdan anlamlı metrikler eklendi: sepsis hastalarından ideal pencerede alarm alanların oranı, sepsis olmayan hastalardan en az bir yanlış alarm alanların oranı ve hasta-günü başına yeni alarm sayısı.

<table>
<tr>
<td width="55%"><img src="reports/figures/readme/tr/alarms.png" alt="Alarm dengesi"></td>
<td width="45%">

| Kural (iç test) | Utility | Zamanında yakalanan | Yanlış alarm alan hasta | Günlük yeni alarm |
|---|:---:|:---:|:---:|:---:|
| Ham skor | 0,451 | %82 | %30 | 0,47 |
| **3 saatlik ortalama** | **0,450** | %80 | %28 | **0,33** |
| 3 saat üst üste | 0,438 | %80 | %28 | 0,32 |
| Yanlış alarm ≤ %20 | 0,407 | %72 | %19 | 0,32 |
| Yanlış alarm ≤ %10 | 0,321 | %56 | %9 | 0,19 |

Skoru 3 saat boyunca yumuşatmak, kesik kesik çalan alarmları birleştiriyor: **aynı utility ile %29 daha az alarm**. Yanlış alarmı sınırlamanın ise kaçırılan hastalar açısından gerçek bir bedeli var; bu dengeyi seçmek klinisyenlerin kararı.

</td>
</tr>
</table>

### 8. Sağlamlık

- **Hasta bazlı, eşleştirilmiş bootstrap** (1.000 çekiliş): Her skora %95 güven aralığı hesaplandı; model farkları aynı yeniden örneklenmiş hastalar üzerinde test edildi.
- **Farklı tohumlar:** A'da eğitilen LightGBM modelleri ve Transformer üç farklı tohumla (42, 7, 123) yeniden eğitildi.

| Hiç görülmemiş B hastanesinde | 3 tohumun ortalaması | Tohum aralığı | Std |
|---|:---:|:---:|:---:|
| LightGBM | 0,268 | 0,258–0,283 | 0,013 |
| Nedensel Transformer | 0,268 | 0,263–0,272 | 0,005 |
| LightGBM (zaman bilgisi yok) | 0,227 | 0,209–0,240 | 0,016 |

Tek bir eğitim, Transformer'ın başka hastaneye daha iyi genelleştiğini düşündürmüştü (0,272 ve 0,262). Güven aralıkları ve tohumlarla bakınca fark **ayırt edilemiyor** (+0,010 [−0,007, +0,026]). Transformer hastane değişince anlamlı olarak daha az kaybediyor, ama bunun tek sebebi A hastanesinde zaten daha düşük başlaması.

### 9. Kısayolun etkisini ölçmek

6. aşamada kısayol bulundu; bu aşama, yukarıdaki skorların ne kadarının bu kısayoldan geldiğini ölçüyor (`scripts/17`, rapor: [`09_kisayol_etkisi.md`](reports/09_kisayol_etkisi.md)). Eğitilmiş modellere dokunulmadı; sadece değerlendirme değişti:

1. **Zaman ufku:** Her hastanın sadece ilk *H* saati değerlendirildi (24, 36, 48, 60 saat ve tam kayıt). Eşik her ufukta doğrulama setinin aynı ufkunda yeniden seçildi. İlk 48 saatte sepsis olmayan hastalar da hâlâ kayıtta olduğu için kısayol çalışamaz (aşağıdaki grafikte gri alan).
2. **Saat katmanlı AUROC:** Ayırt etme gücü, aynı yoğun bakım saati dilimindeki saatler arasında ölçüldü. Böylece "hasta kaç saattir yatıyor" bilgisi nötrleşiyor. Karşılaştırma için sadece saati bilen bir skor kullanıldı.
3. **Eşleştirilmiş bootstrap** (1.000 çekiliş), 48 saatlik ufukta.

![Değerlendirilen ufka göre utility](reports/figures/readme/tr/truncation_horizon.png)

| İlk 48 saat | İç test | A → B |
|---|:---:|:---:|
| LightGBM | 0,234 <sub>[0,174–0,288]</sub> | 0,012 <sub>[−0,017–0,042]</sub> |
| LightGBM (zaman bilgisi yok) | 0,212 <sub>[0,141–0,269]</sub> | **0,049** <sub>[0,020–0,076]</sub> |
| Nedensel Transformer | 0,102 <sub>[0,049–0,147]</sub> | 0,024 <sub>[−0,006–0,051]</sub> |
| GRU | 0,162 <sub>[0,105–0,215]</sub> | −0,027 <sub>[−0,056–0,002]</sub> |
| SIRS (klinik kural) | 0,008 <sub>[−0,005–0,023]</sub> | 0,023 <sub>[0,014–0,035]</sub> |

![Yoğun bakım saati dilimlerinde AUROC](reports/figures/readme/tr/truncation_stratified.png)

Bu ne gösteriyor?

- **İç test skorunun yaklaşık yarısı değerlendirme düzeninden geliyor.** LightGBM 0,451'den 0,234'e iniyor. Bunun hepsi modelin kısayolu değil: zamanı hiç bilmeyen SIRS de tam kayıtta 0,008'den 0,083'e çıkıyor, çünkü 60. saatten sonra kayıtta neredeyse sadece sepsis hastaları kalıyor ve geç verilen hemen her alarm doğru sayılıyor.
- **Fizyolojik sinyal gerçek.** Saat sabit tutulduğunda LightGBM'in AUROC'u ilk 48 saatin her diliminde 0,79–0,84; "sadece saat" ise 0,48–0,56. Zor olan, utility'nin ödüllendirdiği *zamanlama*; özellikle yoğun bakıma yattıktan kısa süre sonra sepsis gelişen hastalarda.
- **Hiç görülmemiş hastanede dürüst skor, klinik kurala yakın.** B'nin ilk 48 saatinde LightGBM, SIRS'ten ayırt edilemiyor (−0,012 [−0,041, +0,018]); tam kayıttaki 0,262'lik skorunun neredeyse tamamı 60. saatten sonra geliyor.
- **Ayakta kalmayan tek tohumlu bir sonuç.** B'nin ilk 48 saatinde, tohum 42 ile eğitilen zaman bilgisi *olmayan* model tam modelden anlamlı şekilde iyi görünüyordu (+0,037 [+0,022, +0,053]). 10. aşamada ikisi de üç tohumla yeniden eğitildi ve fark tutarlı çıkmadı: bootstrap aralıkları test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez.

### 10. Kısayola dayanamayan eğitim

Modellerin B hastanesinde başarısız olmasının sebebi kısayolsa, kısayolu *öğrenemeyen* modeller başka hastaneye daha iyi taşınmalı. Bunu test etmek için dört LightGBM sürümü, her biri üç tohumla eğitildi (`scripts/19`, rapor: [`10_kisayolsuz_egitim.md`](reports/10_kisayolsuz_egitim.md)):

| Sürüm | Özellikler | Eğitim verisi |
|---|---|---|
| Tam kayıt, tüm özellikler (mevcut) | 194 | tam kayıtlar |
| Tam kayıt, zaman bilgisi yok | 168 (yoğun bakım saati ve ölçüm sayıları yok) | tam kayıtlar |
| **İlk 48 sa ile eğitim** | 194 | her hastanın sadece ilk 48 saati |
| **İlk 48 sa ile eğitim, zaman bilgisi yok** | 168 | her hastanın sadece ilk 48 saati |

İlk 48 saatle eğitilen modeller, kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmez; bu yüzden kısayolu öğrenemez. Erken durdurma da doğrulama setinin ilk 48 saatinde yapılır.

![Kısayola dayanamayan eğitim](reports/figures/readme/tr/shortcut_free.png)

| İlk 48 sa, 3 tohumun ortalaması ± std | İç test | A → A | A → B |
|---|:---:|:---:|:---:|
| Tam kayıt, tüm özellikler (mevcut) | 0,220 ± 0,012 | 0,172 ± 0,009 | 0,027 ± 0,024 |
| Tam kayıt, zaman bilgisi yok | 0,202 ± 0,014 | 0,149 ± 0,012 | 0,036 ± 0,016 |
| İlk 48 sa ile eğitim | 0,216 ± 0,016 | 0,149 ± 0,004 | 0,020 ± 0,010 |
| İlk 48 sa ile eğitim, zaman bilgisi yok | 0,201 ± 0,005 | 0,149 ± 0,015 | 0,009 ± 0,010 |
| SIRS (klinik kural) | 0,008 | 0,001 | 0,023 |

Bu ne gösteriyor?

- **Kısayolu kaldırmak taşınmayı düzeltmiyor.** B hastanesinde bütün sürümler klinik kural seviyesinde kalıyor ve aralarındaki farklar tohumdan tohuma oynamadan büyük değil. B'deki zorluğun sebebi muhtemelen kayıt uzunluğu kısayolu değil, hastanelerin kendi farkları (hasta profili, ölçüm alışkanlıkları; örneğin EtCO2 A'da hiç ölçülmemiş).
- **Aynı hastanede neredeyse bedelsiz.** İlk 48 saatle eğitilen model iç testte mevcut modelle aynı sonucu veriyor (0,216 ve 0,220), ama zamana daha az yaslanıyor: SHAP'te zaman özelliklerinin payı %9,1'den %6,7'ye iniyor, "yoğun bakımdaki saat" en önemli beş özellikten çıkıyor ve yerine BUN, kreatinin ve şok indeksi giriyor. Bu da onu gerçek kullanım için daha savunulabilir bir aday yapıyor.
- **Tek tohumlu sonuçlar yanıltabilir.** Tohum 42 ile yapılan bootstrap, "İlk 48 sa ile eğitim"in B'de anlamlı şekilde daha iyi olduğunu söylüyordu (+0,020 [+0,003, +0,036]); üç tohumun ortalamasında sıralama tersine dönüyor (0,020 ve 0,027).

Bu olumsuz sonuç bir sonraki adımı **hastaneye uyarlamaya** yönlendiriyor: yeni hastaneden az miktarda veriyle eşiği yeniden ayarlamak ya da modeli ince ayarlamak.

### 11. Hastaneye uyarlama

Model yeni bir hastaneye olduğu gibi taşınamıyorsa, o hastaneden ne kadar veri bu sorunu çözer? (`scripts/21`, rapor: [`11_hastaneye_uyarlama.md`](reports/11_hastaneye_uyarlama.md))

- B hastanesinin 20.000 hastası, sepsis oranı korunarak ikiye ayrıldı: bir **uyarlama havuzu** ve hiçbir uyarlama adımında dokunulmayan 10.000 hastalık bir **B test seti** (`splits/hospital_b_adaptation.csv`).
- Havuzdan **250, 500, 1.000, 2.500, 5.000 ve 10.000** hastalık örnekler çekildi; her büyüklük farklı hastalarla **5 kez** tekrarlandı.
- Başlangıç modeli: 10. aşamada A'da eğitilen "ilk 48 sa ile eğitim" LightGBM'i. Tüm eğitim, eşik seçimi ve değerlendirme her hastanın ilk 48 saatinde yapıldı.

| Strateji | Ne yapılıyor |
|---|---|
| Uyarlama yok | A modeli, A'nın doğrulama setinde seçilen eşikle (bugünkü durum) |
| Sadece eşik | Aynı A modeli; eşik B örneğinde yeniden seçiliyor. Model değişmiyor |
| **İnce ayar** | A modeline, B örneğinin %70'iyle 100 yeni ağaç ekleniyor (öğrenme oranı 0,02); eşik kalan %30'da seçiliyor |
| Sadece B modeli | A unutuluyor; B örneğinin %70'iyle sıfırdan model eğitiliyor; eşik kalan %30'da seçiliyor |
| SIRS | Eşiği B örneğinde seçilen klinik kural |

![Hastaneye uyarlama](reports/figures/readme/tr/adaptation.png)

| B test setinde utility (ilk 48 sa), 5 tekrarın ortalaması ± std | 250 | 1.000 | 2.500 | 5.000 | 10.000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Örnekteki sepsis hastası (ortalama) | 10 | 37 | 94 | 190 | 375 |
| Uyarlama yok | 0,023 | 0,023 | 0,023 | 0,023 | 0,023 |
| Sadece eşik | 0,011 ± 0,015 | 0,014 ± 0,009 | 0,018 ± 0,011 | 0,022 ± 0,001 | 0,021 ± 0,000 |
| **İnce ayar** | 0,025 ± 0,062 | 0,075 ± 0,041 | 0,068 ± 0,047 | **0,134 ± 0,007** | **0,173 ± 0,020** |
| Sadece B modeli | −0,017 ± 0,045 | 0,019 ± 0,053 | 0,053 ± 0,029 | 0,112 ± 0,018 | 0,139 ± 0,021 |
| SIRS (eşik B'de seçildi) | 0,008 ± 0,009 | 0,008 ± 0,009 | 0,011 ± 0,008 | 0,015 ± 0,000 | 0,015 ± 0,000 |

Bu ne gösteriyor?

- **Sadece eşiği ayarlamak hiçbir şey değiştirmiyor.** Örnek ne kadar büyük olursa olsun skor 0,011–0,022'de kalıyor. Sorun alarm çizgisinin nereye çekildiği değil, modelin hastaları nasıl *sıraladığı*: A modelinin B'deki AUROC'u 0,709.
- **Yeterli veriyle ince ayar işe yarıyor.** B'den 5.000 hastadan itibaren (yaklaşık 190 sepsis hastası) tekrarlar arasında tutarlı: **0,134 ± 0,007**. 10.000 hastayla **0,173**'e çıkıyor; bu, aynı modelin kendi hastanesindeki skorunun (0,149) üstünde. İlk tekrarda uyarlamasız modele göre kazanç +0,132 [+0,094, +0,169].
- **~2.500 hastanın altında sonuç şansa bağlı.** İnce ayarın skoru tekrarlar arasında ±0,04–0,06 oynuyor ve bazen uyarlamasız modelin bile altına düşüyor. Oysa AUROC 250 hastayla bile 0,709'dan 0,742'ye çıkıyor. Muhtemel darboğaz, birkaç sepsis hastasıyla eşik seçmek.
- **A'nın bilgisini korumak işe yarıyor.** İnce ayar, sadece B ile eğitilen modeli her büyüklükte geçiyor (10.000 hastada 0,173 ve 0,139; Sadece B − İnce ayar = −0,047 [−0,077, −0,015]). Küçük örneklerde sıfırdan B modeli, hiçbir şey yapmamaktan bile kötü.

**Pratik çıkarım:** Bu model yeni bir hastanede olduğu gibi kullanılmamalı ve sadece alarm eşiğini ayarlamak yetmez. Yaklaşık **5.000 yerel yoğun bakım hastasıyla (~190'ı sepsis)** ince ayar yapılınca, model kendi hastanesindeki seviyeye geri dönüyor.

---

## Mühendislik sorunları ve çıkarılan dersler

| Sorun | Çözüm | Ders |
|---|---|---|
| 40.000 dosyalık indirme %68'de sessizce dondu (zaman aşımı yoktu) | Dosya başına önbellek, kısa zaman aşımı, tekrar deneme turları, dosya listesinin diske kaydedilmesi | Uzun işler yarıda kalınca devam edebilmeli |
| LightGBM'in C++ çekirdeği "Masaüstü" (Türkçe karakter) içeren bir yola yazamadı | Modeller metne çevrilip Python ile yazılıyor | Windows'ta ASCII dışı karakterler bazı yerel kütüphaneleri bozabilir |
| Ölçüm sayıları en iyi özellikler gibi göründü | Geçen süreye bölündü; sinyalin çoğu kayboldu | Güçlü görünen bir özelliğin gerçekte neyi temsil ettiğini sorgula |
| Zaman özelliklerini çıkarmak skoru çok az düşürdü | Tek tek alarmlara SHAP ile bakınca %40'ının hâlâ yatış süresine dayandığı görüldü | Toplam skor ile tahmin bazlı açıklamalar farklı hikâyeler anlatabilir |
| Tek eğitim "Transformer daha iyi genelleşiyor" dedi | Bootstrap güven aralıkları ve üç tohum: fark ayırt edilemiyor | Tek bir çalıştırmadan sonuç çıkarma |
| Panel ve rapor "zamanında yakalanan" oranını farklı gösterdi (%25 ve %80) | Tüm kodda tek, ortak bir tanım | Bir metrik, tek tanım |
| PowerShell 5.1'de tırnak içeren bir commit mesajı sessizce başarısız oldu | Commit mesajları dosyadan veriliyor (`git commit -F`) | Her commit'i `git log` ile doğrula |

---

## Tasarım kararları

| Karar | Neden |
|---|---|
| Hasta bazlı bölme | Aynı hastanın saatleri hem eğitimde hem testte olursa model hastaları ezberler |
| Doğruluk yerine resmi utility | "Hiç alarm verme" stratejisi %98 doğruluk alır; utility ise zamanında alarmı ödüllendirir |
| A'da eğit, B'de test et | Gerçek kullanım farklı bir hastane demek; dürüst sınav budur |
| Sadece nedensel özellikler, testlerle doğrulanmış | Gerçek bir yoğun bakım modeli geleceği göremez |
| Önce klinik kurallar | Bir modelin "iyi" olması, klinisyenlerin zaten kullandığı yöntemlere göre anlam kazanır |
| "Zaman bilgisi olmayan" bir model | Modelin yatış süresine ne kadar yaslandığını ölçer |
| Her alarm için SHAP | Skor tek başına bir modelin neden işe yaradığını söylemez |
| Bootstrap ve çoklu tohum | 0,01'lik farkların gerçek mi gürültü mü olduğunu ayırır |
| Ham veri ve modeller Git'e girmez | Veri lisansı (ODbL) ve boyut; script'ler her şeyi yeniden üretir |
| Veri bölmeleri Git'te | Her deney tam olarak aynı hastalarla yapılır |

---

## Yoğun bakım paneli

```bash
streamlit run app/panel.py
```

Panel `http://localhost:8501` adresinde açılır ve üç sekmeden oluşur:

| Sekme | İçerik |
|---|---|
| 🩺 **Hasta takibi** | Test setindeki bir hastanın yoğun bakım sürecini saat saat oynatır: vital bulgular, risk skoru, alarmlar, gerçek sepsis anı ve seçilen saatte riskin arkasındaki SHAP gerekçeleri. Model (tam / zaman bilgisi yok), alarm kuralı (ham / 3 saatlik ortalama) ve veri seti (iç test / B hastanesi) değiştirilebilir; hastalar sonuca göre filtrelenebilir (zamanında yakalanan, kaçırılan, yanlış alarm alan...). |
| 📊 **Model karşılaştırması** | Tüm modellerin skorları, alarm kuralları ve özet grafikler |
| ℹ️ **Proje hakkında** | Veri, yöntem, bulgular ve sınırlılıklar |

Panel için önce 8, 10 ve 13. adımların çalıştırılmış olması gerekir; bir dosya eksikse panel hangi script'in çalıştırılacağını söyler.

---

## Kurulum

Python 3.10+ yeterli; GPU gerekmez, her şey normal bir laptopta çalışır.

```bash
git clone https://github.com/betulaltunyuva/SepsisAI.git
cd SepsisAI
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> [!TIP]
> Proje OneDrive ya da Dropbox gibi senkronize edilen bir klasördeyse sanal ortamı bu klasörün dışında oluşturmak daha iyi olur; aksi halde binlerce kütüphane dosyası senkronize edilmeye çalışılır.

### Analiz hattı

Tüm script'ler sabit bir rastgele tohum kullanır ve aynı sonuçları yeniden üretir.

<details>
<summary><b>22 adımın tamamını göster</b></summary>

<br>

| Adım | Komut | Ne yapar | Süre |
|:---:|---|---|:---:|
| 1 | `python scripts/01_download_data.py` | ~40.000 hasta dosyasını indirir (kaldığı yerden devam eder) | ~1 sa |
| 2 | `python scripts/02_build_parquet.py` | Tek tabloda birleştirir → `data/processed/sepsis.parquet` | 1 dk |
| 3 | `python scripts/03_eda.py` | Keşif analizi → `reports/01_kesif_analizi.md` | 1 dk |
| 4 | `python scripts/04_make_splits.py` | Hasta bazlı bölmeler → `splits/` | sn |
| 5 | `python scripts/05_baselines.py` | Klinik kural referansları → `reports/02_degerlendirme.md` | sn |
| 6 | `python scripts/06_build_features.py` | 194 saatlik özellik → `data/processed/features.parquet` | 1 dk |
| 7 | `python scripts/07_feature_signal.py` | Özelliklerin tek başına sinyali → `reports/03_ozellikler.md` | 2 dk |
| 8 | `python scripts/08_train_models.py` | Lojistik regresyon ve LightGBM, üç düzende | 7 dk |
| 9 | `python scripts/09_report_models.py` | → `reports/04_modeller.md` | sn |
| 10 | `python scripts/10_train_deep.py` | GRU ve nedensel Transformer | 35 dk |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_derin_ogrenme.md` | sn |
| 12 | `python scripts/12_explain_shap.py` | SHAP → `reports/06_aciklanabilirlik.md` | 3 dk |
| 13 | `python scripts/13_alarm_policy.py` | Alarm kuralları → `reports/06_alarm_dengesi.md` | 3 dk |
| 14 | `python scripts/14_robustness.py` | Tohum değişkenliği ve bootstrap güven aralıkları | 30 dk |
| 15 | `python scripts/15_final_report.py` | Final raporu → `reports/08_sonuclar.md` | sn |
| 16 | `python scripts/16_readme_figures.py` | README grafikleri (İngilizce ve Türkçe) → `reports/figures/readme/` | 2 dk |
| 17 | `python scripts/17_truncation_robust.py` | Kısayolun etkisi: zaman ufukları, saat katmanlı AUROC, bootstrap | 3 dk |
| 18 | `python scripts/18_report_truncation.py` | → `reports/09_kisayol_etkisi.md` | sn |
| 19 | `python scripts/19_shortcut_free_training.py` | Kısayolsuz LightGBM sürümleri, 3 tohum, 2 düzen | 18 dk |
| 20 | `python scripts/20_report_shortcut_free.py` | → `reports/10_kisayolsuz_egitim.md` | sn |
| 21 | `python scripts/21_hospital_adaptation.py` | Hastaneye uyarlama: 4 strateji × 6 örnek büyüklüğü × 5 tekrar | 6 dk |
| 22 | `python scripts/22_report_adaptation.py` | → `reports/11_hastaneye_uyarlama.md` | sn |

16. adım, 13, 14, 17, 19 ve 21. adımların sonuçlarını kullanır.

</details>

### Testler

```bash
pytest tests
```

29 test şunları doğrular:
- Vektörel utility skorunun **resmi PhysioNet koduyla birebir aynı** sonucu verdiğini
- Özelliklerin ve dizi modellerinin (GRU, Transformer) **gelecekten ya da başka hastalardan bilgi kullanmadığını**
- Bootstrap güven aralıklarının tutarlılığını
- Panelin hatasız açıldığını (veri yoksa bu testler atlanır)

---

## Proje yapısı

```
SepsisAI/
├── app/panel.py              Streamlit yoğun bakım paneli
├── scripts/                  sırayla çalışan adımlar (01–22)
├── src/sepsisai/
│   ├── config.py             yollar, değişken listeleri, tohum
│   ├── features.py           194 nedensel özellik + okunur adlar (TR/EN)
│   ├── sequences.py          derin modeller için hasta dizileri
│   ├── deep.py               GRU ve nedensel Transformer
│   ├── deep_training.py      dizi modellerinin eğitim döngüsü
│   ├── modeling.py           LightGBM eğitimi ve yükleme, SHAP
│   ├── metrics.py            utility skoru, alarm yükü metrikleri
│   └── stats.py              bootstrap güven aralıkları
├── tests/                    29 test
├── reports/                  11 rapor, grafikler, sonuç dosyaları
├── splits/                   hasta bazlı bölmeler (her deneyde aynı hastalar)
├── paper/                    araştırma makalesi taslağı (İngilizce)
├── PROJE_DURUMU.md           proje günlüğü, kararlar ve yol haritası
└── data/, models/            veri ve eğitilmiş modeller (Git'e girmez, script'lerle üretilir)
```

### Kullanılan teknolojiler

| Alan | Araçlar |
|---|---|
| Veri | pandas, NumPy, PyArrow (Parquet) |
| Makine öğrenmesi | scikit-learn, LightGBM |
| Derin öğrenme | PyTorch (GRU, Transformer) |
| Açıklanabilirlik | TreeSHAP (LightGBM) |
| Görselleştirme ve arayüz | Matplotlib, Seaborn, Plotly, Streamlit |
| Test | pytest, Streamlit AppTest |

---

## Raporlar

| | Rapor | İçerik |
|:---:|---|---|
| 1 | [Keşif analizi](reports/01_kesif_analizi.md) | Veri boyutu, eksik veri, sepsisin başlama zamanı |
| 2 | [Değerlendirme düzeni](reports/02_degerlendirme.md) | Utility skoru, bölmeler, klinik kurallar |
| 3 | [Özellik mühendisliği](reports/03_ozellikler.md) | 194 özellik ve taşıdıkları sinyal |
| 4 | [LightGBM ve lojistik regresyon](reports/04_modeller.md) | İlk modeller, hastane değişimi |
| 5 | [GRU ve Transformer](reports/05_derin_ogrenme.md) | Ham dizilerden öğrenen modeller |
| 6 | [Açıklanabilirlik](reports/06_aciklanabilirlik.md) · [Alarm dengesi](reports/06_alarm_dengesi.md) | SHAP, kısayol bulgusu, alarm kuralları |
| 8 | [**Sonuçlar**](reports/08_sonuclar.md) | Güven aralıkları, karşılaştırmalar, sınırlılıklar |
| 9 | [**Kısayolun etkisi**](reports/09_kisayol_etkisi.md) | Zaman ufukları, saat katmanlı AUROC, dürüst skorlar |
| 10 | [**Kısayola dayanamayan eğitim**](reports/10_kisayolsuz_egitim.md) | Dört LightGBM sürümü, 3 tohum, B hastanesine taşınma |
| 11 | [**Hastaneye uyarlama**](reports/11_hastaneye_uyarlama.md) | Eşik, ince ayar, sadece B modeli; ne kadar yerel veri gerekiyor |
| 📝 | [**Makale taslağı (İngilizce)**](paper/SepsisAI_paper.md) | Tüm bulguların kısa bir araştırma makalesi olarak yazılmış hali |
| | [**Proje durumu ve yol haritası**](PROJE_DURUMU.md) | Yapılanlar, kararlar, sonraki adımlar |

---

## Sınırlılıklar

- **Sadece iki hastane:** Dış doğrulama tek bir görülmemiş hastaneyle (B) yapıldı.
- **Kayıtların kesilmesi:** Tam kayıt skorları iyimser. İlk 48 saatte LightGBM 0,451 yerine 0,234 alıyor, hiç görülmemiş hastanede ise SIRS'ten ayırt edilemiyor ([9. aşama](#9-kısayolun-etkisini-ölçmek)).
- **Yeni bir hastane yerel veri gerektiriyor:** Uyarlama yapılmadan B hastanesinin ilk 48 saatinde hiçbir model SIRS'ten belirgin şekilde iyi değil ([10. aşama](#10-kısayola-dayanamayan-eğitim)); ince ayarın güvenilir olması için yaklaşık 5.000 yerel hasta gerekiyor ([11. aşama](#11-hastaneye-uyarlama)). Sadece bir yeni hastane test edildi.
- **Etiket tanımı:** `SepsisLabel`, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; hasta başındaki gerçek tanı zamanı farklı olabilir.
- **Erken ilk alarmlar:** Sepsis hastalarının %57'sinde ilk alarm sepsisten 12 saatten daha önce geliyor.
- **Sınırlı ayar:** Sistematik bir hiperparametre araması yapılmadı.
- **Prospektif değil:** Model, gerçek zamanlı bir yoğun bakımda klinisyenlerle birlikte test edilmedi.

---

## Yol haritası

- [x] **Kayıt kesilmesinden etkilenmeyen değerlendirme:** zaman ufukları ve saat katmanlı AUROC ([9. aşama](#9-kısayolun-etkisini-ölçmek))
- [x] **Kısayola dayanamayan eğitim:** dört sürüm, üç tohum; taşınmayı düzeltmiyor ([10. aşama](#10-kısayola-dayanamayan-eğitim))
- [x] **Hastaneye uyarlama:** ~5.000 yerel hastayla ince ayar işe yarıyor; sadece eşik ayarı yaramıyor ([11. aşama](#11-hastaneye-uyarlama))
- [ ] ⭐ **Daha az veriyle uyarlama:** Daha kararlı eşik seçimi (ör. çapraz doğrulama), daha temkinli ince ayar ve yerel veri biriktikçe sürekli güncellenen bir model
- [ ] **Daha iyi alarm zamanlaması:** Zamanlamayı hedefleyen bir kayıp fonksiyonu ya da "sepsise kaç saat var" tahmini (time-to-event / survival modeli) ile çok erken alarmları azaltmak
- [ ] **Alt grup analizi:** Yaş, cinsiyet ve yoğun bakım ünitesine göre performans (adalet)
- [ ] **Kalibrasyon:** Risk skorlarını güvenilir olasılıklara çevirmek; kalibrasyon eğrileri ve karar eğrisi analizi
- [ ] **Hiperparametre araması** (Optuna) ve tohum toplulukları
- [ ] **MIMIC-IV / eICU üzerinde dış doğrulama**
- [ ] **Panel:** Canlı veri akışı simülasyonu, gerekçelerin sade cümlelerle anlatılması, küçük bir örnek hasta setiyle herkese açık demo
- [ ] **Sürekli entegrasyon:** Her push'ta testlerin GitHub Actions ile otomatik çalışması

---

## Veri ve kaynak

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): İki hastaneden 40.336 anonim yoğun bakım hastası, saatlik 40 değişken (8 vital bulgu, 26 laboratuvar değeri, 6 demografi ve yatış bilgisi). Veri **Open Data Commons Open Database License (ODbL)** ile lisanslıdır ve bu depoda bulunmaz; 1. adım veriyi PhysioNet'ten indirir.

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217.

---

## Geliştirici

**Betül ALTUNYUVA**
