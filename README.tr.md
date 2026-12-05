<div align="center">

<img src="assets/banner_tr.svg" alt="SepsisAI: yoğun bakımda sepsisi klinik tanıdan saatler önce tahmin etmek" width="100%">

<br>
<br>

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2a78d6?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20·%20Transformer-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-a%C3%A7%C4%B1klamalar-6250d6?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-panel-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
[![Testler](https://img.shields.io/github/actions/workflow/status/betulaltunyuva/sepsis-ai/tests.yml?branch=main&style=for-the-badge&label=testler&logo=githubactions&logoColor=white)](https://github.com/betulaltunyuva/sepsis-ai/actions/workflows/tests.yml)
[![Lisans](https://img.shields.io/badge/lisans-MIT-1baf7a?style=for-the-badge)](LICENSE)
![Veri](https://img.shields.io/badge/veri-PhysioNet%202019-52514e?style=for-the-badge)

**[📖 Hakkında](#-proje-hakkında)** · **[📊 Sonuçlar](#-sonuçlar)** · **[🔍 Hikâye](#-dört-grafikte-hikâye)** · **[🧪 Neler yapıldı](#-neler-yapıldı)** · **[🩺 Panel](#-yoğun-bakım-paneli)** · **[🚀 Kurulum](#-kurulum)** · **[🪪 Model kartı](MODEL_CARD.tr.md)**

**🇬🇧 [English](README.md)** · 🇹🇷 Türkçe

<br>

<img src="assets/demo_tr.gif" alt="Test setindeki bir hastanın saat saat tekrar oynatılması: risk skoru klinik sepsisten 6 saat önce alarm eşiğini geçiyor" width="760">

<sub>Test setindeki bir hasta saat saat oynatılıyor. Modelin risk skoru, klinik sepsis anından (kırmızı çizgi) <b>6 saat önce</b> alarm eşiğini geçiyor;<br>sağdaki kart her saatte riskin arkasındaki SHAP gerekçelerini gösteriyor. <code>scripts/23_readme_demo.py</code> ile üretildi.</sub>

</div>

<br>

<table align="center">
<tr>
<td align="center" width="20%"><h2>40.336</h2>yoğun bakım hastası<br><sub>1,55 milyon saatlik kayıt</sub></td>
<td align="center" width="20%"><h2>0,451</h2>LightGBM'in utility'si<br><sub>klinik kuralda 0,083</sub></td>
<td align="center" width="20%"><h2>%83</h2>72. saatte kayıtta kalanların<br>sepsis hastası olma oranı<br><sub>gizli bir kısayol</sub></td>
<td align="center" width="20%"><h2>~5.000</h2>yeni hastaneye uyarlamak<br>için gereken yerel hasta</td>
<td align="center" width="20%"><h2>−%29</h2>3 saatlik ortalamayla<br>daha az alarm<br><sub>aynı utility ile</sub></td>
</tr>
</table>

> [!WARNING]
> Bu proje eğitim ve araştırma amaçlıdır. Klinik karar vermek için kullanılamaz.

---

## 📖 Proje hakkında

**Sepsis**, vücudun bir enfeksiyona verdiği kontrolsüz tepkinin organlara zarar vermesidir ve yoğun bakımdaki başlıca ölüm nedenlerinden biridir. Tedavideki her saatlik gecikme ölüm riskini artırır; ama ilk belirtiler, düzensiz aralıklarla ölçülen onlarca gürültülü sinyalin içinde gizlidir.

SepsisAI, **iki hastaneden gerçek yoğun bakım verisiyle** iki soruya cevap arıyor:

> 1. Bir hastanın sepsise gireceğini, doktorlar fark etmeden **saatler önce**, sadece rutin saatlik ölçümlerden (nabız, tansiyon, ateş, kan tahlilleri) tahmin edebilir miyiz?
> 2. Model **hiç görmediği bir hastanede** de çalışır mı, ve alarm verdiğinde **neden** verdiğini açıklayabilir miyiz?

Proje iyi bir skorda durmadı, kanıtın peşinden gitti:

1. 🏗️ **Kurdu:** Kaldığı yerden devam eden veri indirme, geleceği görmeyen 194 özellik, LightGBM, GRU ve nedensel Transformer; hepsi yarışmanın resmi ölçütüyle değerlendirildi.
2. 🔍 **Açıkladı:** Her alarm SHAP ile incelendi ve **gizli bir kısayol bulundu**: bu veri setinde yoğun bakımda uzun süre kalmak neredeyse sepsis hastası olmak demek.
3. 📉 **Ölçtü:** Kısayolun çalışamadığı ilk 48 saatte skor yarıya iniyor; hiç görülmemiş hastanede ise bütün modeller klinik kural seviyesine düşüyor.
4. 🧪 **Başarısız bir çözümü belgeledi:** Kısayolu öğrenemeyen modeller de başka hastaneye taşınamıyor (olumsuz bir sonuç).
5. 🏥 **İşe yarayanı buldu:** Yeni hastaneden **yaklaşık 5.000 hastayla ince ayar** performansı geri getiriyor; sadece alarm eşiğini ayarlamak ise yetmiyor.
6. 🎯 **Sayıları ve hastaları kontrol etti:** Risk yüzdeleri kendi hastanesinde iyi kalibre, başka hastanede yerel yeniden kalibrasyon gerekiyor; yaş ve cinsiyete göre anlamlı fark yok, ama alarm yükü yoğun bakım tipine göre değişiyor.

---

## ✨ Öne çıkanlar

| | Bulgu | Kanıt |
|:---:|---|---|
| 🏆 | **Makine öğrenmesi klinik tarama kuralını açık ara geçiyor** | LightGBM 0,451, SIRS 0,083 utility; AUROC 0,852 ve 0,642 |
| 🏥 | **Yeni bir hastane ciddi kayıp demek** | A'da eğitilen aynı model: A hastanesinde 0,422, hiç görmediği B'de **0,262** |
| 🔍 | **SHAP veri setindeki bir kısayolu ortaya çıkardı** | 72. saatte kayıtta kalanların %83'ü sepsis hastası; alarmların **%40**'ında en büyük gerekçe "yoğun bakımdaki saat" |
| 📉 | **Tam kayıt skorları iyimser** | İlk 48 saat: 0,451 → **0,234**; B hastanesinde 0,012, SIRS'ten (0,023) iyi değil |
| 💓 | **...ama fizyolojik sinyal gerçek** | Yoğun bakım saati sabit tutulduğunda AUROC **0,79–0,84**; "sadece saat" 0,48–0,56 |
| 🧪 | **Kısayolu kaldırmak taşınmayı düzeltmiyor** | Kısayolsuz dört sürüm, 3 tohum: B'de 0,009–0,036, SIRS 0,023 |
| 🔧 | **Yerel veriyle ince ayar düzeltiyor** | B'nin ilk 48 saati: 0,023 → **0,134** (B'den 5.000 hasta) → **0,173** (10.000); modelin kendi hastanesindeki skorunun (0,149) üstünde |
| 🎯 | **Kendi hastanesinde kalibre, yeni hastanede değil** | İç testte E/O 0,98; B hastanesinde 0,72, eğim 0,66. Yerel yeniden kalibrasyon sayıları düzeltiyor, alarmları değil (utility 0,023 → 0,021) |
| ⚖️ | **Yaş ve cinsiyet farkı yok; yoğun bakım tipi önemli** | B hastanesinde dahili YBÜ 0,178, ünitesi kayıtlı olmayanlar 0,312; AUROC aynı, sepsis olmayanlarda alarm %46 ve %20 |
| 🚦 | **Her üniteye eşit alarm yükü, bedelsiz** | ~1.000 yerel hastayla seçilen ünite eşikleri: B'de üniteler arası yanlış alarm farkı 24 → **3** puan, utility 0,277 → 0,286 |
| 🔔 | **Neredeyse bedelsiz daha az alarm** | 3 saatlik ortalama: yeni alarm **−%29**, utility 0,451 → 0,450 |
| 📏 | **İddialar göz kararı değil, test edildi** | Hasta bazlı bootstrap ve 3 tohum, "Transformer B'de LightGBM'den iyi" sonucunun gürültü olduğunu gösterdi |

<details>
<summary><b>📋 19 bulgunun tamamı ve kanıtları</b></summary>

<br>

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
| 15 | **Kendi hastanesinde iyi kalibre, başkasında değil** | İlk 48 saatte E/O: iç test 0,98, A → A 0,83, A → B 0,72 [0,67, 0,79] (eğim 0,66); B'nin tam kayıtlarında E/O 1,25'e dönüyor (kısayol) |
| 16 | **Yeniden kalibrasyon olasılıkları düzeltiyor, alarmları değil** | B'den 5.000 hastayla Platt: E/O 1,04 ± 0,06, eğim 1,02; utility 0,021 ± 0,002, uyarlama olmadan 0,023 |
| 17 | **Yaş ve cinsiyete göre anlamlı fark yok; B'de yoğun bakım tipi önemli** | Dahili YBÜ 0,178, ünitesi kayıtlı olmayanlar 0,312 (fark 0,134 [0,069, 0,199]); AUROC aynı, fark yanlış alarmlardan (%46 ve %20) |
| 18 | **Asıl sebep ünite alanları değil** | Onlarsız: genel utility değişmiyor (A → B 0,268 → 0,255, tohum oynaması içinde), yanlış alarmlar dahili YBÜ'den cerrahi YBÜ'ye kayıyor, ünite farkı 0,115 → 0,093; tohum 42'deki "anlamlı" iyileşme tekrarlanmadı |
| 19 | **Ünite başına yanlış alarmı eşitlemek yükü dengeliyor** | Her yoğun bakım tipine aynı yanlış alarm oranını veren, B verisiyle seçilen eşikler: fark 24 → 3 puan, utility +0,013 [0,003, 0,022]; utility'yi en yüksek yapan ünite eşikleri işe yaramıyor, A'da seçilen eşikler ters tepiyor |

</details>

---

## 📊 Sonuçlar

<p align="center">
  <img src="reports/figures/readme/tr/results.png" alt="Modellerin utility skorları ve %95 güven aralıkları" width="760">
</p>

Ölçüt, [PhysioNet/CinC 2019 yarışmasının](https://physionet.org/content/challenge-2019/1.0.0/) resmi **normalize utility** skoru. Sepsisten 12 ile 6 saat önce verilen alarmı en yüksek puanla ödüllendirir, geç kalan alarma daha az puan verir; kaçırılan sepsisi ağır, gereksiz alarmı hafif cezalandırır. **1** kusursuz zamanlama, **0** ise hiç alarm vermemenin skorudur.

| Model | İç test | A → A | A → B (görülmemiş hastane) |
|---|:---:|:---:|:---:|
| 🌳 **LightGBM** (194 özellik) | **0,451** <sub>[0,414–0,489]</sub> | **0,422** <sub>[0,374–0,468]</sub> | 0,262 <sub>[0,237–0,290]</sub> |
| 🌳 LightGBM (zaman bilgisi yok) | 0,419 <sub>[0,378–0,458]</sub> | 0,364 <sub>[0,319–0,414]</sub> | 0,240 <sub>[0,215–0,264]</sub> |
| 🧠 Nedensel Transformer | 0,365 <sub>[0,324–0,401]</sub> | 0,380 <sub>[0,329–0,426]</sub> | **0,272** <sub>[0,245–0,299]</sub> |
| 🧠 GRU | 0,369 <sub>[0,328–0,408]</sub> | 0,325 <sub>[0,269–0,373]</sub> | 0,164 <sub>[0,137–0,191]</sub> |
| 📈 Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| 🩺 SIRS (klinik kural) | 0,083 | 0,053 | −0,014 |

<sub>Köşeli parantez: %95 hasta bazlı bootstrap güven aralığı (1.000 çekiliş). <b>İç test:</b> iki hastane karışık, hasta bazlı %70/%15/%15 bölme. <b>A → A / A → B:</b> model sadece A hastanesinde eğitildi; A'nın test hastalarında ve B hastanesinin tamamında ölçüldü. Yarışmanın kazanan skoru (~0,36), üçüncü bir hastaneyi de içeren gizli bir test setinden geldiği için doğrudan karşılaştırılamaz.</sub>

> [!IMPORTANT]
> Bunlar, bu veri setinin standart değerlendirme şekli olan **tam kayıt** skorları. Kayıt uzunluğu kısayolu yüzünden iyimserler: her hastanın ilk 48 saatinde LightGBM iç testte **0,234**, B hastanesinde **0,012** alıyor. Nedeni bir sonraki bölümde.

---

## 🔍 Dört grafikte hikâye

<table>
  <tr>
    <td width="50%"><img src="reports/figures/readme/tr/story_1_shortcut.png" width="410" alt="Yoğun bakım saatine göre kayıtta kalan hastalar arasında sepsis oranı"></td>
    <td width="50%"><img src="reports/figures/readme/tr/story_2_impact.png" width="410" alt="Değerlendirilen zaman ufkuna göre utility"></td>
  </tr>
  <tr>
    <td align="center"><b>① Kısayol</b><br><sub>Sepsis kayıtları sepsisten ~3 saat sonra bitiyor, diğerleri kısa:<br>72. saatte kayıtta kalanların <b>%83</b>'ü sepsis hastası.</sub></td>
    <td align="center"><b>② Etkisi</b><br><sub>Kısayolun çalışamadığı ilk 48 saate bakınca<br>skor yarıya iniyor (<b>0,451 → 0,234</b>).</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="reports/figures/readme/tr/story_3_negative.png" width="410" alt="İlk 48 saatte dört kısayolsuz LightGBM sürümü"></td>
    <td width="50%"><img src="reports/figures/readme/tr/story_4_adaptation.png" width="410" alt="Hastaneye uyarlama: B'den kullanılan hasta sayısına göre utility"></td>
  </tr>
  <tr>
    <td align="center"><b>③ İşe yaramayan çözüm</b><br><sub>Kısayolu öğrenemeyen modeller de görülmemiş<br>hastanede klinik kural seviyesinde kalıyor.</sub></td>
    <td align="center"><b>④ İşe yarayan</b><br><sub>~5.000 yerel hastayla ince ayar B'nin skorunu<br><b>0,023'ten 0,134'e</b> çıkarıyor; sadece eşik ayarı bir şey değiştirmiyor.</sub></td>
  </tr>
</table>

<p align="center"><sub>Grafiklere tıklayınca tam boyutta açılır. Ayrıntılı halleri aşağıdaki aşamalarda; kartlar <code>scripts/24_readme_story.py</code> ile üretilir.</sub></p>

---

## 🧠 Nasıl çalışır?

```mermaid
flowchart LR
    subgraph D [" 📥 Veri "]
        direction TB
        A["PhysioNet 2019<br/>40.336 hasta"] --> B["Tek tablo<br/>1,55 milyon saat"]
        B --> C["Hasta bazlı bölme<br/>iç test · A→A · A→B"]
    end
    subgraph M [" 🤖 Modeller "]
        direction TB
        F["🧮 194 nedensel özellik"] --> G["🌳 LightGBM"]
        E["📈 109 ham saatlik girdi"] --> H["🧠 GRU · Transformer"]
    end
    subgraph V [" 📏 Değerlendirme "]
        direction TB
        I["Utility · bootstrap · 3 tohum"] --> J["🔍 SHAP → kısayol"]
        J --> K["İlk 48 saat skorları"]
        K --> L["🏥 Hastaneye uyarlama"]
        L --> N["🎯 Kalibrasyon · alt gruplar"]
        N --> O["🏷️ Ünite bilgisi testi"]
        O --> P["🚦 Ünite bazında eşik"]
    end
    D --> M --> V
    V --> Q(["🩺 Yoğun bakım paneli"])

    style D fill:#eef5fd,stroke:#2a78d6
    style M fill:#fdf1ea,stroke:#eb6834
    style V fill:#ebf8f2,stroke:#1baf7a
```

---

## 🧪 Neler yapıldı?

Proje **on dört aşamada** geliştirildi. Her aşamanın kendi script'i, yazılı bir raporu ve gerektiğinde testleri var. Ayrıntıları okumak için bir aşamayı açın.

<details>
<summary><b>1 · 🗄️ Veri hattı</b>: ~40.000 hasta dosyasının kaldığı yerden devam eden indirilmesi, 1,55 milyon satırlık tek tablo</summary>

<br>

- **Kaldığı yerden devam eden indirici** (`scripts/01`): Her hasta dosyası diske tek tek kaydedildiği için indirme yarıda kesilirse kaldığı yerden sürer; istekler kısa zaman aşımı ve birkaç tekrar deneme turuyla yapılır.
- **Tek analiz tablosu** (`scripts/02`): Tüm hastalar tek bir Parquet dosyasında birleştirilir (1.552.210 satır × 44 sütun, 16,5 MB).
- **Keşif analizi** (`scripts/03`): Veri boyutu, eksik veri, etiket dengesi ve sepsisin başlama zamanı incelenir.

| | A hastanesi | B hastanesi | Toplam |
|---|:---:|:---:|:---:|
| Hasta | 20.336 | 20.000 | **40.336** |
| Saatlik kayıt | 790.215 | 761.995 | **1.552.210** |
| Sepsis hastası | %8,8 | %5,7 | **%7,3** |

Saatlerin yalnızca **%1,8**'i pozitif etiketli; yani aranan şey samanlıkta iğne gibi. Sepsis başlangıcının medyanı yoğun bakımın 34. saati ve sepsis hastalarının %14,5'inde sepsis ilk 6 saat içinde başlıyor; bu hastalarda modelin öğrenebileceği neredeyse hiç geçmiş yok. Tahlil değerlerinin çoğu saatlerin %90'ından fazlasında eksik:

<p align="center"><img src="reports/figures/readme/tr/missingness.png" alt="Değişken bazında eksik veri" width="520"></p>

</details>

<details>
<summary><b>2 · 📏 Değerlendirme düzeni</b>: resmi ölçüt, hasta bazlı bölmeler ve klinik referanslar, daha hiç model kurmadan</summary>

<br>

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
- **Klinik referanslar** (SIRS, iki bileşenli qSOFA, şok indeksi) modellerin geçmesi gereken çıtayı belirler. A hastanesinde ayarlanan SIRS eşiği B'de saatlerin %26'sında alarm çaldırdı ve skoru sıfırın altına itti: eşikler hastaneden hastaneye taşınmıyor.

</details>

<details>
<summary><b>3 · 🧮 Özellik mühendisliği</b>: her biri yalnızca geçmişten hesaplanan 194 saatlik özellik</summary>

<br>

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

</details>

<details>
<summary><b>4 · 🌳 Gradient boosting</b>: LightGBM ve yeni bir hastanenin bedeli</summary>

<br>

- **Lojistik regresyon** (medyanla doldurma, standartlaştırma, L2 düzenlileştirme): doğrusal bir referans.
- **LightGBM** (öğrenme oranı 0,05, 63 yaprak, özellik ve satır alt örneklemesi, doğrulama AUPRC'sinde erken durdurma). Bir laptop işlemcisinde yaklaşık 40 saniyede eğitiliyor.
- **Zaman bilgisi olmayan LightGBM** (yoğun bakımdaki saat ve ölçüm sayıları çıkarılmış hali): modelin yatış süresine ne kadar yaslandığını ölçmek için.

Üç düzen (iç test, A → A, A → B) iki etkiyi birbirinden ayırıyor: **hastanenin değişmesi** ve **eğitim verisinin küçülmesi**. A'da eğitilen aynı model A ile B arasında 0,16 puan kaybederken verinin yarıya inmesi sadece ~0,03 puana mal oluyor.

<p align="center"><img src="reports/figures/readme/tr/hospital_shift.png" alt="Aynı model: aynı hastane ve hiç görülmemiş hastane" width="620"></p>

</details>

<details>
<summary><b>5 · 🧠 Derin dizi modelleri</b>: ham saatlik veriyle GRU ve nedensel Transformer</summary>

<br>

Elle hazırlanmış özellikler yerine her saat **109 ham girdiyle** temsil ediliyor: 34 değişken için son değer, "bu saatte ölçüldü mü?" maskesi ve son ölçümden geçen sürenin logaritması (GRU-D yaklaşımına benzer şekilde), artı 7 sabit bilgi.

| Model | Mimari |
|---|---|
| **GRU** | doğrusal gömme (128) → 2 katmanlı, tek yönlü GRU (128) → her saat için bir risk logiti |
| **Nedensel Transformer** | doğrusal gömme (64) + öğrenilen konum bilgisi → 2 encoder katmanı, 4 dikkat başlığı, nedensel dikkat maskesi → her saat için bir risk logiti |

Eğitim: saatlik ağırlıklı ikili çapraz entropi, AdamW, benzer uzunluktaki hastaları gruplayan batch'ler, gradyan kırpma ve doğrulama AUPRC'sinde erken durdurma; işlemcide model başına yaklaşık 10 dakika. Testler iki modelin de nedensel olduğunu doğruluyor: gelecek saatleri değiştirmek ya da sona dolgu eklemek, önceki saatlerin çıktısını asla değiştirmiyor.

**Sonuç:** Aynı hastanelerde ikisi de LightGBM'i geçemiyor (0,365–0,369 ve 0,451); LightGBM ile GRU'yu birleştirmek de işe yaramadı (0,422). Bu veri boyutunda özellik mühendisliği hâlâ belirleyici.

</details>

<details>
<summary><b>6 · 🔍 Açıklanabilirlik</b>: her alarma SHAP ve ortaya çıkan kısayol</summary>

<br>

60.000 rastgele test saati ve tüm alarm saatleri için kesin **TreeSHAP** değerleri hesaplandı (LightGBM'in kendi uygulaması).

<p align="center"><img src="reports/figures/readme/tr/shap.png" alt="SHAP özellik önemi" width="560"></p>

En güçlü gerçek sinyal, bir tahlilin **en son ne zaman istendiği**: yakın zamanda FiO2 ya da laktat ölçülmüş olması riski artırıyor. Model aslında klinisyenin şüphesini okuyor. Ama tam modelin alarmlarının **%40'ında** en büyük tek gerekçe "yoğun bakımdaki saat"ti. Bu, veriye daha yakından bakmayı gerektirdi:

<p align="center"><img src="reports/figures/readme/tr/shortcut.png" alt="Kayıtta kalan hastalar arasında sepsis oranı" width="620"></p>

- Sepsis hastalarının kaydı **sepsis anından en fazla ~3 saat sonra bitiyor** (hastaların %64'ünde tam 3 saat, %27'sinde 2 saat sonra). Bu, utility skorunun penceresinin tam bittiği yer.
- **Sepsis olmayan hastaların kayıtlarının %99,4'ü 60 saatten kısa.**
- Sonuç olarak **72. saatte hâlâ kayıtta olan hastaların %83'ü sepsis hastası**; "yoğun bakımda uzun süredir yatıyor olmak" güçlü bir sinyale dönüşüyor.

Bu bir sızıntı değil, çünkü model bir kaydın ne zaman biteceğini göremez. Ama veri setinin nasıl oluşturulduğundan kaynaklanan bir özellik ve gerçek bir yoğun bakımda geçerli olmaz. Zaman bilgisi olmayan model ise klinik olarak anlamlı gerekçelerle alarm veriyor (FiO2 ve laktat ölçümü, ateş, SIRS); bunun bedeli 0,03 puan. Zaman özelliklerini çıkarınca skorun az düşmesi bu durumu gizlemişti; ancak tek tek alarmlara bakınca ortaya çıktı.

</details>

<details>
<summary><b>7 · 🔔 Alarm yükü</b>: hemşirenin gerçekte duyduğu</summary>

<br>

Utility saatleri sayar, ama hemşireler **alarmları** duyar. Bu yüzden klinik açıdan anlamlı metrikler eklendi: sepsis hastalarından ideal pencerede alarm alanların oranı, sepsis olmayan hastalardan en az bir yanlış alarm alanların oranı ve hasta-günü başına yeni alarm sayısı.

<table>
<tr>
<td width="45%"><img src="reports/figures/readme/tr/alarms.png" alt="Alarm dengesi"></td>
<td width="55%">

| Kural (iç test) | Utility | Yakalanan | Yanlış alarm | Günlük alarm |
|---|:---:|:---:|:---:|:---:|
| Ham skor | 0,451 | %82 | %30 | 0,47 |
| **3 saatlik ortalama** | **0,450** | %80 | %28 | **0,33** |
| 3 saat üst üste | 0,438 | %80 | %28 | 0,32 |
| Yanlış alarm ≤ %20 | 0,407 | %72 | %19 | 0,32 |
| Yanlış alarm ≤ %10 | 0,321 | %56 | %9 | 0,19 |

</td>
</tr>
</table>

Skoru 3 saat boyunca yumuşatmak, kesik kesik çalan alarmları birleştiriyor: **aynı utility ile %29 daha az alarm**. Yanlış alarmı sınırlamanın ise kaçırılan hastalar açısından gerçek bir bedeli var; bu dengeyi seçmek klinisyenlerin kararı. Sepsis hastalarının %57'sinde ilk alarm sepsisten 12 saatten daha önce geliyor.

</details>

<details>
<summary><b>8 · 📐 Sağlamlık</b>: bootstrap güven aralıkları ve farklı tohumlar</summary>

<br>

- **Hasta bazlı, eşleştirilmiş bootstrap** (1.000 çekiliş): Her skora %95 güven aralığı hesaplandı; model farkları aynı yeniden örneklenmiş hastalar üzerinde test edildi.
- **Farklı tohumlar:** A'da eğitilen LightGBM modelleri ve Transformer üç farklı tohumla (42, 7, 123) yeniden eğitildi.

| Hiç görülmemiş B hastanesinde | 3 tohumun ortalaması | Tohum aralığı | Std |
|---|:---:|:---:|:---:|
| LightGBM | 0,268 | 0,258–0,283 | 0,013 |
| Nedensel Transformer | 0,268 | 0,263–0,272 | 0,005 |
| LightGBM (zaman bilgisi yok) | 0,227 | 0,209–0,240 | 0,016 |

Tek bir eğitim, Transformer'ın başka hastaneye daha iyi genelleştiğini düşündürmüştü (0,272 ve 0,262). Güven aralıkları ve tohumlarla bakınca fark **ayırt edilemiyor** (+0,010 [−0,007, +0,026]). Transformer hastane değişince anlamlı olarak daha az kaybediyor, ama bunun tek sebebi A hastanesinde zaten daha düşük başlaması.

</details>

<details>
<summary><b>9 · 📉 Kısayolun etkisini ölçmek</b>: ilk 48 saat skorları ve saat katmanlı AUROC</summary>

<br>

Eğitilmiş modellere dokunulmadı; sadece değerlendirme değişti (`scripts/17`, rapor: [`09_shortcut_impact.md`](reports/09_shortcut_impact.md)):

1. **Zaman ufku:** Her hastanın sadece ilk *H* saati değerlendirildi (24, 36, 48, 60 saat ve tam kayıt). Eşik her ufukta doğrulama setinin aynı ufkunda yeniden seçildi. İlk 48 saatte sepsis olmayan hastalar da hâlâ kayıtta olduğu için kısayol çalışamaz.
2. **Saat katmanlı AUROC:** Ayırt etme gücü, aynı yoğun bakım saati dilimindeki saatler arasında ölçüldü. Böylece "hasta kaç saattir yatıyor" bilgisi nötrleşiyor. Karşılaştırma için sadece saati bilen bir skor kullanıldı.
3. **Eşleştirilmiş bootstrap** (1.000 çekiliş), 48 saatlik ufukta.

<p align="center"><img src="reports/figures/readme/tr/truncation_horizon.png" alt="Değerlendirilen ufka göre utility" width="680"></p>

| İlk 48 saat | İç test | A → B |
|---|:---:|:---:|
| LightGBM | 0,234 <sub>[0,174–0,288]</sub> | 0,012 <sub>[−0,017–0,042]</sub> |
| LightGBM (zaman bilgisi yok) | 0,212 <sub>[0,141–0,269]</sub> | **0,049** <sub>[0,020–0,076]</sub> |
| Nedensel Transformer | 0,102 <sub>[0,049–0,147]</sub> | 0,024 <sub>[−0,006–0,051]</sub> |
| GRU | 0,162 <sub>[0,105–0,215]</sub> | −0,027 <sub>[−0,056–0,002]</sub> |
| SIRS (klinik kural) | 0,008 <sub>[−0,005–0,023]</sub> | 0,023 <sub>[0,014–0,035]</sub> |

<p align="center"><img src="reports/figures/readme/tr/truncation_stratified.png" alt="Yoğun bakım saati dilimlerinde AUROC" width="680"></p>

- **İç test skorunun yaklaşık yarısı değerlendirme düzeninden geliyor.** LightGBM 0,451'den 0,234'e iniyor. Bunun hepsi modelin kısayolu değil: zamanı hiç bilmeyen SIRS de tam kayıtta 0,008'den 0,083'e çıkıyor, çünkü 60. saatten sonra kayıtta neredeyse sadece sepsis hastaları kalıyor ve geç verilen hemen her alarm doğru sayılıyor.
- **Fizyolojik sinyal gerçek.** Saat sabit tutulduğunda LightGBM'in AUROC'u ilk 48 saatin her diliminde 0,79–0,84; "sadece saat" ise 0,48–0,56. Zor olan, utility'nin ödüllendirdiği *zamanlama*; özellikle yoğun bakıma yattıktan kısa süre sonra sepsis gelişen hastalarda.
- **Hiç görülmemiş hastanede dürüst skor, klinik kurala yakın.** B'nin ilk 48 saatinde LightGBM, SIRS'ten ayırt edilemiyor (−0,012 [−0,041, +0,018]); tam kayıttaki 0,262'lik skorunun neredeyse tamamı 60. saatten sonra geliyor.
- **Ayakta kalmayan tek tohumlu bir sonuç.** Tohum 42 ile eğitilen zaman bilgisi *olmayan* model B'de tam modelden anlamlı şekilde iyi görünüyordu (+0,037 [+0,022, +0,053]). 10. aşamada ikisi de üç tohumla yeniden eğitildi ve fark tutarlı çıkmadı: bootstrap aralıkları test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez.

</details>

<details>
<summary><b>10 · 🧪 Kısayola dayanamayan eğitim</b>: dört sürüm, üç tohum, olumsuz bir sonuç</summary>

<br>

Modellerin B hastanesinde başarısız olmasının sebebi kısayolsa, kısayolu *öğrenemeyen* modeller başka hastaneye daha iyi taşınmalı. Bunu test etmek için dört LightGBM sürümü, her biri üç tohumla eğitildi (`scripts/19`, rapor: [`10_shortcut_free_training.md`](reports/10_shortcut_free_training.md)). İlk 48 saatle eğitilen modeller, kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmez.

| İlk 48 sa, 3 tohumun ortalaması ± std | Özellik | İç test | A → A | A → B |
|---|:---:|:---:|:---:|:---:|
| Tam kayıt, tüm özellikler (mevcut) | 194 | 0,220 ± 0,012 | 0,172 ± 0,009 | 0,027 ± 0,024 |
| Tam kayıt, zaman bilgisi yok | 168 | 0,202 ± 0,014 | 0,149 ± 0,012 | 0,036 ± 0,016 |
| **İlk 48 sa ile eğitim** | 194 | 0,216 ± 0,016 | 0,149 ± 0,004 | 0,020 ± 0,010 |
| **İlk 48 sa ile eğitim, zaman bilgisi yok** | 168 | 0,201 ± 0,005 | 0,149 ± 0,015 | 0,009 ± 0,010 |
| SIRS (klinik kural) | | 0,008 | 0,001 | 0,023 |

<p align="center"><img src="reports/figures/readme/tr/shortcut_free.png" alt="Kısayola dayanamayan eğitim" width="680"></p>

- **Kısayolu kaldırmak taşınmayı düzeltmiyor.** B hastanesinde bütün sürümler klinik kural seviyesinde kalıyor ve aralarındaki farklar tohumdan tohuma oynamadan büyük değil. B'deki zorluğun sebebi muhtemelen hastanelerin kendi farkları (hasta profili, ölçüm alışkanlıkları; örneğin EtCO2 A'da hiç ölçülmemiş).
- **Aynı hastanede neredeyse bedelsiz.** İlk 48 saatle eğitilen model iç testte mevcut modelle aynı sonucu veriyor (0,216 ve 0,220), ama zamana daha az yaslanıyor: SHAP'te zaman özelliklerinin payı %9,1'den %6,7'ye iniyor, "yoğun bakımdaki saat" en önemli beş özellikten çıkıyor ve yerine BUN, kreatinin ve şok indeksi giriyor. Bu da onu gerçek kullanım için daha savunulabilir bir aday yapıyor.
- **Tek tohumlu sonuçlar yanıltabilir.** Tohum 42 ile yapılan bootstrap, "İlk 48 sa ile eğitim"in B'de anlamlı şekilde daha iyi olduğunu söylüyordu (+0,020 [+0,003, +0,036]); üç tohumun ortalamasında sıralama tersine dönüyor (0,020 ve 0,027).

</details>

<details>
<summary><b>11 · 🏥 Hastaneye uyarlama</b>: yeni bir hastanede modeli ne kadar yerel veri düzeltir?</summary>

<br>

(`scripts/21`, rapor: [`11_hospital_adaptation.md`](reports/11_hospital_adaptation.md))

- B hastanesinin 20.000 hastası, sepsis oranı korunarak ikiye ayrıldı: bir **uyarlama havuzu** ve hiçbir uyarlama adımında dokunulmayan 10.000 hastalık bir **B test seti**.
- Havuzdan **250 ile 10.000** arasında hastalık örnekler çekildi; her büyüklük farklı hastalarla **5 kez** tekrarlandı.
- Başlangıç modeli: 10. aşamada A'da eğitilen "ilk 48 sa ile eğitim" LightGBM'i. Tüm eğitim, eşik seçimi ve değerlendirme her hastanın ilk 48 saatinde yapıldı.

| Strateji | Ne yapılıyor |
|---|---|
| Uyarlama yok | A modeli, A'nın doğrulama setinde seçilen eşikle (bugünkü durum) |
| Sadece eşik | Aynı A modeli; eşik B örneğinde yeniden seçiliyor |
| **İnce ayar** | A modeline, B örneğinin %70'iyle 100 yeni ağaç ekleniyor (öğrenme oranı 0,02); eşik kalan %30'da seçiliyor |
| Sadece B modeli | A unutuluyor; B örneğinin %70'iyle sıfırdan model eğitiliyor |
| SIRS | Eşiği B örneğinde seçilen klinik kural |

<p align="center"><img src="reports/figures/readme/tr/adaptation.png" alt="Hastaneye uyarlama" width="680"></p>

| B test seti, ilk 48 sa (5 tekrarın ortalaması ± std) | 250 | 1.000 | 2.500 | 5.000 | 10.000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Örnekteki sepsis hastası | 10 | 37 | 94 | 190 | 375 |
| Uyarlama yok | 0,023 | 0,023 | 0,023 | 0,023 | 0,023 |
| Sadece eşik | 0,011 ± 0,015 | 0,014 ± 0,009 | 0,018 ± 0,011 | 0,022 ± 0,001 | 0,021 ± 0,000 |
| **İnce ayar** | 0,025 ± 0,062 | 0,075 ± 0,041 | 0,068 ± 0,047 | **0,134 ± 0,007** | **0,173 ± 0,020** |
| Sadece B modeli | −0,017 ± 0,045 | 0,019 ± 0,053 | 0,053 ± 0,029 | 0,112 ± 0,018 | 0,139 ± 0,021 |
| SIRS (eşik B'de seçildi) | 0,008 ± 0,009 | 0,008 ± 0,009 | 0,011 ± 0,008 | 0,015 ± 0,000 | 0,015 ± 0,000 |

- **Sadece eşiği ayarlamak hiçbir şey değiştirmiyor.** Sorun alarm çizgisinin nereye çekildiği değil, modelin hastaları nasıl *sıraladığı*: A modelinin B'deki AUROC'u 0,709.
- **Yeterli veriyle ince ayar işe yarıyor.** B'den 5.000 hastadan itibaren (yaklaşık 190 sepsis hastası) tekrarlar arasında tutarlı: **0,134 ± 0,007**. 10.000 hastayla **0,173**'e çıkıyor; bu, aynı modelin kendi hastanesindeki skorunun (0,149) üstünde.
- **~2.500 hastanın altında sonuç şansa bağlı.** Skor tekrarlar arasında ±0,04–0,06 oynuyor; oysa AUROC 250 hastayla bile 0,709'dan 0,742'ye çıkıyor. Muhtemel darboğaz, birkaç sepsis hastasıyla eşik seçmek.
- **A'nın bilgisini korumak işe yarıyor.** İnce ayar, sadece B ile eğitilen modeli her büyüklükte geçiyor (10.000 hastada 0,173 ve 0,139; fark −0,047 [−0,077, −0,015]).

**Pratik çıkarım:** Bu model yeni bir hastanede olduğu gibi kullanılmamalı ve sadece alarm eşiğini ayarlamak yetmez. Yaklaşık **5.000 yerel yoğun bakım hastasıyla (~190'ı sepsis)** ince ayar yapılınca model, kendi hastanesindeki seviyeye geri dönüyor.

</details>

<details>
<summary><b>12 · 🎯 Kalibrasyon ve alt gruplar</b>: "%5 risk" gerçekten %5 mi, ve model herkes için aynı iyi mi?</summary>

<br>

(`scripts/26`, rapor: [`12_calibration_subgroups.md`](reports/12_calibration_subgroups.md))

- **Kalibrasyon:** Ana LightGBM ve "ilk 48 sa ile eğitim" LightGBM'i; iç test, A → A ve A → B. Ölçüler: E/O (ortalama tahmin ÷ gözlenen oran), kalibrasyon eğimi, Brier skoru, ECE ve güvenilirlik eğrileri; hasta bazlı bootstrap güven aralıklarıyla. Kısayol tam kayıttaki kalibrasyonu çarpıttığı için ana sonuçlar her hastanın ilk 48 saatinde.
- **B'de yerel yeniden kalibrasyon:** A modeli, B'den 250–5.000 hastayla (11. aşamayla aynı örnekler) Platt ya da izotonik yöntemle yeniden kalibre edildi; A'nın olasılık eşiği korundu.
- **Alt gruplar:** Yaş, cinsiyet, yoğun bakım tipi (dahili / cerrahi / kayıtlı değil) ve hastane; her grupta %95 güven aralığıyla utility ve ilk 48 saat AUROC'u, ayrıca yanlış alarm ve zamanında yakalama oranları.

<p align="center"><img src="reports/figures/readme/tr/calibration.png" alt="Üç test setinde kalibrasyon eğrileri" width="680"></p>

| Ana LightGBM, ilk 48 sa | E/O [%95 GA] | Eğim [%95 GA] |
|---|:---:|:---:|
| İç test | 0,98 [0,88, 1,12] | 1,05 [0,98, 1,13] |
| A → A (aynı hastane) | 0,83 [0,72, 1,00] | 0,83 [0,73, 0,93] |
| A → B (görülmemiş hastane) | **0,72** [0,67, 0,79] | **0,66** [0,60, 0,73] |

<p align="center"><img src="reports/figures/readme/tr/recalibration.png" alt="B hastanesinde yeniden kalibrasyon" width="680"></p>

<p align="center"><img src="reports/figures/readme/tr/subgroups.png" alt="Alt gruplara göre utility ve AUROC" width="620"></p>

- **Kendi hastanesinde iyi kalibre, başkasında değil.** İç testte model "%5" dediğinde gerçekten yaklaşık %5. B hastanesinde ise riski ~%28 küçümsüyor ve tahminleri fazla uç (eğim 0,66).
- **Kısayol kalibrasyonu da çarpıtıyor.** Aynı model B'nin tam kayıtlarında riski *abartıyor* (E/O 1,25), ilk 48 saatte ise küçümsüyor (0,72).
- **Yeniden kalibrasyon sayıları düzeltiyor, alarmları değil.** B'den 5.000 hastayla Platt yöntemi E/O'yu 1,04 ± 0,06'ya, eğimi 1,02'ye getiriyor; ama utility 0,021'de kalıyor (uyarlama olmadan 0,023). Eşiğin taşınmamasının sebebi kalibrasyon değil, modelin B'nin hastalarını iyi sıralayamaması (AUROC 0,70). Bu, 11. aşamanın "eşiği oynatmak yetmez, ince ayar gerekir" bulgusunu destekliyor.
- **Yaş ve cinsiyete göre anlamlı fark yok.** İç testte en düşük grup 80 yaş üstü (0,371 ve 0,485; fark 0,114 [−0,002, 0,230], sınırda).
- **Alarm yükü yoğun bakım tipine göre değişiyor.** B hastanesinde dahili YBÜ hastalarında utility 0,178, ünitesi kayıtlı olmayanlarda 0,312 (fark 0,134 [0,069, 0,199]); AUROC ise aynı (0,69 ve 0,68). Sepsis olmayan hastaların %46'sı alarm alıyor, diğer grupta %20. Ünite bilgisi modelin girdisi ve A hastanesindeki hastaların yaklaşık yarısında kayıtlı değil; model "ünite kayıtlı değil" durumunu düşük risk gibi öğrenmiş görünüyor (13. aşama bunu test ediyor: alanları çıkarmak farkı kapatmıyor).

**Pratik çıkarım:** Paneldeki risk *yüzdesi* yeni bir hastanede kullanılmadan önce yerel veriyle yeniden kalibre edilmeli (~1.000–5.000 hasta, iki sayının uydurulması). İyi *alarmlar* için ise yine ince ayar gerekiyor.

</details>

<details>
<summary><b>13 · 🏷️ Yoğun bakım ünitesi bilgisi olmadan eğitim</b>: "ünite kayıtlı değil" bir kayıt alışkanlığı kısayolu mu?</summary>

<br>

(`scripts/28`, rapor: [`13_icu_unit_fields.md`](reports/13_icu_unit_fields.md))

12. aşama, B hastanesinde dahili YBÜ hastalarının aynı AUROC'la çok daha fazla yanlış alarm aldığını ve ünite alanlarının (A hastanesindeki hastaların ~%47'sinde kayıtlı değil) modelin girdisi olduğunu göstermişti. Bu aşamada ana LightGBM **`Unit1` ve `Unit2` olmadan** (192 özellik), iki düzende üç tohumla yeniden eğitildi.

<p align="center"><img src="reports/figures/readme/tr/no_unit.png" alt="Ünite bilgisiyle ve onsuz, yoğun bakım tipine göre utility ve yanlış alarm" width="680"></p>

| 3 tohumun ortalaması | İç test | A → B | B, dahili YBÜ | B, ünite kayıtlı değil |
|---|:---:|:---:|:---:|:---:|
| Ünite bilgisiyle | 0,440 | 0,268 | 0,193 | 0,308 |
| Ünite bilgisi olmadan | 0,439 | 0,255 | 0,202 | 0,294 |

- **Ünite bilgisinin genel katkısı neredeyse yok.** Farklar tohumlar arası oynamanın içinde kalıyor.
- **Tekrarlanmayan "anlamlı" bir iyileşme.** Tohum 42'de B'nin dahili YBÜ hastalarında utility +0,037 [0,018, 0,057] arttı; üç tohumda ise 0,178 → 0,174, 0,178 → 0,215 ve 0,224 → 0,216.
- **Yanlış alarmlar üniteler arasında yer değiştiriyor.** Sepsis olmayan hastalarda alarm oranı dahili YBÜ'de %42 → %32, cerrahi YBÜ'de %36 → %48. Ünite içindeki sıralama değişmiyor (dahili YBÜ'de AUROC 0,705 ve 0,701).
- **Ünite farkı daralıyor ama kapanmıyor:** ortalamada 0,115 → 0,093; tohum 42'de hâlâ anlamlı (0,089 [0,024, 0,152]).

**Çıkarım:** Dahili YBÜ farkının asıl sebebi ünite alanları değil. Onları çıkarmak bedelsiz ve modeli daha savunulabilir kılıyor; ama asıl sorun tüm yoğun bakım tiplerine tek bir alarm eşiği uygulanması. Ünite bazında eşik ya da yeniden kalibrasyon daha umut verici bir çözüm.

</details>

<details>
<summary><b>14 · 🚦 Ünite bazında alarm eşiği</b>: Her yoğun bakım tipine ayrı eşik, alarm yükünü dengeleyebilir mi?</summary>

<br>

(`scripts/30`, rapor: [`14_unit_thresholds.md`](reports/14_unit_thresholds.md))

13. aşama, dahili YBÜ farkının muhtemel sebebi olarak tüm yoğun bakım tiplerine tek bir alarm eşiği uygulanmasını göstermişti. Bu aşamada model aynı kalıyor, **sadece eşik değişiyor**. Üç kural karşılaştırıldı: tek eşik (bugünkü durum), utility'yi en yüksek yapan ünite eşikleri ve her ünitede tek eşiğin genel oranıyla **aynı yanlış alarm oranını** veren ünite eşikleri. Eşikler A hastanesinde ya da B'nin 1.000–10.000 hastasında (11. aşamanın uyarlama havuzu) seçildi, B'nin ayrılmış test yarısında, 3 tohumla test edildi.

<p align="center"><img src="reports/figures/readme/tr/unit_thresholds.png" alt="Üç eşik kuralında yoğun bakım tipine göre yanlış alarm ve utility" width="760"></p>

| B hastanesi, 3 tohum ortalaması | Utility | Alarm alan sepsis olmayan hasta: dahili / cerrahi / ünite kayıtlı değil |
|---|:---:|:---:|
| Tek eşik, A'dan | 0,274 | %43 / %35 / %18 |
| Tek eşik, B'nin 10.000 hastasından | 0,277 | %38 / %30 / %14 |
| Ünite bazında, en yüksek utility, B'den | 0,274 | %43 / %26 / %13 |
| **Ünite bazında, eşit yanlış alarm, B'den** | **0,286** | **%30 / %27 / %28** |
| Ünite bazında, eşit yanlış alarm, A'dan | 0,244 | %27 / %69 / %14 |

- **Ünite başına utility'yi en yüksek yapmak işe yaramıyor.** Tohum 42'de fark −0,001 [−0,004, 0,002]; 1.000 yerel hastayla ise zararlı (0,257 ve 0,270). Utility yanlış alarmı çok az cezalandırdığı için bu kural alarmları eşitlemeye çalışmıyor; üstelik her ünitede seçim için daha az veri var.
- **Yanlış alarmları eşitlemek yerel veriyle işe yarıyor.** Üniteler arasındaki fark 24 puandan 3 puana iniyor; genel yanlış alarm oranı ve zamanında yakalama aynı kalıyor. Utility tohum 42'de +0,013 [0,003, 0,022] artıyor ve üç tohumun hepsinde daha yüksek. 1.000 yerel hasta yetiyor.
- **Yerel olmak zorunda.** Aynı kural A'da ayarlanırsa B'de cerrahi YBÜ'nün yanlış alarmlarını ikiye katlıyor (%69).
- **Ünitelerin utility farkı sürüyor** (tohum 42'de 0,197 → 0,201). Aynı yanlış alarm oranında dahili YBÜ'de sepsis daha az zamanında yakalanıyor (%58; diğerlerinde %64 ve %72). Bu bir eşik sorunu değil, model sorunu.
- **Kendi hastanesinde tek eşik en iyisi.** İç testte eşitlemenin bedeli −0,018 [−0,031, −0,006].

**Çıkarım:** Alarm yükünün ünitelere dengesiz dağılması gerçekten tek eşikten geliyor; yeni hastanede adalet odaklı bir kural bunu bedelsiz düzeltiyor: ~1.000 yerel hastayla, her yoğun bakım tipine aynı yanlış alarm oranını veren eşikler seçmek. Seçim verisinde en iyi olan eşik, yeni hastalarda en iyisi değil.

</details>

<details>
<summary><b>🛠️ Mühendislik sorunları ve tasarım kararları</b></summary>

<br>

| Sorun | Çözüm | Ders |
|---|---|---|
| 40.000 dosyalık indirme %68'de sessizce dondu (zaman aşımı yoktu) | Dosya başına önbellek, kısa zaman aşımı, tekrar deneme turları, dosya listesinin diske kaydedilmesi | Uzun işler yarıda kalınca devam edebilmeli |
| LightGBM'in C++ çekirdeği "Masaüstü" içeren bir yola yazamadı | Modeller metne çevrilip Python ile yazılıyor | Windows'ta ASCII dışı karakterler bazı yerel kütüphaneleri bozabilir |
| Ölçüm sayıları en iyi özellikler gibi göründü | Geçen süreye bölündü; sinyalin çoğu kayboldu | Güçlü görünen bir özelliğin gerçekte neyi temsil ettiğini sorgula |
| Zaman özelliklerini çıkarmak skoru çok az düşürdü | Tek tek alarmlara SHAP ile bakınca %40'ının hâlâ yatış süresine dayandığı görüldü | Toplam skor ile tahmin bazlı açıklamalar farklı hikâyeler anlatabilir |
| Tek eğitim "Transformer daha iyi genelleşiyor" dedi | Bootstrap güven aralıkları ve üç tohum: fark ayırt edilemiyor | Tek bir çalıştırmadan sonuç çıkarma |
| Panel ve rapor "zamanında yakalanan" oranını farklı gösterdi (%25 ve %80) | Tüm kodda tek, ortak bir tanım | Bir metrik, tek tanım |

| Karar | Neden |
|---|---|
| Hasta bazlı bölme | Aynı hastanın saatleri hem eğitimde hem testte olursa model hastaları ezberler |
| Doğruluk yerine resmi utility | "Hiç alarm verme" stratejisi %98 doğruluk alır; utility ise zamanında alarmı ödüllendirir |
| A'da eğit, B'de test et | Gerçek kullanım farklı bir hastane demek; dürüst sınav budur |
| Sadece nedensel özellikler, testlerle doğrulanmış | Gerçek bir yoğun bakım modeli geleceği göremez |
| Önce klinik kurallar | Bir modelin "iyi" olması, klinisyenlerin zaten kullandığı yöntemlere göre anlam kazanır |
| Her alarm için SHAP | Skor tek başına bir modelin neden işe yaradığını söylemez |
| Bootstrap ve çoklu tohum | 0,01'lik farkların gerçek mi gürültü mü olduğunu ayırır |
| Ham veri ve modeller Git'e girmez, bölmeler girer | Veri lisansı (ODbL) ve boyut; her deney aynı hastalarla yapılır |

</details>

---

## 🩺 Yoğun bakım paneli

<p align="center">
  <img src="reports/figures/dashboard.png" alt="SepsisAI yoğun bakım paneli" width="720">
  <br><sub>Streamlit paneli, test setindeki bir hastanın yoğun bakım sürecini oynatırken.</sub>
</p>

| Sekme | İçerik |
|---|---|
| 🩺 **Hasta takibi** | Test setindeki bir hastanın sürecini saat saat oynatır: vital bulgular, risk skoru, alarmlar, gerçek sepsis anı ve seçilen saatte riskin arkasındaki SHAP gerekçeleri. Model, alarm kuralı, alarm eşiği (herkese tek eşik ya da her üniteye eşit yanlış alarm veren eşik) ve veri seti değiştirilebilir, yanlış alarmlar yoğun bakım tipine göre görülebilir; hastalar sonuca göre filtrelenebilir (zamanında yakalanan, kaçırılan, yanlış alarm alan...). |
| 📊 **Model karşılaştırması** | Tüm modellerin skorları, alarm kuralları ve özet grafikler |
| ℹ️ **Proje hakkında** | Veri, yöntem, bulgular ve sınırlılıklar |

### ⚡ İki dakikada deneyin (demo modu)

Tam panel, veri setini ve eğitilmiş modelleri gerektirir (yaklaşık bir saatlik indirme ve eğitim). Depoda ayrıca **küçük bir demo paketi** de var ([`demo/`](demo/), 0,5 MB): her sonuç türünden 57 test hastası, tahminleri ve SHAP gerekçeleri önceden hesaplanmış olarak. Tam veri yoksa panel kendiliğinden demo modunda açılır; LightGBM ya da PyTorch gerekmez:

```bash
git clone https://github.com/betulaltunyuva/sepsis-ai.git
cd sepsis-ai
pip install -r app/requirements.txt
streamlit run app/panel.py        # http://localhost:8501 adresinde açılır
```

Üstteki özet metrikler **tüm** test setlerinden hesaplanır, yani raporlarla aynıdır. Paket `python scripts/25_demo_bundle.py` ile yeniden üretilir.

<details>
<summary><b>☁️ Demoyu Streamlit Community Cloud'da yayınlamak</b></summary>

<br>

1. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabıyla giriş yapın.
2. **Create app** → bu depoyu, `main` dalını ve ana dosya olarak `app/panel.py`'yi seçin.
3. **Deploy.** Streamlit Cloud, giriş dosyasının yanındaki `app/requirements.txt`'i kurar; böylece kurulum küçük kalır.

</details>

---

## 🚀 Kurulum

Python 3.11+ yeterli; GPU gerekmez, her şey normal bir laptopta çalışır.

```bash
git clone https://github.com/betulaltunyuva/sepsis-ai.git
cd sepsis-ai
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> [!TIP]
> Proje OneDrive ya da Dropbox gibi senkronize edilen bir klasördeyse sanal ortamı bu klasörün dışında oluşturmak daha iyi olur; aksi halde binlerce kütüphane dosyası senkronize edilmeye çalışılır.

<details>
<summary><b>▶️ Analiz hattını çalıştır (32 adım, sabit tohumlar, her seferinde aynı sonuç)</b></summary>

<br>

| Adım | Komut | Ne yapar | Süre |
|:---:|---|---|:---:|
| 1 | `python scripts/01_download_data.py` | ~40.000 hasta dosyasını indirir (kaldığı yerden devam eder) | ~1 sa |
| 2 | `python scripts/02_build_parquet.py` | Tek tabloda birleştirir → `data/processed/sepsis.parquet` | 1 dk |
| 3 | `python scripts/03_eda.py` | Keşif analizi → `reports/01_exploratory_analysis.md` | 1 dk |
| 4 | `python scripts/04_make_splits.py` | Hasta bazlı bölmeler → `splits/` | sn |
| 5 | `python scripts/05_baselines.py` | Klinik kural referansları → `reports/02_evaluation.md` | sn |
| 6 | `python scripts/06_build_features.py` | 194 saatlik özellik → `data/processed/features.parquet` | 1 dk |
| 7 | `python scripts/07_feature_signal.py` | Özelliklerin tek başına sinyali → `reports/03_features.md` | 2 dk |
| 8 | `python scripts/08_train_models.py` | Lojistik regresyon ve LightGBM, üç düzende | 7 dk |
| 9 | `python scripts/09_report_models.py` | → `reports/04_models.md` | sn |
| 10 | `python scripts/10_train_deep.py` | GRU ve nedensel Transformer | 35 dk |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_deep_learning.md` | sn |
| 12 | `python scripts/12_explain_shap.py` | SHAP → `reports/06_explainability.md` | 3 dk |
| 13 | `python scripts/13_alarm_policy.py` | Alarm kuralları → `reports/07_alarm_burden.md` | 3 dk |
| 14 | `python scripts/14_robustness.py` | Tohum değişkenliği ve bootstrap güven aralıkları | 30 dk |
| 15 | `python scripts/15_final_report.py` | Final raporu → `reports/08_results.md` | sn |
| 16 | `python scripts/16_readme_figures.py` | README grafikleri (İngilizce ve Türkçe) → `reports/figures/readme/` | 2 dk |
| 17 | `python scripts/17_truncation_robust.py` | Kısayolun etkisi: zaman ufukları, saat katmanlı AUROC, bootstrap | 3 dk |
| 18 | `python scripts/18_report_truncation.py` | → `reports/09_shortcut_impact.md` ve grafikleri | sn |
| 19 | `python scripts/19_shortcut_free_training.py` | Kısayolsuz LightGBM sürümleri, 3 tohum, 2 düzen | 18 dk |
| 20 | `python scripts/20_report_shortcut_free.py` | → `reports/10_shortcut_free_training.md` | sn |
| 21 | `python scripts/21_hospital_adaptation.py` | Hastaneye uyarlama: 4 strateji × 6 örnek büyüklüğü × 5 tekrar | 6 dk |
| 22 | `python scripts/22_report_adaptation.py` | → `reports/11_hospital_adaptation.md` | sn |
| 23 | `python scripts/23_readme_demo.py` | Hareketli hasta oynatması (İngilizce ve Türkçe) → `assets/demo*.gif` | 10 sn |
| 24 | `python scripts/24_readme_story.py` | README hikâye kartları (İngilizce ve Türkçe) → `reports/figures/readme/story_*.png` | 10 sn |
| 25 | `python scripts/25_demo_bundle.py` | Panel için demo paketi (57 hasta) → `demo/` | 1 dk |
| 26 | `python scripts/26_calibration_subgroups.py` | Kalibrasyon, B'de yeniden kalibrasyon, bootstrap güven aralıklarıyla alt gruplar | 6 dk |
| 27 | `python scripts/27_report_calibration.py` | → `reports/12_calibration_subgroups.md` ve grafikleri (İngilizce ve Türkçe) | 10 sn |
| 28 | `python scripts/28_no_unit_features.py` | Ünite bilgisi olmadan LightGBM, 3 tohum, 2 düzen | 15 dk |
| 29 | `python scripts/29_report_no_unit.py` | → `reports/13_icu_unit_fields.md` ve grafiği (İngilizce ve Türkçe) | sn |
| 30 | `python scripts/30_unit_thresholds.py` | Ünite bazında üç alarm eşiği kuralı, 3 tohum, B'den 1.000–10.000 yerel hasta | 47 dk |
| 31 | `python scripts/31_report_unit_thresholds.py` | → `reports/14_unit_thresholds.md` ve grafiği (İngilizce ve Türkçe) | sn |
| 32 | `python scripts/32_panel_unit_thresholds.py` | Panel için ünite bazında alarm eşikleri (iki model, iki alarm kuralı); demoya eklemek için ardından 25. adım tekrar çalıştırılır | 1 dk |

16, 23 ve 24. adımlar 13, 14, 17, 19 ve 21. adımların sonuçlarını kullanır; bu yüzden 22. adımdan sonra çalıştırılır. 25. adım demo paketini 06, 08, 13 ve 32. adımların çıktılarından hazırlar, bu yüzden en son çalıştırılır.

</details>

### ✅ Testler

```bash
pytest tests
```

48 test; vektörel utility skorunun **resmi PhysioNet koduyla birebir aynı** sonucu verdiğini, özelliklerin ve dizi modellerinin **gelecekten ya da başka hastalardan bilgi kullanmadığını**, bootstrap güven aralıklarının ve kalibrasyon ölçülerinin tutarlılığını ve panelin hatasız açıldığını doğrular. Testler her push'ta GitHub Actions ile otomatik çalışır; orada tam veri isteyen panel testleri atlanır, panel demo modunda test edilir.

---

## 🗂️ Proje yapısı

<table>
<tr>
<td width="55%" valign="top">

```
SepsisAI/
├── app/panel.py        Streamlit paneli
├── scripts/            analiz hattı, 01–32
├── src/sepsisai/
│   ├── features.py     194 nedensel özellik
│   ├── metrics.py      utility, alarm yükü
│   ├── modeling.py     LightGBM, SHAP
│   ├── deep.py         GRU, Transformer
│   ├── sequences.py    saatlik diziler
│   ├── calibration.py  E/O, eğim, yeniden kalibrasyon
│   ├── subgroups.py    hasta grupları, bootstrap AUROC, ünite eşikleri
│   └── stats.py        bootstrap aralıkları
├── tests/              48 test
├── reports/            14 rapor + grafikler
├── splits/             sabit hasta bölmeleri
├── paper/              makale taslağı (EN + TR)
├── demo/               demo paketi (57 hasta)
└── assets/             banner, demo GIF
```

</td>
<td width="45%" valign="top">

| Alan | Araçlar |
|---|---|
| 🧱 Veri | pandas, NumPy, PyArrow |
| 🌳 Makine öğrenmesi | scikit-learn, LightGBM |
| 🧠 Derin öğrenme | PyTorch |
| 🔍 Açıklanabilirlik | TreeSHAP |
| 📊 Görselleştirme | Matplotlib, Plotly |
| 🩺 Arayüz | Streamlit |
| ✅ Test | pytest, AppTest |

</td>
</tr>
</table>

---

## 📄 Raporlar

Raporlar ve panel İngilizcedir; her rapor kendi script'iyle kayıtlı sonuçlardan üretilir. Makale taslağının Türkçe sürümü de var.

| | Rapor | İçerik |
|:---:|---|---|
| 1 | [Keşif analizi](reports/01_exploratory_analysis.md) | Veri boyutu, eksik veri, sepsisin başlama zamanı |
| 2 | [Değerlendirme düzeni](reports/02_evaluation.md) | Utility skoru, bölmeler, klinik kurallar |
| 3 | [Özellik mühendisliği](reports/03_features.md) | 194 özellik ve taşıdıkları sinyal |
| 4 | [LightGBM ve lojistik regresyon](reports/04_models.md) | İlk modeller, hastane değişimi |
| 5 | [GRU ve Transformer](reports/05_deep_learning.md) | Ham dizilerden öğrenen modeller |
| 6 | [Açıklanabilirlik](reports/06_explainability.md) · [Alarm dengesi](reports/07_alarm_burden.md) | SHAP, kısayol bulgusu, alarm kuralları |
| 8 | [**Sonuçlar**](reports/08_results.md) | Güven aralıkları, karşılaştırmalar, sınırlılıklar |
| 9 | [**Kısayolun etkisi**](reports/09_shortcut_impact.md) | Zaman ufukları, saat katmanlı AUROC, dürüst skorlar |
| 10 | [**Kısayola dayanamayan eğitim**](reports/10_shortcut_free_training.md) | Dört LightGBM sürümü, 3 tohum, B hastanesine taşınma |
| 11 | [**Hastaneye uyarlama**](reports/11_hospital_adaptation.md) | Eşik, ince ayar, sadece B modeli; ne kadar yerel veri gerekiyor |
| 12 | [**Kalibrasyon ve alt gruplar**](reports/12_calibration_subgroups.md) | Kalibrasyon eğrileri, B'de yeniden kalibrasyon, yaş, cinsiyet ve yoğun bakım tipine göre performans |
| 13 | [**Ünite bilgisi**](reports/13_icu_unit_fields.md) | Ünite alanları olmadan yeniden eğitim: genel bedeli ve yoğun bakım tipi farkına etkisi |
| 14 | [**Ünite bazında alarm eşiği**](reports/14_unit_thresholds.md) | Tek eşik mi, her yoğun bakım tipine ayrı eşik mi: utility, alarm dengesi ve gereken yerel veri |
| 📝 | [**Makale taslağı**](paper/SepsisAI_paper.tr.md) · [English](paper/SepsisAI_paper.md) | Tüm bulguların kısa bir araştırma makalesi olarak yazılmış hali |
| 🪪 | [**Model kartı**](MODEL_CARD.tr.md) | Tek sayfada kullanım amacı, performans, kalibrasyon, alt gruplar, bilinen başarısızlık durumları |
| 🗒️ | [**Proje durumu ve yol haritası**](PROJECT_LOG.md) | Yapılanlar, kararlar, sonraki adımlar |

---

## ⚠️ Sınırlılıklar

- **Sadece iki hastane:** Dış doğrulama tek bir görülmemiş hastaneyle (B) yapıldı.
- **Kayıtların kesilmesi:** Tam kayıt skorları iyimser. İlk 48 saatte LightGBM 0,451 yerine 0,234 alıyor, hiç görülmemiş hastanede ise SIRS'ten ayırt edilemiyor.
- **Yeni bir hastane yerel veri gerektiriyor:** Uyarlama yapılmadan B hastanesinin ilk 48 saatinde hiçbir model SIRS'ten belirgin şekilde iyi değil; ince ayarın güvenilir olması için yaklaşık 5.000 yerel hasta gerekiyor ve sadece bir yeni hastane test edildi.
- **Sınırlı adalet analizi:** Veri setinde etnik köken ya da sosyoekonomik bilgi yok; sadece yaş, cinsiyet ve yoğun bakım tipi incelenebildi.
- **Etiket tanımı:** `SepsisLabel`, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; hasta başındaki gerçek tanı zamanı farklı olabilir.
- **Erken ilk alarmlar:** Sepsis hastalarının %57'sinde ilk alarm sepsisten 12 saatten daha önce geliyor.
- **Sınırlı ayar** (sistematik hiperparametre araması yok) ve **prospektif değil** (gerçek zamanlı bir yoğun bakımda test edilmedi).

---

## 🗺️ Yol haritası

<p align="center">
✅ Veri → ✅ Değerlendirme → ✅ Özellikler → ✅ LightGBM → ✅ Derin modeller → ✅ SHAP → ✅ Alarmlar → ✅ Sağlamlık → ✅ Kısayolun etkisi → ✅ Kısayolsuz eğitim → ✅ Hastaneye uyarlama → ✅ Kalibrasyon ve alt gruplar → ✅ Ünite bilgisi testi → ✅ Ünite bazında eşik → ⏳ Sıradaki
</p>

- [ ] ⭐ **Daha az veriyle uyarlama:** Daha kararlı eşik seçimi (ör. çapraz doğrulama), daha temkinli ince ayar ve yerel veri biriktikçe güncellenen bir model
- [ ] **Daha iyi alarm zamanlaması:** Zamanlamayı hedefleyen bir kayıp fonksiyonu ya da "sepsise kaç saat var" tahmini (survival modeli) ile çok erken alarmları azaltmak
- [ ] **Dahili YBÜ'de daha erken yakalama:** Eşit yanlış alarm veren ünite eşikleri alarmları dengeliyor (14. aşama), ama dahili YBÜ'de sepsis hâlâ daha geç yakalanıyor; model tarafında çalışma gerekiyor
- [x] **Panelde ünite bazında eşik:** Tek eşik ya da her üniteye eşit yanlış alarm veren eşik; ünitelere göre yanlış alarm oranları
- [ ] **Karar eğrisi analizi**
- [ ] **Hiperparametre araması** (Optuna) ve tohum toplulukları
- [ ] **MIMIC-IV / eICU üzerinde dış doğrulama**
- [x] **Kalibrasyon:** Kalibrasyon eğrileri, E/O ve eğim, yeni hastane için yerel yeniden kalibrasyon
- [x] **Alt grup analizi:** Yaş, cinsiyet, yoğun bakım tipi ve hastane; bootstrap güven aralıklarıyla
- [x] **Demo modu:** Panel 0,5 MB'lık bir örnekle çalışıyor, Streamlit Community Cloud'a hazır
- [ ] **Panel:** Canlı veri akışı simülasyonu, sade cümlelerle gerekçeler
- [x] **Sürekli entegrasyon:** Testler her push'ta GitHub Actions ile otomatik çalışıyor

---

## 📚 Veri ve kaynak

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): İki hastaneden 40.336 anonim yoğun bakım hastası, saatlik 40 değişken (8 vital bulgu, 26 laboratuvar değeri, 6 demografi ve yatış bilgisi). Veri **Open Data Commons Open Database License (ODbL)** ile lisanslıdır ve bu depoda bulunmaz; 1. adım veriyi PhysioNet'ten indirir.

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217.

Bu projeye kaynak göstermek için GitHub'daki **Cite this repository** düğmesini kullanabilirsiniz ([`CITATION.cff`](CITATION.cff) dosyasından üretilir); yukarıdaki yarışma makalesine de kaynak gösterilmesi rica olunur.

---

## ⚖️ Lisans

Kaynak kod [MIT lisansı](LICENSE) ile paylaşılıyor. PhysioNet verisi bu depoda yer almaz ve kendi ODbL lisansına tabidir; ondan türetilen dosyalar (hasta bölmeleri, sonuç dosyaları, grafikler ve demo animasyonu) yarışmaya atıf yapılarak ODbL ile paylaşılır.

---

## 👩‍💻 Geliştirici

**Betül ALTUNYUVA**

---

<div align="center">
<sub>🩺 SepsisAI, herkese açık ve anonim veriyle yapılmış bir eğitim ve araştırma projesidir. Tıbbi bir cihaz değildir ve klinik kararlarda kullanılamaz.</sub>
</div>
