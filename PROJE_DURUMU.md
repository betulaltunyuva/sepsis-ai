# SepsisAI: Proje Durumu ve Yol Haritası

> **Son güncelleme:** 28 Kasım 2026
> **Durum:** 8 haftalık plan bitti; ardından 9. aşamada kısayolun etkisi ölçüldü. Proje GitHub'da **gizli (private)** bir depoda: https://github.com/betulaltunyuva/SepsisAI. Sıradaki adım: kısayola dayanamayan bir eğitim.

Bu belge, projede şimdiye kadar ne yapıldığını, hangi kararların neden alındığını, yolda çıkan sorunları ve projeyi geliştirmek için sonraki adımları bir arada tutar. Projeye bir süre ara verip döndüğünde ilk okunacak dosya budur.

---

## İçindekiler

1. [Proje bir bakışta](#1-proje-bir-bakışta)
2. [Haftalara göre yapılanlar](#2-haftalara-göre-yapılanlar)
3. [Önemli kararlar ve nedenleri](#3-önemli-kararlar-ve-nedenleri)
4. [Yolda çıkan sorunlar ve çözümleri](#4-yolda-çıkan-sorunlar-ve-çözümleri)
5. [Teknik altyapı](#5-teknik-altyapı)
6. [Bilinen sınırlılıklar](#6-bilinen-sınırlılıklar)
7. [Gelecekte yapılabilecekler](#7-gelecekte-yapılabilecekler)
8. [Projeyi anlamak için çalışma rehberi](#8-projeyi-anlamak-için-çalışma-rehberi)
9. [Commit geçmişi](#9-commit-geçmişi)

---

## 1. Proje bir bakışta

**Soru:** Yoğun bakımdaki bir hastanın sepsise gireceğini, klinik tanıdan saatler önce, sadece rutin ölçümlerden tahmin edebilir miyiz?

**Veri:** PhysioNet / Computing in Cardiology Challenge 2019. İki hastane (A ve B), 40.336 yoğun bakım hastası, 1.552.210 saatlik kayıt, saatlik 40 değişken.

**Ortaya çıkanlar:**
- 18 adımlık, sırayla çalışan ve aynı sonuçları yeniden üreten bir analiz hattı (`scripts/01` ile `scripts/18` arası; 16. adım README grafiklerini üretir)
- 6 model: klinik kurallar, lojistik regresyon, iki LightGBM, GRU, nedensel Transformer
- 9 rapor (`reports/`)
- Üç sekmeli etkileşimli bir yoğun bakım paneli (`app/panel.py`)
- 29 otomatik test (`tests/`)

**Ana sonuçlar** (normalize utility; 1 = kusursuz, 0 = hiç alarm vermemek; köşeli parantezde %95 güven aralığı):

| Model | İç test | A → A | A → B |
|---|---|---|---|
| **LightGBM** | **0,451** [0,414, 0,489] | **0,422** [0,374, 0,468] | 0,262 [0,237, 0,290] |
| LightGBM (zaman bilgisi yok) | 0,419 [0,378, 0,458] | 0,364 [0,319, 0,414] | 0,240 [0,215, 0,264] |
| Nedensel Transformer | 0,365 [0,324, 0,401] | 0,380 [0,329, 0,426] | 0,272 [0,245, 0,299] |
| GRU | 0,369 [0,328, 0,408] | 0,325 [0,269, 0,373] | 0,164 [0,137, 0,191] |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| SIRS (klinik kural) | 0,083 | 0,053 | -0,014 |

**Beş cümlede bulgular:**
1. LightGBM, klinik kurallardan açık ara iyi (0,45 ve 0,08).
2. Model başka hastaneye taşınınca belirgin şekilde zorlanıyor (A'da 0,42, B'de 0,26).
3. Transformer B'de LightGBM'den ayırt edilemiyor, ama hastane değişince daha az kaybediyor ve tohumlar arasında daha kararlı.
4. Veri setinde bir kısayol var: sepsis hastalarının kaydı sepsis anından ~3 saat sonra kesiliyor ve model "yoğun bakımdaki saat" özelliğini bu yüzden fazla kullanıyor.
5. "3 saatlik ortalama" alarm kuralı, skoru korurken yeni alarm sayısını ~%30 azaltıyor.
6. Kısayolun işlemediği ilk 48 saatte skorlar yarıya iniyor (0,451 → 0,234); hiç görülmemiş hastanede modeller klinik kural seviyesine düşüyor. Ama saat sabitken ayırt etme gücü gerçek (AUROC 0,79–0,84).

---

## 2. Haftalara göre yapılanlar

### Hafta 1: Veriyi tanımak · `6dadbe0`

**Amaç:** Veriyi indirmek, tek tabloda birleştirmek, ne olduğunu anlamak.

**Yapılanlar:**
- `scripts/01_download_data.py`: 40.336 ayrı hasta dosyasını PhysioNet'ten indirir. Yarıda kalınca kaldığı yerden devam eder.
- `scripts/02_build_parquet.py`: Hepsini tek bir Parquet tablosunda birleştirir (`data/processed/sepsis.parquet`, 16,5 MB).
- `scripts/03_eda.py`: Keşif analizi → [reports/01_kesif_analizi.md](reports/01_kesif_analizi.md)

**Bulgular:**
- Hastaların %7,3'ünde sepsis var (A'da %8,8, B'de %5,7).
- Pozitif etiketli saatler tüm saatlerin sadece **%1,8'i**, yani ciddi bir sınıf dengesizliği var.
- Sepsis başlangıcının medyanı yatışın 34. saati. Sepsis hastalarının %14,5'inde sepsis ilk 6 saatte başlıyor.
- Laboratuvar değerlerinin %83-99'u eksik; laktat saatlerin %97'sinde ölçülmemiş.

### Hafta 2: Doğru ölçüm düzeneği · `9faf1ea`

**Amaç:** Modelleri adil ve doğru ölçecek düzeneği, model kurmadan önce hazırlamak.

**Yapılanlar:**
- `src/sepsisai/metrics.py`: Yarışmanın resmi utility skoru. `tests/test_metrics.py`, resmi kodla birebir aynı sonucu verdiğini doğrular.
- `scripts/04_make_splits.py`: Hasta bazlı bölme, %70 / %15 / %15 (28.235 / 6.050 / 6.051 hasta). Sepsis oranı ve hastane dengesi korunuyor. Bölmeler `splits/patient_splits.csv` dosyasında Git'te tutuluyor.
- **Dış doğrulama düzeni:** A hastanesinde eğit, B hastanesinde test et.
- `scripts/05_baselines.py`: Klinik kurallarla referans skorlar → [reports/02_degerlendirme.md](reports/02_degerlendirme.md)

**Bulgular:**
- En iyi klinik kural SIRS; utility 0,083, AUROC 0,64.
- A'da seçilen eşik B'ye taşınınca SIRS saatlerin %26'sında alarm veriyor ve skor negatife düşüyor. Yani eşikler hastaneden hastaneye taşınmıyor.

### Hafta 3: Özellik mühendisliği · `11850b2`

**Amaç:** Ham ölçümlerden modelin işine yarayacak 194 özellik üretmek.

**Yapılanlar:**
- `src/sepsisai/features.py`: Altı grupta özellik.
  - Son değer
  - Ölçüm geçmişi: son ölçümden beri geçen saat, ölçüm sayısı, ölçüm sıklığı
  - Vital trendleri: 6 saatlik ortalama, std, min, maks, fark; kişisel ortalamadan sapma
  - Lab farkları
  - Klinik skorlar: şok indeksi, SIRS, qSOFA, SOFA-lite, 24 saatlik SOFA artışı
  - Yatış bilgisi
- `tests/test_features.py`: Hiçbir özelliğin gelecekten ya da başka hastalardan bilgi almadığını doğrular.
- `scripts/07_feature_signal.py`: Hangi özellik tek başına ne kadar sinyal taşıyor? → [reports/03_ozellikler.md](reports/03_ozellikler.md)

**Bulgular:**
- Ölçüm sayıları en güçlü görünüyordu. Ama sadece "kaçıncı saat" bilgisi bile 0,638 AUROC veriyor; yani bu sinyalin çoğu yatış süresinden geliyor.
- Saate bölünmüş ölçüm sıklığında gerçekten güçlü kalanlar: **FiO2, pH, PaCO2, laktat**. Bunlar kan gazı, solunum desteği ve sepsis şüphesiyle ilgili tahliller.

### Hafta 4: İlk modeller · `22d8e39`

**Amaç:** Lojistik regresyon ve LightGBM'i eğitip klinik kurallarla karşılaştırmak.

**Yapılanlar:**
- Utility skoru vektörel hale getirildi; **31 kat hızlandı** (191 sn → 6 sn).
- `scripts/08_train_models.py`: Modeller üç düzende eğitildi: iç test, A→A, A→B. Ayrıca "zaman bilgisi olmayan" LightGBM eğitildi (ICULOS ve ölçüm sayıları çıkarılmış hali).
- `scripts/09_report_models.py` → [reports/04_modeller.md](reports/04_modeller.md)
- Panelin ilk sürümü (`app/panel.py`).

**Bulgular:**
- LightGBM iç testte 0,451 utility, 0,852 AUROC aldı.
- Aynı A modeli A'da 0,422, B'de 0,262 aldı. Düşüşün asıl sebebi hastane farkı, veri miktarı değil.
- EtCO2, A hastanesinde hiç ölçülmemiş; sadece B'de var. Hastanelerin ölçüm alışkanlıkları farklı.

### Hafta 5: Derin öğrenme · `960eb33`

**Amaç:** Elle özellik hazırlamadan, ham saatlik dizilerden öğrenen modelleri denemek.

**Yapılanlar:**
- `src/sepsisai/sequences.py`: Her saat için 109 girdi: değer, "bu saatte ölçüldü mü?" maskesi ve son ölçümden geçen süre (GRU-D fikri).
- `src/sepsisai/deep.py`: Nedensel GRU ve Transformer. `tests/test_deep.py` geleceği görmediklerini doğrular.
- `scripts/10_train_deep.py`, `scripts/11_report_deep.py` → [reports/05_derin_ogrenme.md](reports/05_derin_ogrenme.md)

**Bulgular:**
- Aynı hastanede LightGBM önde; elle hazırlanmış özellikler hâlâ çok değerli.
- B'de tek tohumla Transformer 0,272, LightGBM 0,262 aldı. Bu fark 8. haftada test edildi ve **ayırt edilemedi**.
- LightGBM ile GRU'yu birleştirmek kazandırmadı.

### Hafta 6: Açıklanabilirlik ve alarm dengesi · `7e4b4b4`

**Amaç:** Model neden alarm veriyor? Alarm yükü nasıl dengelenir?

**Yapılanlar:**
- `scripts/12_explain_shap.py`: LightGBM'in kesin TreeSHAP değerleri → [reports/06_aciklanabilirlik.md](reports/06_aciklanabilirlik.md)
- `scripts/13_alarm_policy.py`: Alarm kuralları ve çalışma noktaları → [reports/06_alarm_dengesi.md](reports/06_alarm_dengesi.md)
- Panele "model neden bu riski verdi?" bölümü ve model seçimi eklendi.

**Bulgular:**
- **Veri setine özgü kısayol:** Sepsis hastalarının kaydı sepsis anından en fazla ~3 saat sonra kesiliyor (%64'ünde tam 3 saat, %27'sinde 2 saat). Bu yüzden 72. saatte hâlâ kayıtta olan hastaların **%82,5'i sepsis hastası**. Tam modelin alarmlarının %40'ında en büyük gerekçe "yoğun bakımdaki saat".
- Zaman bilgisi olmayan modelde gerekçeler klinik olarak anlamlı: FiO2 ve laktatın ne zaman ölçüldüğü, ateş, SIRS.
- "3 saatlik ortalama" kuralı yeni alarmları 0,47'den 0,33'e indiriyor (%29 azalma); utility 0,451'den 0,450'ye, neredeyse aynı.
- Yanlış alarmı %10 ile sınırlamak, zamanında yakalanan hasta oranını %82'den %56'ya düşürüyor.
- Sepsis hastalarının %57'sinde ilk alarm 12 saatten daha erken geliyor ve bunu hiçbir basit kural çözmüyor.

### Hafta 7: Paneli cilalamak · `a84b985`

**Yapılanlar:**
- Üç sekme: Hasta takibi, Model karşılaştırması, Proje hakkında.
- Alarm kuralı seçimi: ham skor ya da 3 saatlik ortalama.
- Eksik dosya varsa hangi script'in çalıştırılacağını söyleyen uyarı.
- `tests/test_panel.py`: Paneli gerçekten çalıştıran duman testleri.
- Panel ile rapor arasındaki "zamanında yakalanan" tanım farkı düzeltildi.

### Hafta 8: Sonuçların sağlamlığı · `c53b707`

**Amaç:** "Bu farklar gerçek mi, şans mı?" sorusuna cevap vermek.

**Yapılanlar:**
- `src/sepsisai/stats.py`: Hasta bazlı, eşleştirilmiş bootstrap (1.000 çekiliş) ile %95 güven aralıkları.
- `scripts/14_robustness.py`: A'da eğitilen LightGBM ve Transformer üç tohumla (42, 7, 123) yeniden eğitildi.
- `scripts/15_final_report.py` → [reports/08_sonuclar.md](reports/08_sonuclar.md)
- README GitHub'a hazır hale getirildi.

**Bulgular:**
- Transformer − LightGBM (B'de): +0,010 [-0,007, +0,026], **ayırt edilemiyor**. Tohum ortalamaları ikisi de 0,268.
- Hastane değişince kayıp: LightGBM 0,159, Transformer 0,107. Fark +0,052 [+0,012, +0,091] ve anlamlı. Ama bunun sebebi Transformer'ın A'da daha düşük başlaması.
- Tohumlar arası değişkenlik (B): LightGBM std 0,013 (0,258–0,283), Transformer std 0,005.
- Zaman bilgisinin katkısı (iç test): +0,033 [+0,009, +0,057], anlamlı. Ama bir kısmı kayıt kesilmesinden geliyor.

### Sonrası: GitHub ve README'ler (6 Kasım 2026)

- Proje gizli bir GitHub deposuna yüklendi.
- `README.md` İngilizce ve ayrıntılı, `README.tr.md` aynı derinlikte Türkçe. Grafikleri `scripts/16_readme_figures.py` iki dilde üretiyor.

### Aşama 9: Kısayolun etkisini ölçmek (28 Kasım 2026)

**Amaç:** 6. haftada bulunan kayıt uzunluğu kısayolunun skorları ne kadar şişirdiğini ölçmek.

**Yapılanlar:**
- `scripts/17_truncation_robust.py`: Modeller yeniden eğitilmeden iki yeni değerlendirme:
  - **Zaman ufku:** Her hastanın sadece ilk *H* saati değerlendirildi (24, 36, 48, 60 sa ve tam kayıt); eşik her ufukta doğrulama setinde yeniden seçildi.
  - **Saat katmanlı AUROC:** Aynı yoğun bakım saati dilimindeki saatler arasında ayırt etme gücü.
  - 48 saatlik ufukta eşleştirilmiş bootstrap.
- `scripts/18_report_truncation.py` → [reports/09_kisayol_etkisi.md](reports/09_kisayol_etkisi.md)

**Bulgular:**
- **Tam kayıt skorları iyimser:** İlk 48 saatte LightGBM 0,451 → 0,234 (iç test). Bunun bir kısmı sınavın kendisinden geliyor: zamanı bilmeyen SIRS bile tam kayıtta 0,008 → 0,083 çıkıyor, çünkü 60. saatten sonra kayıtta neredeyse sadece sepsis hastaları kalıyor.
- **Sinyal gerçek:** Saat sabitken ilk 48 saatte LightGBM AUROC 0,79–0,84, "sadece saat" 0,48–0,56.
- **Hiç görülmemiş hastanede dürüst skor klinik kural seviyesinde:** B'nin ilk 48 saatinde LightGBM 0,012, SIRS 0,023; fark ayırt edilemiyor. B'deki 0,262'nin neredeyse tamamı 60. saatten sonra geliyor.
- **Zaman bilgisi taşınmayı bozuyor:** B'nin ilk 48 saatinde zaman bilgisiz LightGBM, tam modelden anlamlı şekilde iyi (+0,037 [+0,022, +0,053]).
- Bu sonuç bir sonraki adımı gerekçelendiriyor: kısayola dayanamayan bir eğitim.

---

## 3. Önemli kararlar ve nedenleri

| Karar | Neden |
|---|---|
| **Hasta bazlı bölme** | Aynı hastanın saatleri hem eğitimde hem testte olursa model hastayı "ezberler" ve skor sahte şekilde yüksek çıkar. |
| **Resmi utility skoru** | Düz doğrulukta "hiç alarm verme" stratejisi %98 alır. Utility ise erken alarmı ödüllendirir, kaçırılan sepsisi cezalandırır. |
| **A'da eğit, B'de test et** | Gerçek hayatta model başka bir hastanede kullanılacak. Asıl dürüst ölçü bu. |
| **Eşik sadece doğrulama setinde seçilir** | Test setine bakarak eşik seçmek sonucu iyimser gösterir. |
| **Özellikler sadece geçmişi kullanır (nedensel)** | Gerçek bir yoğun bakımda model geleceği göremez. Testlerle doğrulanıyor. |
| **Klinik kuralları önce denemek** | Modelin "iyi" olup olmadığını anlamak için bir alt çıta gerekir. |
| **"Zaman bilgisi yok" modeli** | Modelin yatış süresi kısayoluna ne kadar yaslandığını ölçmek için. |
| **SHAP** | Skor tek başına modelin *neden* iyi olduğunu söylemez. Kısayol ancak SHAP ile görünür oldu. |
| **Bootstrap + çoklu tohum** | 0,01'lik farkların gerçek mi gürültü mü olduğunu ayırmak için. |
| **Sanal ortam ve indirme önbelleği OneDrive dışında** | OneDrive on binlerce küçük dosyayı senkronize etmeye çalışıp bilgisayarı yavaşlatmasın diye. |
| **Ham veri ve modeller Git'e girmez** | Veri lisansı (ODbL) ve boyut. Script'ler her şeyi yeniden üretir. |
| **Veri bölmeleri Git'e girer** | Her deney aynı hastalarla yapılsın, sonuçlar karşılaştırılabilir olsun. |

---

## 4. Yolda çıkan sorunlar ve çözümleri

| Sorun | Çözüm | Ders |
|---|---|---|
| İndirme %68'de sessizce dondu (zaman aşımı yoktu) | Her dosya önbelleğe tek tek yazılıyor; kısa zaman aşımı ve tekrar deneme turları var | Uzun işlemler yarıda kalınca devam edebilmeli |
| PhysioNet dosya listesini yarıda kesti | Listeye tekrar deneme eklendi, liste diske kaydediliyor | Ağ isteklerine güvenme, tekrar dene |
| Tek bir dosya hep zaman aşımına düştü | Okuma süresi 30 sn'den 60 sn'ye çıkarıldı | |
| LightGBM, "Masaüstü" (Türkçe karakter) içeren yola dosya yazamadı | Model metne çevrilip Python ile yazılıyor/okunuyor (`sepsisai.modeling.load_lgbm`) | Windows'ta Türkçe karakterli yollar bazı C++ kütüphanelerini bozabilir |
| PowerShell, commit mesajındaki çift tırnakları bozdu, commit sessizce oluşmadı | Commit mesajı dosyadan veriliyor (`git commit -F`) | Her commit'ten sonra `git log` ile kontrol et |
| Panel "zamanında yakalanan"ı %25, rapor %80 gösterdi | İki yerde farklı tanım vardı; panel raporun tanımına getirildi | Aynı metrik her yerde tek tanımla hesaplanmalı |
| "Transformer B'de daha iyi" izlenimi | 8. haftada güven aralığı ve çoklu tohumla test edildi; ayırt edilemedi | Tek çalıştırmadan sonuç çıkarma |
| Zaman özelliklerini çıkarınca skor az düştü, "model bağımlı değil" sanıldı | SHAP, alarmların %40'ının ICULOS'a dayandığını gösterdi | Toplam skor ile tek tek tahminlerin gerekçesi farklı hikâyeler anlatabilir |
| Ölçüm sayıları "en güçlü özellik" göründü | Saate bölünce çoğu sinyal kayboldu; sinyal yatış süresinden geliyordu | Güçlü görünen bir özelliğin neyi temsil ettiğini sorgula |

---

## 5. Teknik altyapı

**Ortam:** Python 3.10, sanal ortam `C:\Users\huawei\.venvs\sepsisai`. GPU gerekmez.

**Depo:** https://github.com/betulaltunyuva/SepsisAI (gizli). Yerel `main` dalı `origin/main`'i takip ediyor; commit'ten sonra `git push` yeterli.

**Kütüphaneler:** pandas, pyarrow, scikit-learn, LightGBM, PyTorch (CPU), Streamlit, Plotly, matplotlib/seaborn, pytest

**Çalıştırma:**
- Tüm adımlar ve kurulum: [README.md](README.md)
- Panel: VS Code'da **F5** ("SepsisAI paneli") ya da `streamlit run app/panel.py` → `http://localhost:8501`
- Testler: VS Code'da Testing sekmesi ya da `pytest tests`

**Dosya haritası:**

```
app/panel.py                 Streamlit paneli (3 sekme)
scripts/01-18                sırayla çalışan adımlar
src/sepsisai/
  config.py                  yollar, değişken listeleri, tohum
  features.py                194 saatlik özellik + Türkçe özellik adları
  sequences.py               derin modeller için hasta dizileri
  deep.py                    GRU ve nedensel Transformer
  deep_training.py           dizi modellerinin eğitimi
  modeling.py                LightGBM eğitimi/yükleme, SHAP
  metrics.py                 utility skoru, alarm yükü metrikleri
  stats.py                   bootstrap güven aralıkları
tests/                       29 test
reports/                     9 rapor, grafikler, sonuç dosyaları
splits/patient_splits.csv    hasta bazlı bölmeler
data/, models/               veri ve modeller (Git'e girmez)
```

**Süreler (bu laptopta):** İndirme ~1 saat · özellikler ~45 sn · LightGBM modelleri ~7 dk · derin modeller ~35 dk · sağlamlık analizi ~30 dk

---

## 6. Bilinen sınırlılıklar

- **İki hastane:** Dış doğrulama tek bir hastaneye (B) yapıldı.
- **Kayıt kesilmesi:** Tam kayıt skorları iyimser; ilk 48 saatte LightGBM 0,451 yerine 0,234 alıyor, B hastanesinde SIRS'ten ayırt edilemiyor (bkz. Aşama 9). Modeller hâlâ tam kayıtlarla eğitiliyor.
- **Etiket tanımı:** SepsisLabel, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; gerçek klinik tanı zamanı farklı olabilir.
- **Sınırlı ayar:** Hiperparametre araması yapılmadı; modeller makul varsayılanlarla eğitildi.
- **Çok erken alarmlar:** Sepsis hastalarının %57'sinde ilk alarm 12 saatten daha erken geliyor; çözülmedi.
- **Prospektif değil:** Gerçek bir yoğun bakımda, klinisyenlerle test edilmedi.
- **Kodun yazarı:** Kod bu projede Claude Code ile yazıldı. Projeyi sunmadan önce her adımın anlaşılması gerekiyor (bkz. bölüm 8).

---

## 7. Gelecekte yapılabilecekler

Öncelik sırasına göre. ⭐ ile işaretliler en çok değer katacak olanlar.

### A. Görünürlük (kısa vadeli, birkaç saat)
- [ ] ⭐ **Kod lisansı seçmek:** Portföy için genelde MIT. Veri lisansı ODbL, veri depoya girmiyor.
- [x] ⭐ **GitHub'a yüklemek:** 6 Kasım 2026'da gizli depo olarak yüklendi.
- [ ] **Depoyu herkese açık yapmak:** Önce lisans seçilmeli. Ayrıca `splits/patient_splits.csv` veri setinden türetildiği için README'ye ODbL kaynak ve lisans notu eklenmeli (ODbL, türetilmiş verinin aynı lisansla paylaşılmasını istiyor).
- [x] ⭐ **İngilizce README:** `README.md` artık İngilizce ve ayrıntılı (6 İngilizce grafik, akış diyagramı, aşama aşama anlatım). Türkçe sürüm `README.tr.md`. Ayrıntılı raporlar Türkçe kaldı.
- [x] **Panel ekran görüntüsü:** README'nin en üstünde; README ayrıca sonuç ve kısayol grafikleri ile bir akış diyagramı içeriyor.
- [ ] **Panelin kısa GIF'i:** Hastanın saat saat oynatıldığı bir animasyon README'yi daha da canlandırır.
- [ ] **GitHub Actions:** Her push'ta testleri otomatik çalıştırmak. Veri gerektirmeyen 24 test CI'da çalışır; panel testleri veri yoksa kendiliğinden atlanır.
- [ ] **Kütüphane sürümlerini sabitlemek:** `requirements.txt`'e kesin sürümler yazmak, ileride kurulum bozulmasın diye.

### B. Modeli geliştirmek
- [x] ⭐ **Kayıt kesilmesinden etkilenmeyen değerlendirme:** Aşama 9'da zaman ufukları ve saat katmanlı AUROC ile yapıldı.
- [ ] ⭐ **Kısayola dayanamayan eğitim:** Modelleri ufukla sınırlanmış kayıtlarla (ör. ilk 48 saat) ya da zaman bilgisi olmadan eğitmek; ilk 48 saatte ve B hastanesinde daha iyi olup olmadığını bootstrap ile test etmek.
- [ ] ⭐ **Çok erken alarmları azaltmak:** Alarm zamanlamasını doğrudan hedefleyen bir kayıp fonksiyonu ya da "sepsise kaç saat var" tahmini (time-to-event / survival modeli).
- [ ] **Hiperparametre araması:** Optuna ile LightGBM ve Transformer için.
- [ ] **Kalibrasyon:** Risk skorlarını gerçek olasılıklara çevirmek (isotonic / Platt). Klinisyen için "%3 risk" daha anlamlı olur.
- [ ] **Hastaneye özgü eşik / alan uyarlaması:** B hastanesinden az miktarda veriyle eşiği ya da modeli yeniden ayarlamak.
- [ ] **Tohum topluluğu:** Farklı tohumlarla eğitilen modellerin ortalamasını almak; özellikle LightGBM'in tohum değişkenliğini azaltır.
- [ ] **Gerçek GRU-D:** Eksik değerleri zamanla ortalamaya doğru "sönümleyen" orijinal GRU-D mimarisi.

### C. Değerlendirmeyi derinleştirmek
- [ ] ⭐ **Alt grup analizi:** Yaşa, cinsiyete ve üniteye göre model eşit derecede iyi mi? Adalet (fairness) açısından önemli.
- [ ] **Kalibrasyon eğrileri ve karar eğrisi analizi** (decision curve analysis)
- [ ] **Alarm bazlı metrikler:** Bir alarm çaldığında gerçekten sepsis olma olasılığı (PPV); hemşire açısından en anlamlı metrik.
- [ ] **Başka veri setinde dış doğrulama:** MIMIC-IV ya da eICU. PhysioNet kimlik doğrulaması ve kısa bir eğitim gerekir.

### D. Panel ve ürün
- [ ] **Canlı akış simülasyonu:** Hastanın verisi saat saat "geliyormuş" gibi oynatılıp alarm anı canlı gösterilir.
- [ ] **Doğal dilde açıklama:** SHAP sonuçlarını "Ateş yükseldi ve laktat bakıldı, risk arttı" gibi cümlelere çevirmek.
- [ ] **Paneli internete koymak:** Streamlit Community Cloud. Veri lisansı ve boyut nedeniyle küçük bir örnek hasta seti ile.
- [ ] **Docker:** Projeyi başka bir bilgisayarda tek komutla çalıştırmak.

### E. Akademik
- [ ] **Literatür taraması:** PhysioNet 2019 üzerine yapılmış çalışmalar; kayıt kesilmesi gözlemi daha önce raporlanmış mı?
- [ ] **Yazıya dökmek:** Blog yazısı, Medium makalesi ya da öğrenci sempozyumu bildirisi.
- [ ] **TÜBİTAK 2209-A:** B'deki ⭐ maddeler ve C'deki dış doğrulama ile genişletilirse başvuruya temel olabilir.

---

## 8. Projeyi anlamak için çalışma rehberi

Önerilen yöntem: her hafta için ilgili raporu oku, ilgili kodu aç, panelde ilgili kısmı dene, sonra aşağıdaki soruları **kendi cümlelerinle** cevaplamaya çalış. Cevaplayamadığın soruyu Claude Code'a sorabilirsin.

### Hafta 1–2: Veri ve ölçüm
*Okunacaklar: [01_kesif_analizi.md](reports/01_kesif_analizi.md), [02_degerlendirme.md](reports/02_degerlendirme.md), `src/sepsisai/metrics.py`*
- [ ] Sepsis nedir? `SepsisLabel` neden sepsisten 6 saat önce 1 oluyor?
- [ ] Pozitif saatler neden sadece %1,8? Bu, modeli nasıl etkiler?
- [ ] Neden doğruluk (accuracy) yerine utility skoru kullandık? Utility erken, geç ve yanlış alarmı nasıl puanlıyor?
- [ ] Hasta bazlı bölme yapmasaydık ne olurdu?
- [ ] "A'da eğit, B'de test et" neden önemli?

### Hafta 3: Özellikler
*Okunacaklar: [03_ozellikler.md](reports/03_ozellikler.md), `src/sepsisai/features.py`, `tests/test_features.py`*
- [ ] "Nedensel özellik" ne demek? Testler bunu nasıl doğruluyor?
- [ ] Bir tahlilin ne sıklıkla istendiği neden bir sinyal olabilir?
- [ ] Ölçüm sayısı neden yanıltıcıydı, sıklık neden daha dürüst?
- [ ] SOFA artışı neden Sepsis-3 tanımıyla ilgili?

### Hafta 4–5: Modeller
*Okunacaklar: [04_modeller.md](reports/04_modeller.md), [05_derin_ogrenme.md](reports/05_derin_ogrenme.md)*
- [ ] LightGBM nasıl çalışır (karar ağaçlarının toplamı)? Lojistik regresyondan neden daha iyi?
- [ ] Erken durdurma nedir, neden doğrulama setinde yapılır?
- [ ] Eşik nasıl seçildi? Neden test setinde seçilmedi?
- [ ] GRU ile Transformer arasındaki fark ne? "Nedensel maske" ne işe yarar?
- [ ] Derin modeller neden LightGBM'i geçemedi?

### Hafta 6: Açıklanabilirlik ve alarmlar
*Okunacaklar: [06_aciklanabilirlik.md](reports/06_aciklanabilirlik.md), [06_alarm_dengesi.md](reports/06_alarm_dengesi.md). Panelde "neden bu riski verdi?" bölümü*
- [ ] SHAP değeri neyi gösterir? Pozitif ve negatif SHAP ne demek?
- [ ] Kayıt kesilmesi kısayolunu kendi cümlelerinle anlat. Bu neden bir sızıntı değil, ama neden yine de sorun?
- [ ] Alarm yorgunluğu nedir? "3 saatlik ortalama" bunu nasıl azaltıyor?
- [ ] Yanlış alarmı azaltmanın bedeli ne?

### Hafta 8: Sağlamlık
*Okunacaklar: [08_sonuclar.md](reports/08_sonuclar.md), `src/sepsisai/stats.py`*
- [ ] Bootstrap nedir? Neden saat değil hasta bazlı çekiliş yaptık?
- [ ] Güven aralığı 0'ı içeriyorsa ne anlama gelir?
- [ ] "Transformer B'de daha iyi" izlenimi neden yanlıştı?

### Son hedef: projeyi anlatabilmek
- [ ] **2 dakikalık anlatım:** Problem, veri, en iyi model, en ilginç bulgu, sınırlılık.
- [ ] **15 dakikalık anlatım:** Haftalara göre ilerleyiş, kararlar ve nedenleri, panelden canlı bir örnek.
- [ ] Mülakat sorusu: *"Bu projede yaptığın en önemli hata ya da düzelttiğin en önemli şey neydi?"* (İpucu: bölüm 4)

---

## 9. Commit geçmişi

| Commit | İçerik |
|---|---|
| `f112cc6` | Proje durumu ve yol haritası belgesi (bu dosya) |
| `c53b707` | Hafta 8: sonuçlar, güven aralıkları ve sınırlılıklar |
| `a84b985` | Hafta 7: panel cilalama |
| `7e4b4b4` | Hafta 6: açıklanabilirlik (SHAP) ve alarm dengesi |
| `960eb33` | Hafta 5: derin öğrenme (GRU ve nedensel Transformer) |
| `22d8e39` | Hafta 4: ilk modeller ve hasta paneli |
| `11850b2` | Hafta 3: özellik mühendisliği |
| `9faf1ea` | Hafta 2: değerlendirme kurgusu ve klinik kural referansları |
| `6dadbe0` | Hafta 1: veri indirme, birleştirme ve keşif analizi |

> Güncel commit listesi için: `git log --oneline` ya da GitHub'da depo sayfasındaki "commits" bağlantısı.
>
> Bu belgeyi her önemli adımdan sonra güncelle: en üstteki tarihi değiştir, yapılanları ilgili bölüme ekle, biten maddeleri bölüm 7'de işaretle.
