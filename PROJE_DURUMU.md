# SepsisAI: Proje Durumu ve Yol Haritası

> **Son güncelleme:** 4 Aralık 2026
> **Durum:** 8 haftalık plan bitti; ardından 9. aşamada kısayolun etkisi ölçüldü, 10. aşamada kısayola dayanamayan eğitim denendi (taşınmayı düzeltmedi), 11. aşamada hastaneye uyarlama yapıldı (~5.000 yerel hastayla ince ayar işe yarıyor), 12. aşamada kalibrasyon ve alt grup analizi, 13. aşamada ünite bilgisi olmadan eğitim denendi, 14. aşamada ünite bazında alarm eşiği seçildi. Proje GitHub'da **gizli (private)** bir depoda: https://github.com/betulaltunyuva/sepsis-ai.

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
- 32 adımlık, sırayla çalışan ve aynı sonuçları yeniden üreten bir analiz hattı (`scripts/01` ile `scripts/32` arası; 16, 23 ve 24. adımlar README görsellerini, 25. adım panelin demo paketini üretir)
- Panelin **demo modu**: tam veri ve modeller yokken `demo/` klasöründeki 57 hastalık paketle (0,5 MB) çalışır; Streamlit Community Cloud'da yayınlanmaya hazır (`app/requirements.txt`)
- 6 model: klinik kurallar, lojistik regresyon, iki LightGBM, GRU, nedensel Transformer
- 14 rapor (`reports/`)
- Üç sekmeli etkileşimli bir yoğun bakım paneli (`app/panel.py`)
- 48 otomatik test (`tests/`)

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
7. Kısayolu öğrenemeyecek şekilde eğitmek (ilk 48 saatle eğitim) aynı hastanede neredeyse bedelsiz, ama başka hastaneye taşınmayı düzeltmiyor.
8. Yeni hastanenin verisiyle ince ayar taşınmayı düzeltiyor: B'den 5.000 hastayla 0,023 → 0,134, 10.000 ile 0,173. Sadece eşik ayarı yetmiyor.
9. Model kendi hastanesinde iyi kalibre (E/O 0,98), B'de değil (0,72). Yerel yeniden kalibrasyon sayıları düzeltiyor ama alarmları değil. Yaş ve cinsiyete göre anlamlı fark yok; B'de alarm yükü yoğun bakım tipine göre değişiyor.
10. Ünite alanlarını modelden çıkarmak bedelsiz ama bu farkı kapatmıyor; yanlış alarmlar üniteler arasında yer değiştiriyor. Asıl sorun tek eşik gibi görünüyor.
11. Yeni hastanede ~1.000 yerel hastayla her üniteye aynı yanlış alarm oranını veren eşikler seçmek, alarm yükünü dengeliyor (fark 24 → 3 puan) ve utility'yi biraz artırıyor.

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
- `README.md` İngilizce ve ayrıntılı, `README.tr.md` aynı derinlikte Türkçe. Üstte banner (`assets/banner*.svg`) ve hareketli hasta demosu (`assets/demo*.gif`, `scripts/23_readme_demo.py`), "dört grafikte hikâye" kartları (`scripts/24_readme_story.py`); aşamaların ayrıntıları açılır kapanır bölümlerde. Ayrıntılı grafikleri `scripts/16_readme_figures.py` iki dilde üretiyor.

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
- Tek tohumda (42) zaman bilgisiz LightGBM, B'nin ilk 48 saatinde tam modelden anlamlı şekilde iyi göründü (+0,037 [+0,022, +0,053]). **Aşama 10'da bunun üç tohumda tutarlı olmadığı görüldü.**

### Aşama 10: Kısayola dayanamayan eğitim (28 Kasım 2026)

**Amaç:** Kısayolu öğrenemeyen modeller B hastanesine daha iyi taşınıyor mu?

**Yapılanlar:**
- `scripts/19_shortcut_free_training.py`: Dört LightGBM sürümü × 3 tohum (42, 7, 123) × 2 düzen:
  - Tam kayıt, tüm özellikler (mevcut model)
  - Tam kayıt, zaman bilgisi yok
  - **İlk 48 sa ile eğitim** (yeni): sadece her hastanın ilk 48 saatiyle eğitim; erken durdurma da doğrulama setinin ilk 48 saatinde
  - **İlk 48 sa ile eğitim, zaman bilgisi yok** (yeni)
- Değerlendirme 9. aşamayla aynı (ufuklar, eşik her ufukta yeniden seçiliyor) + tohum 42 için bootstrap + SHAP ile zamana yaslanma.
- `scripts/20_report_shortcut_free.py` → [reports/10_kisayolsuz_egitim.md](reports/10_kisayolsuz_egitim.md)
- Tohum 42 modelleri `models/lgbm_h48*_{internal,external}.txt` olarak kaydedildi.

**Bulgular (olumsuz ama önemli):**
- **Kısayolsuz eğitim B'ye taşınmayı düzeltmiyor:** B'nin ilk 48 saatinde dört sürümün tohum ortalamaları 0,009–0,036; SIRS 0,023. Farklar tohumdan tohuma oynama kadar küçük. B'deki zorluğun sebebi muhtemelen hastaneler arası fark (hasta profili, ölçüm alışkanlıkları), kısayol değil.
- **Aynı hastanede neredeyse bedelsiz:** İlk 48 saatle eğitilen model iç testte mevcut modelle aynı (0,216 ve 0,220); A → A'da ~0,02 düşük.
- **Zamana daha az yaslanıyor:** SHAP'te zaman özelliklerinin payı %9,1 → %6,7; "yoğun bakımdaki saat" ilk beşten çıkıyor. Gerçek kullanım için daha savunulabilir aday.
- **Ders:** Tek tohumlu bootstrap güven aralıkları eğitimin rastgeleliğini ölçmez. Hem 9. aşamadaki "zaman bilgisiz model B'de daha iyi" bulgusu, hem de "ilk 48 sa ile eğitim B'de daha iyi" (tohum 42: +0,020 [+0,003, +0,036]) üç tohumda tutarlı çıkmadı.
- Sonraki yön: **hastaneye uyarlama** (B'nin az miktarda verisiyle eşik ya da model ayarı).

### Aşama 11: Hastaneye uyarlama (29 Kasım 2026)

**Amaç:** A'da eğitilen model, B'nin az miktarda verisiyle ne kadar iyileşir ve kaç hasta yeterli olur?

**Yapılanlar:**
- B'nin 20.000 hastası, sepsis oranı korunarak ikiye ayrıldı: uyarlama havuzu (10.000) ve hiç dokunulmayan B test seti (10.000). Bölme `splits/hospital_b_adaptation.csv` dosyasında.
- Havuzdan 250, 500, 1.000, 2.500, 5.000 ve 10.000 hastalık örnekler; her büyüklük 5 tekrar.
- Başlangıç modeli: Aşama 10'un "ilk 48 sa ile eğitim" LightGBM'i. Her şey ilk 48 saatte.
- Stratejiler: uyarlama yok, sadece eşik, **ince ayar** (A modeline B'nin %70'iyle 100 yeni ağaç), sadece B modeli, SIRS.
- `scripts/21_hospital_adaptation.py` ve `scripts/22_report_adaptation.py` → [reports/11_hastaneye_uyarlama.md](reports/11_hastaneye_uyarlama.md)

**Bulgular (olumlu):**
- **Sadece eşik ayarı işe yaramıyor** (0,011–0,022; uyarlamasız 0,023). Sorun sıralamada: A modelinin B'deki AUROC'u 0,709.
- **İnce ayar yeterli veriyle güçlü:** 5.000 B hastasıyla 0,134 ± 0,007, 10.000 ile 0,173 ± 0,020. Bu, modelin kendi hastanesindeki skorundan (A → A, 0,149) yüksek.
- **~2.500 hastanın altında şansa bağlı** (std 0,04–0,06), ama AUROC 250 hastayla bile 0,709 → 0,742 artıyor; muhtemel darboğaz az sepsis hastasıyla eşik seçmek.
- **A'nın bilgisi işe yarıyor:** İnce ayar her büyüklükte sıfırdan B modelini geçiyor (10.000'de 0,173 ve 0,139).
- **Pratik çıkarım:** Yeni bir hastane için ~5.000 yerel yoğun bakım hastası (~190 sepsis) ile ince ayar.

---

### Aşama 12: Kalibrasyon ve alt gruplar (4 Aralık 2026)

**Amaç:** Model "%5 risk" dediğinde gerçekten %5 mi (kalibrasyon), ve model yaşa, cinsiyete, yoğun bakım tipine göre eşit derecede iyi mi (alt gruplar)?

**Yapılanlar:**
- `src/sepsisai/calibration.py`: E/O, calibration-in-the-large, kalibrasyon eğimi, Brier, ECE, güvenilirlik eğrisi, hasta bazlı bootstrap, Platt ve izotonik yeniden kalibrasyon (7 test: `tests/test_calibration.py`).
- Kalibrasyon: ana LightGBM ve "ilk 48 sa" LightGBM'i, iç test / A → A / A → B, ilk 48 saat ve tam kayıt.
- B'de yeniden kalibrasyon: Aşama 11'in örnekleriyle (250, 1.000, 5.000 hasta × 5 tekrar), A'nın olasılık eşiği korunarak.
- Alt gruplar: yaş, cinsiyet, yoğun bakım tipi (Unit1/Unit2/kayıtlı değil), hastane; utility ve ilk 48 saat AUROC'u %95 güven aralığıyla.
- `scripts/26_calibration_subgroups.py` ve `scripts/27_report_calibration.py` → [reports/12_kalibrasyon_alt_gruplar.md](reports/12_kalibrasyon_alt_gruplar.md)

**Bulgular:**
- **Kendi hastanesinde iyi kalibre:** İç testte ilk 48 saatte E/O 0,98 [0,88, 1,12], eğim 1,05.
- **Yeni hastanede değil:** B'de E/O 0,72 [0,67, 0,79] (riski ~%28 küçümsüyor), eğim 0,66 (tahminler fazla uç). Tam kayıtta ise E/O 1,25: kısayol kalibrasyonun yönünü bile değiştiriyor.
- **Yeniden kalibrasyon sayıları düzeltiyor, alarmları değil:** 5.000 B hastasıyla Platt E/O 1,04 ± 0,06, eğim 1,02; ama utility 0,021 (uyarlamasız 0,023). Eşiğin taşınmamasının sebebi kalibrasyon değil, sıralama (AUROC 0,70). Aşama 11'i destekliyor.
- **Yaş ve cinsiyete göre anlamlı fark yok** (iç testte 80 yaş üstü en düşük, sınırda).
- **B'de yoğun bakım tipi önemli:** Dahili YBÜ 0,178, ünitesi kayıtlı olmayanlar 0,312 (fark 0,134 [0,069, 0,199]); AUROC aynı, fark yanlış alarmlardan (%46 ve %20). Model "ünite kayıtlı değil" bilgisini düşük risk gibi öğrenmiş görünüyor.
- **Pratik çıkarım:** Paneldeki risk yüzdesi yeni hastanede ~1.000–5.000 hastayla yeniden kalibre edilmeli; iyi alarm için yine ince ayar gerekiyor.
- **Teknik not:** Bootstrap'te her çekilişte lojistik uydurmayı sıfırdan yapmak ~700 bin saatte çok yavaştı; nokta tahmininden iki Newton adımı (tam çözümle 1e-6 içinde aynı) süreyi 6 dakikaya indirdi.

---

### Aşama 13: Ünite bilgisi olmadan eğitim (4 Aralık 2026)

**Amaç:** 12. aşamada B'deki dahili YBÜ farkının "ünite kayıtlı değil" sinyalinden geldiği tahmin edilmişti. Ünite alanları çıkarılınca fark kapanır mı?

**Yapılanlar:**
- Ana LightGBM, Unit1 ve Unit2 olmadan (192 özellik) 3 tohumla, iki düzende yeniden eğitildi; mevcut modelle karşılaştırıldı.
- Ortak alt grup kodu `src/sepsisai/subgroups.py` modülüne taşındı (2 test: `tests/test_subgroups.py`).
- `scripts/28_no_unit_features.py` ve `scripts/29_report_no_unit.py` → [reports/13_unite_bilgisi.md](reports/13_unite_bilgisi.md)

**Bulgular (karışık sonuç):**
- **Genel bedeli yok:** İç test 0,440 → 0,439, A → B 0,268 → 0,255 (3 tohum ortalaması; tohum oynaması içinde).
- **Tohum 42'deki iyileşme tekrarlanmadı:** Dahili YBÜ'de +0,037 [0,018, 0,057] "anlamlı" iyileşme vardı; üç tohumda 0,178 → 0,174, 0,178 → 0,215, 0,224 → 0,216.
- **Yanlış alarmlar yer değiştiriyor:** Dahili YBÜ %42 → %32, cerrahi YBÜ %36 → %48. Ünite içi AUROC değişmiyor.
- **Fark daralıyor ama kapanmıyor:** 0,115 → 0,093.
- **Çıkarım:** Asıl sebep ünite alanları değil, tüm yoğun bakım tiplerine tek eşik uygulanması. Sıradaki doğal adım ünite bazında eşik ya da yeniden kalibrasyon.

---

### Aşama 14: Ünite bazında alarm eşiği (4 Aralık 2026)

**Amaç:** 13. aşamaya göre ünite farkının asıl sebebi tek bir alarm eşiği. Model aynı kalırken her yoğun bakım tipine ayrı eşik seçmek alarm yükünü dengeler mi, utility'yi artırır mı?

**Yapılanlar:**
- Üç eşik kuralı: tek eşik, utility'yi en yüksek yapan ünite eşikleri, her üniteye aynı yanlış alarm oranını veren ünite eşikleri.
- Eşikler A'da ya da B'nin 1.000–10.000 hastasında (11. aşamanın havuzu ve örnekleri) seçildi; B'nin ayrılmış test yarısında, 3 tohumla değerlendirildi.
- `src/sepsisai/subgroups.py`: `group_thresholds`, `equal_alarm_thresholds`, `apply_thresholds`; `src/sepsisai/metrics.py`: hızlı `alarm_rates` (3 yeni test).
- `scripts/30_unit_thresholds.py` ve `scripts/31_report_unit_thresholds.py` → [reports/14_unite_esikleri.md](reports/14_unite_esikleri.md)

**Bulgular:**
- **Utility'yi en yüksek yapan ünite eşikleri işe yaramıyor:** B'de −0,001 [−0,004, 0,002]; 1.000 hastayla zararlı (0,257 ve 0,270).
- **Eşit yanlış alarm kuralı yerel veriyle işe yarıyor:** Üniteler arası yanlış alarm farkı 24 → 3 puan, utility 0,277 → 0,286 (tohum 42'de +0,013 [0,003, 0,022]; üç tohumda da artış). 1.000 yerel hasta yetiyor.
- **A'da seçilirse ters tepiyor:** B'nin cerrahi YBÜ'sünde yanlış alarm %69.
- **Ünitelerin utility farkı sürüyor:** Dahili YBÜ'de aynı yanlış alarm oranında sepsis daha az zamanında yakalanıyor (%58; diğerlerinde %64 ve %72). Bu model tarafında bir sorun.
- **Ders:** Seçim verisinde en iyi olan eşik testte en iyisi değil; sepsis olmayan hastaların skor dağılımına bağlanan kural daha kararlı.

**Panele eklendi (5 Aralık 2026):** Kenar çubuğunda "Alarm eşiği" seçeneği: tek eşik ya da ünite bazında eşit yanlış alarm. Eşikler `scripts/32_panel_unit_thresholds.py` ile iç doğrulama setinde ve B'nin uyarlama havuzunda seçiliyor; panel ünitelere göre yanlış alarm oranlarını ve hastanın ünitesini, eşiğini gösteriyor. B'de lgbm, ham skor: yanlış alarm %46/%39/%20 → %32/%31/%31. Demo paketi de güncellendi (`demo/14_panel_unit_thresholds.json`). Ortak kod `sepsisai.dashboard` içinde (2 yeni test, panel testleri genişletildi).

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
| Ünite bilgisini çıkarınca dahili YBÜ'de "anlamlı" iyileşme göründü (tohum 42) | Üç tohumda tekrarlandı; sadece birinde vardı | Bootstrap güven aralığı tohum oynamasını kapsamaz; önemli sonucu birkaç tohumla doğrula |
| Utility'yi en yüksek yapan ünite eşikleri yeni hastalarda tek eşikten iyi değildi | Hedefi doğrudan "eşit yanlış alarm" koyan kural hem dengeledi hem biraz iyileştirdi | Seçim verisinde en iyi olan, testte en iyisi olmayabilir; az parametreli, kararlı kurallar tercih edilmeli |

---

## 5. Teknik altyapı

**Ortam:** Python 3.11, sanal ortam proje klasörünün dışında (OneDrive senkronize etmesin diye). GPU gerekmez. Python 3.10'dan 3.11'e, güvenlik düzeltmeleri (Pillow 13, Streamlit 1.67) 3.11 istediği için geçildi; kayıtlı modeller yeni ortamda birebir aynı skorları veriyor.

**Depo:** https://github.com/betulaltunyuva/sepsis-ai (gizli). Yerel `main` dalı `origin/main`'i takip ediyor; commit'ten sonra `git push` yeterli.

**Kütüphaneler:** pandas, pyarrow, scikit-learn, LightGBM, PyTorch (CPU), Streamlit, Plotly, matplotlib/seaborn, pytest

**Çalıştırma:**
- Tüm adımlar ve kurulum: [README.md](README.md)
- Panel: VS Code'da **F5** ("SepsisAI paneli") ya da `streamlit run app/panel.py` → `http://localhost:8501`
- Testler: VS Code'da Testing sekmesi ya da `pytest tests`

**Dosya haritası:**

```
app/panel.py                 Streamlit paneli (3 sekme)
scripts/01-32                sırayla çalışan adımlar
src/sepsisai/
  config.py                  yollar, değişken listeleri, tohum
  features.py                194 saatlik özellik + Türkçe özellik adları
  sequences.py               derin modeller için hasta dizileri
  deep.py                    GRU ve nedensel Transformer
  deep_training.py           dizi modellerinin eğitimi
  modeling.py                LightGBM eğitimi/yükleme, SHAP
  metrics.py                 utility skoru, alarm yükü metrikleri
  calibration.py             kalibrasyon ölçüleri, yeniden kalibrasyon
  subgroups.py               hasta grupları, bootstrap AUROC, ünite eşikleri
  stats.py                   bootstrap güven aralıkları
tests/                       48 test
reports/                     14 rapor, grafikler, sonuç dosyaları
splits/patient_splits.csv    hasta bazlı bölmeler
data/, models/               veri ve modeller (Git'e girmez)
```

**Süreler (bu laptopta):** İndirme ~1 saat · özellikler ~45 sn · LightGBM modelleri ~7 dk · derin modeller ~35 dk · sağlamlık analizi ~30 dk

---

## 6. Bilinen sınırlılıklar

- **İki hastane:** Dış doğrulama tek bir hastaneye (B) yapıldı.
- **Kayıt kesilmesi:** Tam kayıt skorları iyimser; ilk 48 saatte LightGBM 0,451 yerine 0,234 alıyor, B hastanesinde SIRS'ten ayırt edilemiyor (bkz. Aşama 9).
- **Yeni hastane yerel veri gerektiriyor:** Uyarlama yapılmadan B'nin ilk 48 saatinde hiçbir sürüm SIRS'ten belirgin şekilde iyi değil (Aşama 10); ince ayarın güvenilir olması için ~5.000 yerel hasta gerekiyor (Aşama 11). Sadece bir yeni hastane test edildi.
- **Sınırlı adalet analizi:** Veri setinde etnik köken ya da sosyoekonomik bilgi yok; sadece yaş, cinsiyet ve yoğun bakım tipi incelenebildi (Aşama 12).
- **Etiket tanımı:** SepsisLabel, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; gerçek klinik tanı zamanı farklı olabilir.
- **Sınırlı ayar:** Hiperparametre araması yapılmadı; modeller makul varsayılanlarla eğitildi.
- **Çok erken alarmlar:** Sepsis hastalarının %57'sinde ilk alarm 12 saatten daha erken geliyor; çözülmedi.
- **Prospektif değil:** Gerçek bir yoğun bakımda, klinisyenlerle test edilmedi.
- **Kodun yazarı:** Kod bu projede Claude Code ile yazıldı. Projeyi sunmadan önce her adımın anlaşılması gerekiyor (bkz. bölüm 8).

---

## 7. Gelecekte yapılabilecekler

Öncelik sırasına göre. ⭐ ile işaretliler en çok değer katacak olanlar.

### A. Görünürlük (kısa vadeli, birkaç saat)
- [x] ⭐ **Kod lisansı seçmek:** Kod MIT; veri ve türetilmiş dosyalar ODbL (`LICENSE`).
- [x] ⭐ **GitHub'a yüklemek:** 6 Kasım 2026'da gizli depo olarak yüklendi.
- [ ] **Depoyu herkese açık yapmak:** Lisans, ODbL kaynak notu ve güvenlik güncellemeleri hazır; sadece GitHub'da görünürlüğü değiştirmek kalıyor (Settings → General → Danger Zone).
- [x] ⭐ **İngilizce README:** `README.md` artık İngilizce ve ayrıntılı (6 İngilizce grafik, akış diyagramı, aşama aşama anlatım). Türkçe sürüm `README.tr.md`. Ayrıntılı raporlar Türkçe kaldı.
- [x] **Panel ekran görüntüsü:** README'nin en üstünde; README ayrıca sonuç ve kısayol grafikleri ile bir akış diyagramı içeriyor.
- [x] **Panelin kısa GIF'i:** README'nin üstünde hareketli hasta oynatması (`assets/demo*.gif`).
- [x] **GitHub Actions:** Testler her push'ta Python 3.11 ile çalışıyor; tam veri isteyen panel testleri atlanıyor, panel demo modunda test ediliyor.
- [x] **Kütüphane sürümlerini sabitlemek:** `requirements.txt` ve `app/requirements.txt` kesin sürümlerle.
- [x] **Model kartı ve kaynak gösterme:** `MODEL_CARD.md` / `MODEL_CARD.tr.md` (kullanım amacı, performans, kalibrasyon, alt gruplar, başarısızlık durumları) ve GitHub'ın "Cite this repository" düğmesi için `CITATION.cff`.

### B. Modeli geliştirmek
- [x] ⭐ **Kayıt kesilmesinden etkilenmeyen değerlendirme:** Aşama 9'da zaman ufukları ve saat katmanlı AUROC ile yapıldı.
- [x] ⭐ **Kısayola dayanamayan eğitim:** Aşama 10'da yapıldı; aynı hastanede neredeyse bedelsiz, ama başka hastaneye taşınmayı düzeltmiyor.
- [x] ⭐ **Hastaneye uyarlama:** Aşama 11'de yapıldı; ~5.000 yerel hastayla ince ayar işe yarıyor, sadece eşik ayarı yaramıyor.
- [ ] ⭐ **Daha az veriyle uyarlama:** Küçük örneklerdeki dalgalanmayı azaltmak: eşiği çapraz doğrulamayla seçmek, daha temkinli ince ayar (daha az ağaç, düzenlileştirme), yerel veri biriktikçe sürekli güncellenen model.
- [ ] ⭐ **Çok erken alarmları azaltmak:** Alarm zamanlamasını doğrudan hedefleyen bir kayıp fonksiyonu ya da "sepsise kaç saat var" tahmini (time-to-event / survival modeli).
- [ ] **Hiperparametre araması:** Optuna ile LightGBM ve Transformer için.
- [x] **Kalibrasyon:** Aşama 12'de yapıldı; kendi hastanesinde iyi kalibre, yeni hastanede Platt ile ~1.000–5.000 hastayla düzeliyor.
- [ ] **Tohum topluluğu:** Farklı tohumlarla eğitilen modellerin ortalamasını almak; özellikle LightGBM'in tohum değişkenliğini azaltır.
- [ ] **Gerçek GRU-D:** Eksik değerleri zamanla ortalamaya doğru "sönümleyen" orijinal GRU-D mimarisi.

### C. Değerlendirmeyi derinleştirmek
- [x] ⭐ **Alt grup analizi:** Aşama 12'de yapıldı; yaş ve cinsiyete göre anlamlı fark yok, B'de yoğun bakım tipine göre alarm yükü değişiyor.
- [x] **Ünite bilgisini modelden çıkarmak:** Aşama 13'te denendi; bedelsiz ama ünite farkını kapatmıyor.
- [x] **Ünite bazında eşik:** Aşama 14'te yapıldı; yerel veriyle yanlış alarmı eşitleyen eşikler alarm yükünü dengeliyor.
- [ ] ⭐ **Dahili YBÜ'de daha erken yakalama:** Eşik alarmları dengeliyor ama dahili YBÜ'de sepsis hâlâ daha geç yakalanıyor; model tarafında çalışma gerekiyor.
- [x] **Panelde ünite bazında eşik:** Kenar çubuğunda "Alarm eşiği" seçeneği (5 Aralık 2026).
- [ ] **Karar eğrisi analizi** (decision curve analysis); kalibrasyon eğrileri Aşama 12'de yapıldı.
- [ ] **Alarm bazlı metrikler:** Bir alarm çaldığında gerçekten sepsis olma olasılığı (PPV); hemşire açısından en anlamlı metrik.
- [ ] **Başka veri setinde dış doğrulama:** MIMIC-IV ya da eICU. PhysioNet kimlik doğrulaması ve kısa bir eğitim gerekir.

### D. Panel ve ürün
- [ ] **Canlı akış simülasyonu:** Hastanın verisi saat saat "geliyormuş" gibi oynatılıp alarm anı canlı gösterilir.
- [ ] **Doğal dilde açıklama:** SHAP sonuçlarını "Ateş yükseldi ve laktat bakıldı, risk arttı" gibi cümlelere çevirmek.
- [ ] **Paneli internete koymak:** Streamlit Community Cloud. Veri lisansı ve boyut nedeniyle küçük bir örnek hasta seti ile.
- [ ] **Docker:** Projeyi başka bir bilgisayarda tek komutla çalıştırmak.

### E. Akademik
- [ ] **Literatür taraması:** PhysioNet 2019 üzerine yapılmış çalışmalar; kayıt kesilmesi gözlemi daha önce raporlanmış mı?
- [x] **Makale taslağı:** [paper/SepsisAI_paper.md](paper/SepsisAI_paper.md), İngilizce, tüm aşamaların bulguları (29 Kasım 2026). Göndermeden önce: kaynakları ve literatürü kontrol etmek, kurum bilgisi eklemek, PDF/LaTeX'e çevirmek.
- [ ] **Türkçe sürüm / başvuru:** Taslağı TÜBİTAK 2209-A ya da bir Türkçe sempozyum için uyarlamak.
- [ ] **Blog / Medium yazısı:** Teknik olmayan okuyucular için kısa bir anlatım.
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
