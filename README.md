<div align="center">

# 🩺 SepsisAI

### Yoğun bakım verisinden sepsisin klinik tanıdan saatler önce tahmini

Gerçek yoğun bakım verisiyle uçtan uca bir makine öğrenmesi projesi:
özellik mühendisliği, LightGBM ve derin öğrenme, SHAP açıklamaları, alarm dengesi ve etkileşimli bir panel.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2a78d6)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-panel-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Testler](https://img.shields.io/badge/testler-29%20ge%C3%A7ti-0ca30c)](#testler)
[![Veri](https://img.shields.io/badge/veri-PhysioNet%202019-52514e)](https://physionet.org/content/challenge-2019/1.0.0/)

[Sonuçlar](#sonuçlar) · [Nasıl çalışır](#nasıl-çalışır) · [Önemli bulgular](#önemli-bulgular) · [Panel](#yoğun-bakım-paneli) · [Kurulum](#kurulum) · [Raporlar](#raporlar)

</div>

<br>

![SepsisAI yoğun bakım paneli](reports/figures/panel.png)

<p align="center"><sub>Panelde bir test hastasının yoğun bakım süreci: model, klinik sepsis anından (kırmızı çizgi) 7 saat önce alarm veriyor (▲); yeşil bant ideal alarm penceresi.</sub></p>

> [!WARNING]
> Bu proje eğitim ve araştırma amaçlıdır. Klinik karar vermek için kullanılamaz.

---

## Neden bu proje?

**Sepsis**, vücudun bir enfeksiyona verdiği aşırı tepkidir ve yoğun bakımdaki en ölümcül durumlardan biridir. Tanı gecikince her saat ölüm riskini artırır. Bu proje şu soruya cevap arıyor:

> *Bir hastanın sepsise gireceğini, doktorlar fark etmeden saatler önce, sadece rutin ölçümlerden (nabız, tansiyon, ateş, kan tahlilleri) tahmin edebilir miyiz? Ve bu tahmin başka bir hastanede de işe yarar mı?*

<div align="center">

| 🏥 Hasta | ⏱️ Saatlik kayıt | 🧪 Değişken | 🤖 Model | 📄 Rapor | ✅ Test |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **40.336** | **1,55 milyon** | **40 → 194 özellik** | **6** | **8** | **29** |

</div>

---

## Sonuçlar

![Modellerin utility skorları ve güven aralıkları](reports/figures/sonuc_ozet.png)

Skor, [PhysioNet 2019 yarışmasının](https://physionet.org/content/challenge-2019/1.0.0/) resmi **normalize utility** ölçütü: sepsisten 12–6 saat önce verilen alarm tam puan alır, geç kalan alarm daha az puan alır, kaçırılan sepsis ve gereksiz alarm cezalandırılır. **1** kusursuz zamanlama, **0** hiç alarm vermemek demektir.

| Model | İç test | A → A | A → B (dış doğrulama) |
|---|:---:|:---:|:---:|
| **LightGBM** (194 özellik) | **0,451** <sub>[0,414–0,489]</sub> | **0,422** <sub>[0,374–0,468]</sub> | 0,262 <sub>[0,237–0,290]</sub> |
| LightGBM (zaman bilgisi yok) | 0,419 <sub>[0,378–0,458]</sub> | 0,364 <sub>[0,319–0,414]</sub> | 0,240 <sub>[0,215–0,264]</sub> |
| Nedensel Transformer | 0,365 <sub>[0,324–0,401]</sub> | 0,380 <sub>[0,329–0,426]</sub> | **0,272** <sub>[0,245–0,299]</sub> |
| GRU | 0,369 <sub>[0,328–0,408]</sub> | 0,325 <sub>[0,269–0,373]</sub> | 0,164 <sub>[0,137–0,191]</sub> |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| SIRS (klinik kural) | 0,083 | 0,053 | −0,014 |

<sub>Köşeli parantez: %95 hasta bazlı bootstrap güven aralığı (1.000 çekiliş). **İç test:** iki hastane karışık, hasta bazlı %70/%15/%15 bölme. **A → A / A → B:** model sadece A hastanesinde eğitildi; A'nın test hastalarında ve hiç görmediği B hastanesinde ölçüldü. Yarışmanın kazanan skoru (~0,36) eğitimde bulunmayan üçüncü bir hastaneyi de içeren gizli bir test setinden geldiği için doğrudan karşılaştırılamaz.</sub>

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
    I --> K["🩺 Yoğun bakım paneli"]
    J --> K
```

| Adım | Ne yapılıyor | Neden önemli |
|---|---|---|
| **Veri** | 40.336 hastanın saatlik vital ve tahlil verisi indirilip tek tabloda birleştiriliyor | Laboratuvar değerlerinin %83–99'u eksik; sepsis saatleri tüm saatlerin sadece %1,8'i |
| **Değerlendirme** | Hasta bazlı bölme, resmi utility skoru, A'da eğit / B'de test et | Aynı hastanın saatleri hem eğitimde hem testte olursa skor sahte şekilde yükselir |
| **Özellikler** | Son değer, ölçüm sıklığı, 6 saatlik trendler, SIRS / qSOFA / SOFA-lite | Hepsi sadece geçmişi kullanır; testler modelin geleceği göremediğini doğrular |
| **Modeller** | Klinik kurallar, lojistik regresyon, LightGBM, GRU, nedensel Transformer | Basit referanslardan derin öğrenmeye adil bir karşılaştırma |
| **Açıklama** | Her tahmin için SHAP değerleri | Skor tek başına modelin *neden* iyi olduğunu söylemez |
| **Sağlamlık** | 1.000 çekilişlik bootstrap ve 3 farklı rastgele tohum | 0,01'lik farkların gerçek mi gürültü mü olduğunu ayırmak için |

---

## Önemli bulgular

### 1. Model klinik kuralları açık ara geçiyor, ama başka hastanede zorlanıyor

LightGBM iç testte **0,451** alırken yaygın klinik tarama kuralı SIRS **0,083**'te kalıyor. Ancak sadece A hastanesinde eğitilen aynı model, A'nın test hastalarında **0,422**, hiç görmediği B hastanesinde **0,262** alıyor. Hastaneler farklı ölçüm alışkanlıklarına sahip; örneğin EtCO2 A hastanesinde hiç ölçülmemiş.

### 2. Veri setinde gizli bir kısayol var

![Kayıtta kalan hastalar arasında sepsis oranı](reports/figures/kisayol.png)

Sepsis hastalarının kaydı klinik sepsis anından **en fazla ~3 saat sonra kesiliyor**; sepsis olmayan hastaların kayıtlarının ise **%99,4'ü 60 saatten kısa**. Grafikteki 60. saat civarındaki ani sıçrama bundan kaynaklanıyor: **72. saatte hâlâ kayıtta olan hastaların %83'ü sepsis hastası**. Model de bu yüzden "yoğun bakımdaki saat" özelliğini güçlü bir kısayol olarak kullanıyor; tam modelin alarmlarının **%40'ında** en büyük gerekçe bu.

Bu bir veri sızıntısı değil, çünkü model gelecekteki kayıt bitişini göremez. Ama gerçek bir yoğun bakımda aynı şekilde çalışmaz. Bulgu, skordaki küçük bir düşüşün (zaman bilgisi çıkarılınca 0,451 → 0,419) gizlediği şeyi **SHAP ile tek tek alarmlara bakınca** ortaya çıktı.

### 3. Model neye bakıyor?

<table>
<tr>
<td width="50%"><img src="reports/figures/shap_onem.png" alt="SHAP özellik önemi"></td>
<td width="50%">

En güçlü sinyaller, **bir tahlilin ne zaman istendiği**: FiO2 (solunum desteği) ve laktat (sepsis şüphesinde istenen tahlil). Yani klinisyenin şüphesi modelin önemli bir girdisi.

Zaman bilgisi olmayan modelde alarm gerekçeleri klinik olarak daha anlamlı: FiO2 ve laktat ölçümü, ateş ve SIRS puanı.

Panelde her saat için riski en çok artıran (kırmızı) ve azaltan (mavi) özellikler görülebiliyor.

</td>
</tr>
</table>

### 4. Daha az alarm, aynı başarı

<table>
<tr>
<td width="50%"><img src="reports/figures/alarm_dengesi.png" alt="Yanlış alarm ile zamanında yakalama dengesi"></td>
<td width="50%">

Çok fazla boşuna alarm veren bir sistemi hemşireler bir süre sonra duymazdan gelir (**alarm yorgunluğu**). Alarm kuralları karşılaştırıldı:

| Kural | Utility | Zamanında yakalanan | Günlük yeni alarm |
|---|:---:|:---:|:---:|
| Ham skor | 0,451 | %82 | 0,47 |
| **3 saat ortalama** | **0,450** | %80 | **0,33** |
| Yanlış alarm ≤ %10 | 0,321 | %56 | 0,19 |

Risk skorunun son 3 saatlik ortalamasına bakmak, skoru neredeyse değiştirmeden yeni alarmları **%29 azaltıyor**.

</td>
</tr>
</table>

### 5. Transformer, LightGBM'i geçmiyor ama daha kararlı

Tek bir eğitimde Transformer B hastanesinde LightGBM'den iyi görünüyordu (0,272 ve 0,262). Bu fark test edildi:

- **B'deki fark ayırt edilemiyor:** +0,010 <sub>[−0,007, +0,026]</sub>. Üç tohumun ortalamasında ikisi de **0,268**.
- **Hastane değişince Transformer daha az kaybediyor:** 0,107 ve 0,159, fark anlamlı. Ama bunun sebebi A'da daha düşük başlaması.
- **Transformer tohumlar arasında daha kararlı:** std 0,005 ve 0,013.

---

## Yoğun bakım paneli

```bash
streamlit run app/panel.py
```

Tarayıcıda `http://localhost:8501` adresi açılır. Panelin üç sekmesi var:

| Sekme | İçerik |
|---|---|
| 🩺 **Hasta takibi** | Bir test hastasının yoğun bakım sürecini saat saat oynatır: vital bulgular, risk skoru, alarm anı, gerçek sepsis anı ve seçilen saatte modelin gerekçesi (SHAP). Model (tam / zaman bilgisi yok), alarm kuralı (ham / 3 saatlik ortalama) ve veri seti (iç test / B hastanesi) seçilebilir. Hastalar durumlarına göre filtrelenebilir: zamanında yakalanan, kaçırılan, yanlış alarm alan... |
| 📊 **Model karşılaştırması** | Tüm modellerin skorları, alarm kuralları ve özet grafikler |
| ℹ️ **Proje hakkında** | Veri, yöntem, bulgular ve sınırlılıklar |

Panel için önce 8, 10 ve 13. adımların çalıştırılmış olması gerekir; eksik dosya varsa panel hangi script'in çalıştırılacağını söyler.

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
> Proje OneDrive gibi senkronize edilen bir klasördeyse sanal ortamı klasörün dışında oluşturmak daha iyi olur; aksi halde binlerce kütüphane dosyası senkronize edilmeye çalışılır.

### Çalıştırma sırası

Tüm script'ler sabit bir rastgele tohum kullanır; aynı sonuçları yeniden üretir.

<details>
<summary><b>16 adımın tamamını göster</b></summary>

<br>

| Adım | Komut | Ne yapar | Süre |
|:---:|---|---|:---:|
| 1 | `python scripts/01_download_data.py` | ~40.000 hasta dosyasını PhysioNet'ten indirir (yarıda kalırsa kaldığı yerden devam eder) | ~1 sa |
| 2 | `python scripts/02_build_parquet.py` | Tek tabloda birleştirir → `data/processed/sepsis.parquet` | 1 dk |
| 3 | `python scripts/03_eda.py` | Keşif analizi → `reports/01_kesif_analizi.md` | 1 dk |
| 4 | `python scripts/04_make_splits.py` | Hasta bazlı bölmeler → `splits/` | sn |
| 5 | `python scripts/05_baselines.py` | Klinik kural referansları → `reports/02_degerlendirme.md` | sn |
| 6 | `python scripts/06_build_features.py` | 194 saatlik özellik → `data/processed/features.parquet` | 1 dk |
| 7 | `python scripts/07_feature_signal.py` | Özellik sinyali → `reports/03_ozellikler.md` | 2 dk |
| 8 | `python scripts/08_train_models.py` | Lojistik regresyon ve LightGBM, üç düzende | 7 dk |
| 9 | `python scripts/09_report_models.py` | → `reports/04_modeller.md` | sn |
| 10 | `python scripts/10_train_deep.py` | GRU ve nedensel Transformer | 35 dk |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_derin_ogrenme.md` | sn |
| 12 | `python scripts/12_explain_shap.py` | SHAP → `reports/06_aciklanabilirlik.md` | 3 dk |
| 13 | `python scripts/13_alarm_policy.py` | Alarm dengesi → `reports/06_alarm_dengesi.md` | 3 dk |
| 14 | `python scripts/14_robustness.py` | Tohum değişkenliği ve bootstrap güven aralıkları | 30 dk |
| 15 | `python scripts/15_final_report.py` | Final raporu → `reports/08_sonuclar.md` | sn |
| 16 | `python scripts/16_readme_figures.py` | README grafikleri → `reports/figures/` | sn |

</details>

### Testler

```bash
pytest tests
```

29 test şunları doğrular:
- Vektörel utility skorunun **resmi PhysioNet koduyla birebir aynı** sonucu verdiğini
- Özelliklerin ve dizi modellerinin **gelecekten ya da başka hastalardan bilgi sızdırmadığını**
- Bootstrap güven aralıklarının tutarlılığını
- Panelin hatasız açıldığını (veri yoksa bu testler atlanır)

---

## Proje yapısı

```
SepsisAI/
├── app/panel.py              Streamlit yoğun bakım paneli
├── scripts/                  sırayla çalışan adımlar (01–16)
├── src/sepsisai/
│   ├── config.py             yollar, değişken listeleri, tohum
│   ├── features.py           194 nedensel özellik + Türkçe adlar
│   ├── sequences.py          derin modeller için hasta dizileri
│   ├── deep.py               GRU ve nedensel Transformer
│   ├── deep_training.py      dizi modellerinin eğitimi
│   ├── modeling.py           LightGBM eğitimi, yükleme, SHAP
│   ├── metrics.py            utility skoru, alarm yükü metrikleri
│   └── stats.py              bootstrap güven aralıkları
├── tests/                    29 test
├── reports/                  8 rapor, grafikler, sonuç dosyaları
├── splits/                   hasta bazlı bölmeler (her deney aynı hastalarla)
├── PROJE_DURUMU.md           proje geçmişi, kararlar ve yol haritası
└── data/, models/            veri ve modeller (Git'e girmez, script'lerle üretilir)
```

### Kullanılan teknolojiler

| Alan | Araçlar |
|---|---|
| Veri | pandas, NumPy, PyArrow (Parquet) |
| Makine öğrenmesi | scikit-learn, LightGBM |
| Derin öğrenme | PyTorch (GRU, Transformer) |
| Açıklanabilirlik | TreeSHAP (LightGBM) |
| Görselleştirme ve panel | Matplotlib, Seaborn, Plotly, Streamlit |
| Test | pytest, Streamlit AppTest |

---

## Raporlar

| | Rapor | İçerik |
|:---:|---|---|
| 1 | [Keşif analizi](reports/01_kesif_analizi.md) | Veri boyutu, eksik veri, sepsis ne zaman başlıyor |
| 2 | [Değerlendirme kurgusu](reports/02_degerlendirme.md) | Utility skoru, bölmeler, klinik kurallar |
| 3 | [Özellik mühendisliği](reports/03_ozellikler.md) | 194 özellik ve sinyalleri |
| 4 | [LightGBM ve lojistik regresyon](reports/04_modeller.md) | İlk modeller, hastane farkı |
| 5 | [GRU ve Transformer](reports/05_derin_ogrenme.md) | Ham dizilerden öğrenen modeller |
| 6 | [Açıklanabilirlik](reports/06_aciklanabilirlik.md) · [Alarm dengesi](reports/06_alarm_dengesi.md) | SHAP, kısayol bulgusu, alarm kuralları |
| 8 | [**Sonuçlar**](reports/08_sonuclar.md) | Güven aralıkları, karşılaştırmalar, sınırlılıklar |
| | [**Proje durumu ve yol haritası**](PROJE_DURUMU.md) | Yapılanlar, kararlar, sonraki adımlar |

---

## Sınırlılıklar

- **İki hastane:** Dış doğrulama tek bir hastaneye (B) yapıldı.
- **Kayıt kesilmesi:** Sepsis hastalarının kayıtlarının kesilmesi bazı özellikleri gerçekte olduğundan daha bilgilendirici gösteriyor; skorlar iyimser olabilir.
- **Çok erken alarmlar:** Sepsis hastalarının %57'sinde ilk alarm 12 saatten daha erken geliyor.
- **Sınırlı ayar:** Sistematik bir hiperparametre araması yapılmadı.
- **Prospektif değil:** Model gerçek zamanlı bir yoğun bakımda test edilmedi.

Sonraki adımlar (kayıt kesilmesinden etkilenmeyen değerlendirme, alt grup analizi, kalibrasyon, başka veri setinde doğrulama...) için: [PROJE_DURUMU.md](PROJE_DURUMU.md#7-gelecekte-yapılabilecekler)

---

## Veri

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): iki hastaneden 40.336 anonim yoğun bakım hastası, saatlik 40 değişken (8 vital bulgu, 26 laboratuvar, 6 demografi/yatış bilgisi). Veri **ODC Open Database License (ODbL)** ile lisanslıdır ve bu depoda bulunmaz; 1. adım PhysioNet'ten indirir.

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217.

---

## Geliştirici

<table>
<tr>
<td align="center">
<a href="https://github.com/betulaltunyuva"><img src="https://github.com/betulaltunyuva.png" width="100" alt="Betül ALTUNYUVA"><br><b>Betül ALTUNYUVA</b></a><br>
<sub><a href="https://github.com/betulaltunyuva">@betulaltunyuva</a></sub>
</td>
</tr>
</table>
