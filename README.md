# SepsisAI

Yoğun bakım hastalarının saatlik vital bulgu ve laboratuvar verilerinden **sepsisi klinik tanıdan saatler önce tahmin eden** bir makine öğrenmesi projesi.

> ⚠️ Bu proje eğitim ve araştırma amaçlıdır. Klinik karar vermek için kullanılamaz.

## Veri

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/), iki hastaneden ~40.000 yoğun bakım hastası, saatlik 40 değişken (8 vital, 26 laboratuvar, 6 demografi/yatış). Lisans: ODC Open Database License (ODbL).

`SepsisLabel`, klinik sepsis anından (t_sepsis) **6 saat önce** 1 olur; yani model, sepsisi gerçekleşmeden önce yakalamayı öğrenir.

## Kurulum

```bash
python -m venv C:\Users\huawei\.venvs\sepsisai
C:\Users\huawei\.venvs\sepsisai\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

> Sanal ortam OneDrive dışında tutulur; aksi halde OneDrive binlerce kütüphane dosyasını senkronize etmeye çalışır.

## Çalıştırma sırası

| Adım | Komut | Ne yapar |
|---|---|---|
| 1 | `python scripts/01_download_data.py` | ~40.000 hasta dosyasını indirip hastane başına bir zip'e koyar (yarıda kalırsa tekrar çalıştırın, kaldığı yerden devam eder; ~1 saat sürebilir) |
| 2 | `python scripts/02_build_parquet.py` | Hepsini `data/processed/sepsis.parquet` tablosunda birleştirir |
| 3 | `python scripts/03_eda.py` | Keşif analizini `reports/01_kesif_analizi.md` olarak üretir |
| 4 | `python scripts/04_make_splits.py` | Hasta bazlı train/val/test ve A→B bölmelerini `splits/` altına yazar |
| 5 | `python scripts/05_baselines.py` | Klinik kural referans skorlarını `reports/02_degerlendirme.md` olarak üretir |
| 6 | `python scripts/06_build_features.py` | 194 saatlik özelliği `data/processed/features.parquet` olarak üretir |
| 7 | `python scripts/07_feature_signal.py` | Özelliklerin tek başına sinyalini `reports/03_ozellikler.md` olarak raporlar |
| 8 | `python scripts/08_train_models.py` | Lojistik regresyon ve LightGBM'i üç düzende eğitir (~7 dk) |
| 9 | `python scripts/09_report_models.py` | Model sonuçlarını `reports/04_modeller.md` olarak raporlar |
| 10 | `python scripts/10_train_deep.py` | GRU ve nedensel Transformer'ı eğitir (CPU'da ~35 dk) |
| 11 | `python scripts/11_report_deep.py` | Derin öğrenme sonuçlarını `reports/05_derin_ogrenme.md` olarak raporlar |
| 12 | `python scripts/12_explain_shap.py` | SHAP açıklamaları: `reports/06_aciklanabilirlik.md` (~3 dk) |
| 13 | `python scripts/13_alarm_policy.py` | Alarm kuralları ve çalışma noktaları: `reports/06_alarm_dengesi.md` (~3 dk) |

## Panel

Üç sekme (önce 8, 10 ve 13. adımlar çalıştırılmış olmalı; eksik dosya varsa panel hangi script'in çalıştırılacağını söyler):

- **Hasta takibi:** test setindeki bir hastanın yoğun bakım sürecini saat saat oynatır: vital bulgular, risk skoru, alarm anı, gerçek sepsis anı ve seçilen saatte modelin neden o riski verdiği (SHAP). Model (tam / zaman bilgisi yok) ve alarm kuralı (ham / 3 saatlik ortalama) seçilebilir.
- **Model karşılaştırması:** tüm modellerin skorları ve alarm kuralları.
- **Proje hakkında:** veri, yöntem, bulgular ve sınırlılıklar.

```bash
streamlit run app/panel.py
```

## Güncel sonuçlar (test setleri, normalize utility)

| Model | İç test | A → A | A → B (dış doğrulama) |
|---|---|---|---|
| SIRS (klinik kural) | 0,083 | | -0,014 |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| **LightGBM** | **0,451** | **0,422** | 0,262 |
| GRU | 0,369 | 0,325 | 0,164 |
| Nedensel Transformer | 0,365 | 0,380 | **0,272** |

Testler: `pytest tests` (26 test: utility skorunun resmi kodla aynı sonucu verdiği, özelliklerin ve dizi modellerinin gelecekten/başka hastalardan bilgi sızdırmadığı, panelin hatasız açıldığı)

## Önemli bulgu: veri setine özgü bir kısayol

Sepsis hastalarının kayıtları klinik sepsis anından en fazla ~3 saat sonra kesiliyor; sepsis olmayan hastaların kayıtları ise çoğunlukla 2 günden kısa. Bu yüzden 72. saatte hâlâ kayıtta olan hastaların ~%83'ü sepsis hastası ve model "yoğun bakımdaki saat" özelliğini güçlü bir kısayol olarak kullanıyor (alarmların ~%40'ında en büyük gerekçe). Bu bir sızıntı değil, ama gerçek kullanımda aynı şekilde çalışmaz; ayrıntı ve zaman bilgisi olmayan modelle karşılaştırma: `reports/06_aciklanabilirlik.md`.

## Yol haritası

- [x] 1. Veriyi tanımak (indirme, birleştirme, keşif analizi)
- [x] 2. Değerlendirme kurgusu (hasta bazlı bölme, A→B testi, resmi utility skoru)
- [x] 3. Özellik mühendisliği (eksiklik göstergeleri, trendler, klinik skorlar)
- [x] 4. İlk modeller (lojistik regresyon, LightGBM)
- [x] 5. Derin öğrenme (GRU / Transformer)
- [x] 6. Açıklanabilirlik (SHAP) ve alarm eşiği
- [x] 7. Streamlit yoğun bakım paneli
- [ ] 8. Sonuçlar ve sınırlılıklar

## Klasör yapısı

```
data/raw/          indirilen zip arşivleri (git'e girmez)
data/processed/    birleştirilmiş Parquet tablo (git'e girmez)
reports/           analiz raporları ve grafikler
scripts/           sırayla çalıştırılan adımlar
splits/            hasta bazlı veri bölmeleri (git'e girer, her deney aynı bölmeyi kullanır)
src/sepsisai/      ortak kod (ayarlar, metrikler)
tests/             testler
```
