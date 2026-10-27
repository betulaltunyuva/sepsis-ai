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

Testler: `pytest tests` (utility skorunun resmi kodla aynı sonucu verdiğini ve özelliklerin gelecekten/başka hastalardan bilgi sızdırmadığını doğrular)

## Yol haritası

- [x] 1. Veriyi tanımak (indirme, birleştirme, keşif analizi)
- [x] 2. Değerlendirme kurgusu (hasta bazlı bölme, A→B testi, resmi utility skoru)
- [x] 3. Özellik mühendisliği (eksiklik göstergeleri, trendler, klinik skorlar)
- [ ] 4. İlk modeller (lojistik regresyon, LightGBM)
- [ ] 5. Derin öğrenme (GRU / Transformer)
- [ ] 6. Açıklanabilirlik (SHAP) ve alarm eşiği
- [ ] 7. Streamlit yoğun bakım paneli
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
