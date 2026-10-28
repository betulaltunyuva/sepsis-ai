# SepsisAI

Yoğun bakım hastalarının saatlik vital bulgu ve laboratuvar verilerinden **sepsisi klinik tanıdan saatler önce tahmin eden** bir makine öğrenmesi projesi: veri hazırlama, özellik mühendisliği, LightGBM ve derin öğrenme (GRU, nedensel Transformer) modelleri, SHAP açıklamaları, alarm dengesi analizi ve etkileşimli bir yoğun bakım paneli.

> ⚠️ Bu proje eğitim ve araştırma amaçlıdır. Klinik karar vermek için kullanılamaz.

## Öne çıkanlar

- **LightGBM, klinik kurallardan çok daha iyi:** iç testte utility 0,451 (SIRS: 0,083).
- **Başka hastaneye taşınınca skor düşüyor:** A'da eğitilen LightGBM, A'nın test hastalarında 0,422, hiç görmediği B hastanesinde 0,262 alıyor.
- **Transformer B'de LightGBM'i geçmiyor ama daha kararlı:** B'de fark ayırt edilemiyor (+0,010 [-0,007, +0,026]; tohum ortalamaları ikisi de 0,268), ama Transformer hastane değişince anlamlı olarak daha az kaybediyor ve tohumlar arasında daha kararlı.
- **Veri setine özgü bir kısayol bulundu:** sepsis hastalarının kayıtları sepsis anından ~3 saat sonra kesiliyor; 72. saatte hâlâ kayıtta olan hastaların ~%83'ü sepsis hastası. Model "yoğun bakımdaki saat" özelliğini bu yüzden güçlü bir kısayol olarak kullanıyor (alarmların ~%40'ında en büyük gerekçe). Bu bir sızıntı değil, ama gerçek kullanımda aynı şekilde çalışmaz.
- **Alarm yükü:** "3 saatlik ortalama" alarm kuralı, skoru neredeyse değiştirmeden yeni alarm sayısını ~%30 azaltıyor.

Tüm sonuçlar, güven aralıkları ve sınırlılıklar: **[reports/08_sonuclar.md](reports/08_sonuclar.md)**

Projenin geçmişi, alınan kararlar ve sonraki adımlar: **[PROJE_DURUMU.md](PROJE_DURUMU.md)**

## Sonuçlar

Normalize utility (PhysioNet 2019 resmi skoru; 1 = kusursuz zamanlama, 0 = hiç alarm vermemek), köşeli parantezde %95 hasta bazlı bootstrap güven aralığı:

| Model | İç test | A → A | A → B (dış doğrulama) |
|---|---|---|---|
| **LightGBM** (194 özellik) | **0,451** [0,414, 0,489] | **0,422** [0,374, 0,468] | 0,262 [0,237, 0,290] |
| LightGBM (zaman bilgisi yok) | 0,419 [0,378, 0,458] | 0,364 [0,319, 0,414] | 0,240 [0,215, 0,264] |
| Nedensel Transformer | 0,365 [0,324, 0,401] | 0,380 [0,329, 0,426] | **0,272** [0,245, 0,299] |
| GRU | 0,369 [0,328, 0,408] | 0,325 [0,269, 0,373] | 0,164 [0,137, 0,191] |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| SIRS (klinik kural) | 0,083 | 0,053 | -0,014 |

- **İç test:** iki hastane karışık, hasta bazlı %70/%15/%15 bölme
- **A → A / A → B:** model sadece A hastanesinde eğitildi; A'nın test hastalarında ve hiç görmediği B hastanesinde ölçüldü
- Yarışmanın kazanan skoru (~0,36), eğitimde bulunmayan üçüncü bir hastaneyi de içeren gizli bir test setinden geliyordu; doğrudan karşılaştırılamaz.

## Panel

```bash
streamlit run app/panel.py
```

- **Hasta takibi:** test setindeki bir hastanın yoğun bakım sürecini saat saat oynatır: vital bulgular, risk skoru, alarm anı, gerçek sepsis anı ve seçilen saatte modelin neden o riski verdiği (SHAP). Model (tam / zaman bilgisi yok) ve alarm kuralı (ham / 3 saatlik ortalama) seçilebilir.
- **Model karşılaştırması:** tüm modellerin skorları ve alarm kuralları.
- **Proje hakkında:** veri, yöntem, bulgular ve sınırlılıklar.

Panel için önce 8, 10 ve 13. adımlar çalıştırılmış olmalı; eksik dosya varsa panel hangi script'in çalıştırılacağını söyler.

## Veri

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): iki hastaneden 40.336 yoğun bakım hastası, 1,55 milyon saatlik kayıt, saatlik 40 değişken (8 vital, 26 laboratuvar, 6 demografi/yatış). Veri lisansı: ODC Open Database License (ODbL). Veri bu depoda **bulunmaz**; 1. adım PhysioNet'ten indirir.

`SepsisLabel`, klinik sepsis anından (t_sepsis) **6 saat önce** 1 olur; yani model sepsisi gerçekleşmeden önce yakalamayı öğrenir.

## Kurulum

Python 3.10+ gerekir. GPU gerekmez; her şey normal bir laptopta CPU ile çalışır.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> Proje OneDrive gibi senkronize edilen bir klasördeyse sanal ortamı klasör dışında oluşturmak daha iyi olur; aksi halde binlerce kütüphane dosyası senkronize edilmeye çalışılır.

## Çalıştırma sırası

| Adım | Komut | Ne yapar |
|---|---|---|
| 1 | `python scripts/01_download_data.py` | ~40.000 hasta dosyasını indirip hastane başına bir zip'e koyar (~1 saat; yarıda kalırsa tekrar çalıştırın, kaldığı yerden devam eder) |
| 2 | `python scripts/02_build_parquet.py` | Hepsini `data/processed/sepsis.parquet` tablosunda birleştirir |
| 3 | `python scripts/03_eda.py` | Keşif analizi → `reports/01_kesif_analizi.md` |
| 4 | `python scripts/04_make_splits.py` | Hasta bazlı train/val/test ve A→B bölmeleri → `splits/` |
| 5 | `python scripts/05_baselines.py` | Klinik kural referans skorları → `reports/02_degerlendirme.md` |
| 6 | `python scripts/06_build_features.py` | 194 saatlik özellik → `data/processed/features.parquet` |
| 7 | `python scripts/07_feature_signal.py` | Özelliklerin tek başına sinyali → `reports/03_ozellikler.md` |
| 8 | `python scripts/08_train_models.py` | Lojistik regresyon ve LightGBM, üç düzende (~7 dk) |
| 9 | `python scripts/09_report_models.py` | → `reports/04_modeller.md` |
| 10 | `python scripts/10_train_deep.py` | GRU ve nedensel Transformer (~35 dk) |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_derin_ogrenme.md` |
| 12 | `python scripts/12_explain_shap.py` | SHAP açıklamaları → `reports/06_aciklanabilirlik.md` (~3 dk) |
| 13 | `python scripts/13_alarm_policy.py` | Alarm kuralları ve çalışma noktaları → `reports/06_alarm_dengesi.md` (~3 dk) |
| 14 | `python scripts/14_robustness.py` | Tohum değişkenliği ve bootstrap güven aralıkları (~30 dk) |
| 15 | `python scripts/15_final_report.py` | Final raporu → `reports/08_sonuclar.md` |

Tüm script'ler sabit rastgele tohum kullanır; aynı sonuçları yeniden üretir.

## Testler

```bash
pytest tests
```

29 test şunları doğrular:
- vektörel utility skorunun resmi PhysioNet koduyla birebir aynı sonucu verdiğini
- özelliklerin ve dizi modellerinin (GRU, Transformer) gelecekten ya da başka hastalardan bilgi sızdırmadığını
- bootstrap güven aralıklarının tutarlılığını
- panelin hatasız açıldığını (veri yoksa bu testler atlanır)

## Raporlar

| Hafta | Rapor |
|---|---|
| 1 | [Keşif analizi](reports/01_kesif_analizi.md) |
| 2 | [Değerlendirme kurgusu ve klinik kurallar](reports/02_degerlendirme.md) |
| 3 | [Özellik mühendisliği](reports/03_ozellikler.md) |
| 4 | [LightGBM ve lojistik regresyon](reports/04_modeller.md) |
| 5 | [GRU ve Transformer](reports/05_derin_ogrenme.md) |
| 6 | [Açıklanabilirlik (SHAP)](reports/06_aciklanabilirlik.md) · [Alarm dengesi](reports/06_alarm_dengesi.md) |
| 8 | [**Sonuçlar, güven aralıkları ve sınırlılıklar**](reports/08_sonuclar.md) |

## Klasör yapısı

```
app/               Streamlit paneli
data/              indirilen ve işlenen veri (git'e girmez)
models/            eğitilmiş modeller (git'e girmez, script'lerle yeniden üretilir)
reports/           analiz raporları, grafikler ve sonuç dosyaları
scripts/           sırayla çalıştırılan adımlar (01-15)
splits/            hasta bazlı veri bölmeleri (git'e girer, her deney aynı bölmeyi kullanır)
src/sepsisai/      ortak kod: özellikler, diziler, modeller, metrikler, istatistik
tests/             testler
```

## Sınırlılıklar

- Sadece iki hastane; dış doğrulama tek bir hastaneye (B) yapıldı.
- Sepsis hastalarının kayıtlarının kesilmesi bazı özellikleri gerçekte olduğundan daha bilgilendirici gösteriyor; skorlar iyimser olabilir.
- Sınırlı hiperparametre araması; model gerçek zamanlı bir yoğun bakımda test edilmedi.

Ayrıntılar: [reports/08_sonuclar.md](reports/08_sonuclar.md)
