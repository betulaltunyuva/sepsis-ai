# 8. Sonuçlar

## Özet

PhysioNet 2019 verisindeki ~40.000 yoğun bakım hastasında sepsisi klinik tanıdan saatler önce tahmin eden modeller geliştirildi ve yarışmanın resmi *utility* skoruyla, hasta bazlı bölmeler üzerinde değerlendirildi. Aynı hastanelerden gelen test hastalarında en iyi model LightGBM (utility 0.451); klinik kural SIRS ise 0.083. Model yalnızca A hastanesinde eğitilip B hastanesinde test edildiğinde skor belirgin şekilde düşüyor (LightGBM 0.422 → 0.262).

## Ana sonuçlar: utility [%95 güven aralığı]

Güven aralıkları 1000 hasta bazlı bootstrap çekilişiyle hesaplandı (tohum 42 modelleri). Lojistik regresyon ve SIRS için sadece nokta tahmini verildi.

|                              | İç test              | A → A                | A → B                |
|:-----------------------------|:---------------------|:---------------------|:---------------------|
| LightGBM                     | 0.451 [0.414, 0.489] | 0.422 [0.374, 0.468] | 0.262 [0.237, 0.290] |
| LightGBM (zaman bilgisi yok) | 0.419 [0.378, 0.458] | 0.364 [0.319, 0.414] | 0.240 [0.215, 0.264] |
| Nedensel Transformer         | 0.365 [0.324, 0.401] | 0.380 [0.329, 0.426] | 0.272 [0.245, 0.299] |
| GRU                          | 0.369 [0.328, 0.408] | 0.325 [0.269, 0.373] | 0.164 [0.137, 0.191] |
| Lojistik regresyon           | 0.322                | 0.357                | 0.238                |
| SIRS (klinik kural)          | 0.083                | 0.053                | -0.014               |

## Model karşılaştırmaları (eşleştirilmiş bootstrap)

Fark > 0: ilk model daha iyi. `P(fark<=0)`: çekilişlerin kaçında ilk model daha iyi değil.

| test    | karşılaştırma                           |   fark |   alt_%95 |   üst_%95 |   P(fark<=0) | sonuç                                  |
|:--------|:----------------------------------------|-------:|----------:|----------:|-------------:|:---------------------------------------|
| İç test | LightGBM − LightGBM (zaman bilgisi yok) |  0.033 |     0.009 |     0.057 |        0.003 | anlamlı şekilde daha iyi               |
| İç test | Nedensel Transformer − LightGBM         | -0.086 |    -0.113 |    -0.06  |        1     | anlamlı şekilde daha kötü              |
| İç test | Nedensel Transformer − GRU              | -0.004 |    -0.034 |     0.026 |        0.6   | ayırt edilemiyor (aralık 0'ı içeriyor) |
| A → A   | LightGBM − LightGBM (zaman bilgisi yok) |  0.057 |     0.024 |     0.09  |        0.002 | anlamlı şekilde daha iyi               |
| A → A   | Nedensel Transformer − LightGBM         | -0.042 |    -0.077 |    -0.005 |        0.989 | anlamlı şekilde daha kötü              |
| A → A   | Nedensel Transformer − GRU              |  0.055 |     0.015 |     0.095 |        0.004 | anlamlı şekilde daha iyi               |
| A → B   | LightGBM − LightGBM (zaman bilgisi yok) |  0.022 |     0.005 |     0.039 |        0.005 | anlamlı şekilde daha iyi               |
| A → B   | Nedensel Transformer − LightGBM         |  0.01  |    -0.007 |     0.026 |        0.125 | ayırt edilemiyor (aralık 0'ı içeriyor) |
| A → B   | Nedensel Transformer − GRU              |  0.108 |     0.087 |     0.129 |        0     | anlamlı şekilde daha iyi               |

## Hastane değişince kayıp (A → A eksi A → B)

| model                        |   düşüş |   alt_%95 |   üst_%95 |
|:-----------------------------|--------:|----------:|----------:|
| LightGBM                     |   0.159 |     0.106 |     0.213 |
| LightGBM (zaman bilgisi yok) |   0.124 |     0.073 |     0.177 |
| GRU                          |   0.16  |     0.101 |     0.218 |
| Nedensel Transformer         |   0.107 |     0.053 |     0.16  |

Kayıplar arasındaki fark:

| karşılaştırma                           |   fark |   alt_%95 |   üst_%95 |   P(fark<=0) | sonuç            |
|:----------------------------------------|-------:|----------:|----------:|-------------:|:-----------------|
| LightGBM − Nedensel Transformer         |  0.052 |     0.012 |     0.091 |        0.004 | fark anlamlı     |
| GRU − Nedensel Transformer              |  0.052 |     0.006 |     0.097 |        0.013 | fark anlamlı     |
| LightGBM − LightGBM (zaman bilgisi yok) |  0.035 |    -0.003 |     0.072 |        0.034 | ayırt edilemiyor |

## Tohum değişkenliği

A'da eğitilen modeller farklı rastgele tohumlarla yeniden eğitildi (GRU sadece tohum 42):

| test   | model                        |   tohum |   ortalama |     std |   en_düşük |   en_yüksek |
|:-------|:-----------------------------|--------:|-----------:|--------:|-----------:|------------:|
| A → A  | LightGBM                     |       3 |      0.425 |   0.005 |      0.422 |       0.431 |
| A → A  | Nedensel Transformer         |       3 |      0.382 |   0.002 |      0.38  |       0.384 |
| A → A  | LightGBM (zaman bilgisi yok) |       3 |      0.368 |   0.011 |      0.359 |       0.38  |
| A → A  | GRU                          |       1 |      0.325 | nan     |      0.325 |       0.325 |
| A → B  | Nedensel Transformer         |       3 |      0.268 |   0.005 |      0.263 |       0.272 |
| A → B  | LightGBM                     |       3 |      0.268 |   0.013 |      0.258 |       0.283 |
| A → B  | LightGBM (zaman bilgisi yok) |       3 |      0.227 |   0.016 |      0.209 |       0.24  |
| A → B  | GRU                          |       1 |      0.164 | nan     |      0.164 |       0.164 |

## Ana bulgular

1. **LightGBM aynı hastanede en iyisi.** İç testte 0.451; derin modellerden (Transformer 0.365, GRU 0.369) ve klinik kurallardan belirgin şekilde iyi. Elle hazırlanmış özellikler bu veri boyutunda hâlâ çok değerli.
2. **Transformer B hastanesinde LightGBM'den iyi mi?** Fark +0.010 [-0.007, +0.026]: **ayırt edilemiyor (aralık 0'ı içeriyor)**. Tohumlar arasında B'de Transformer 0.263–0.272, LightGBM 0.258–0.283; tohum ortalamaları Transformer 0.268, LightGBM 0.268. 5. haftadaki "Transformer B'de önde" izlenimi (0,272 ve 0,262) tek tohumun gürültüsüydü. A test setinde ise fark -0.042 (anlamlı şekilde daha kötü).
3. **Transformer hastane değişimine daha dayanıklı ve daha kararlı.** Hastane değişince kayıp: LightGBM 0.159, Transformer 0.107; kayıpların farkı +0.052 [+0.012, +0.091] (fark anlamlı). Ama bu daha küçük kayıp, Transformer'ın A'da zaten daha düşük başlamasından kaynaklanıyor: B'de ikisi eşit. Yani Transformer başka hastaneye daha iyi taşınıyor, ama sonunda LightGBM'i geçmiyor. Transformer tohumlar arasında da daha kararlı (B'de std 0.005; LightGBM 0.013).
4. **Zaman bilgisinin katkısı:** iç testte LightGBM − zaman bilgisiz LightGBM = +0.033 [+0.009, +0.057] (anlamlı şekilde daha iyi). Ama bu katkının bir kısmı veri setinin yapısından geliyor: sepsis hastalarının kaydı sepsis anından ~3 saat sonra kesiliyor ve yoğun bakımın ileri saatlerinde kalan hastaların çoğu sepsis hastası (bkz. 06_aciklanabilirlik.md).
5. **Alarm dengesi:** utility'ye göre seçilen eşikte sepsis olmayan hastaların ~%30'u en az bir yanlış alarm alıyor ve sepsis hastalarının yarısından fazlasında ilk alarm 12 saatten daha erken geliyor. "3 saatlik ortalama" kuralı yeni alarmları ~%30 azaltırken skoru korunuyor (bkz. 06_alarm_dengesi.md).

## Sınırlılıklar

- **İki hastane.** Dış doğrulama tek bir hastaneye (B) yapıldı; yarışmanın gizli üçüncü hastanesi (C) kamuya açık değil.
- **Veri setinin yapısı.** Sepsis hastalarının kayıtlarının kesilmesi, yoğun bakımdaki saat gibi özellikleri gerçekte olduğundan daha bilgilendirici gösteriyor; skorlar iyimser olabilir.
- **Etiket tanımı.** SepsisLabel, Sepsis-3 kriterlerinin geriye dönük uygulanmasıyla üretildi; gerçek klinik tanı zamanı farklı olabilir.
- **Sınırlı hiperparametre araması.** Modeller makul varsayılanlarla eğitildi; sistematik bir arama (ör. Optuna) skorları bir miktar artırabilir.
- **Prospektif değil.** Model gerçek zamanlı bir yoğun bakımda, klinisyenlerle birlikte test edilmedi.

## Gelecek çalışmalar

- Hastaneye özgü eşik ayarı / kalibrasyon ve alan uyarlaması (domain adaptation)
- Kayıt kesilmesinden etkilenmeyen bir değerlendirme (ör. sabit gözlem penceresi)
- Alarm zamanlamasını doğrudan hedefleyen bir kayıp fonksiyonu (çok erken alarmları azaltmak için)
- MIMIC-IV / eICU gibi başka veri setlerinde dış doğrulama

## Rapor dizini

| Hafta | Rapor |
|---|---|
| 1 | [Keşif analizi](01_kesif_analizi.md) |
| 2 | [Değerlendirme kurgusu ve klinik kurallar](02_degerlendirme.md) |
| 3 | [Özellik mühendisliği](03_ozellikler.md) |
| 4 | [LightGBM ve lojistik regresyon](04_modeller.md) |
| 5 | [GRU ve Transformer](05_derin_ogrenme.md) |
| 6 | [Açıklanabilirlik (SHAP)](06_aciklanabilirlik.md) · [Alarm dengesi](06_alarm_dengesi.md) |
| 8 | Sonuçlar (bu rapor) |

⚠️ Bu proje eğitim ve araştırma amaçlıdır; klinik karar için kullanılamaz.
