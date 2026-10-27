# 2. Değerlendirme Kurgusu ve Referans Skorlar

## Kurgu

- **Hasta bazlı bölme:** Bir hastanın tüm saatleri tek bir bölmede (`splits/patient_splits.csv`). Train %70, val %15, test %15; sepsis oranı ve hastane dengesi korunuyor.
- **Dış doğrulama:** A hastanesinde ayarla, hiç görülmemiş B hastanesinde ölç.
- **Ana metrik:** PhysioNet 2019 resmi *normalize utility* skoru. 1 = kusursuz zamanlama, 0 = hiç alarm vermemek, negatif = alarm vermemekten kötü. Uygulama `src/sepsisai/metrics.py`, resmi kodla birebir aynı sonucu verdiği `tests/test_metrics.py` ile doğrulandı.
- **Yardımcı metrikler:** AUROC, AUPRC (sınıf dengesizliğinde daha dürüst), alarm oranı.
- **Eşik seçimi:** Sadece ayar setinde yapılır; test setine bakılarak seçilmez.

## İç test seti sonuçları

| yöntem            |   eşik |   ayar_utility |   utility |   auroc |   auprc |   alarm_orani_% |   hasta_gunu_basina_alarm_saati |
|:------------------|-------:|---------------:|----------:|--------:|--------:|----------------:|--------------------------------:|
| Hiç alarm         |   0.5  |          0     |     0     |   0.5   |   0.018 |           0     |                           0     |
| Her saat alarm    |   0.5  |         -0.612 |    -0.585 |   0.5   |   0.018 |         100     |                          24     |
| SIRS              |   3    |          0.092 |     0.083 |   0.642 |   0.029 |           8.562 |                           2.055 |
| qSOFA (2 bileşen) |   2    |          0.013 |     0.018 |   0.576 |   0.023 |           3.714 |                           0.891 |
| Şok indeksi       |   1.02 |          0.025 |     0.028 |   0.57  |   0.025 |           7.422 |                           1.781 |

## Dış doğrulama: B hastanesi sonuçları

| yöntem            |   eşik |   ayar_utility |   utility |   auroc |   auprc |   alarm_orani_% |   hasta_gunu_basina_alarm_saati |
|:------------------|-------:|---------------:|----------:|--------:|--------:|----------------:|--------------------------------:|
| Hiç alarm         |  0.5   |          0     |     0     |   0.5   |   0.014 |           0     |                           0     |
| Her saat alarm    |  0.5   |         -0.311 |    -1.059 |   0.5   |   0.014 |         100     |                          24     |
| SIRS              |  2     |          0.092 |    -0.014 |   0.665 |   0.028 |          26.174 |                           6.282 |
| qSOFA (2 bileşen) |  1     |          0.025 |    -0.18  |   0.578 |   0.018 |          31.573 |                           7.578 |
| Şok indeksi       |  0.981 |          0.036 |     0.019 |   0.605 |   0.025 |           8.591 |                           2.062 |

## Yorum

1. **Klinik kurallar zayıf.** En iyi kural SIRS; iç testte utility ~0,08, AUROC ~0,64. Yarışmada en iyi ekiplerin gizli test skoru yaklaşık 0,36 idi. Modellerimiz için çıta: önce SIRS'i, sonra 0,3 bandını geçmek.
2. **Eşikler hastaneden hastaneye taşınmıyor.** A'da seçilen SIRS ≥ 2 eşiği B'de saatlerin ~%26'sında alarm çaldırıyor ve utility negatife düşüyor. Aynı risk ML modelleri için de geçerli: dış doğrulama ve eşik/kalibrasyon ayarı projenin önemli bir parçası olacak.
3. **AUPRC'nin taban değeri pozitif saat oranıdır** (iç test ~0,018, B ~0,014). AUPRC'yi bu tabana göre okumak gerekir; AUROC tek başına yanıltıcı derecede iyi görünebilir.
4. **Normalize utility hastanenin sepsis oranına bağlı.** "Her saat alarm" A'da ~-0,31, B'de ~-1,06. Farklı hastanelerin skorlarını doğrudan kıyaslarken bu akılda tutulmalı.
