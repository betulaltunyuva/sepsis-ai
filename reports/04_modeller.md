# 4. İlk Modeller: Lojistik Regresyon ve LightGBM

Eşikler doğrulama setinde utility'yi en yüksek yapacak şekilde seçildi; tablolar hiç dokunulmamış test setlerindeki sonuçlar.

## İç test seti (iki hastane karışık)

|                              |   utility |   auroc |   auprc |   alarm_orani_% |   hasta_gunu_basina_alarm_saati |   threshold |
|:-----------------------------|----------:|--------:|--------:|----------------:|--------------------------------:|------------:|
| SIRS (klinik kural)          |     0.083 |   0.642 |   0.029 |           8.562 |                           2.055 |       3     |
| Lojistik regresyon           |     0.322 |   0.784 |   0.083 |          13.994 |                           3.359 |       0.027 |
| LightGBM                     |     0.451 |   0.852 |   0.125 |          14.031 |                           3.368 |       0.028 |
| LightGBM (zaman bilgisi yok) |     0.419 |   0.841 |   0.105 |          18.69  |                           4.486 |       0.023 |

## Aynı hastane: A'da eğit, A'nın test hastalarında test et

|                              |   utility |   auroc |   auprc |   alarm_orani_% |   hasta_gunu_basina_alarm_saati |   threshold |
|:-----------------------------|----------:|--------:|--------:|----------------:|--------------------------------:|------------:|
| SIRS (klinik kural)          |     0.053 |   0.607 |   0.03  |          34.956 |                           8.389 |       2     |
| Lojistik regresyon           |     0.357 |   0.772 |   0.081 |          19.332 |                           4.64  |       0.027 |
| LightGBM                     |     0.422 |   0.822 |   0.109 |          22.409 |                           5.378 |       0.018 |
| LightGBM (zaman bilgisi yok) |     0.364 |   0.799 |   0.087 |          19.57  |                           4.697 |       0.025 |

## Dış doğrulama: A'da eğit, B hastanesinde test et

Bu düzen bir öncekiyle **aynı modelleri** kullanır; tek fark test edilen hastane.

|                              |   utility |   auroc |   auprc |   alarm_orani_% |   hasta_gunu_basina_alarm_saati |   threshold |
|:-----------------------------|----------:|--------:|--------:|----------------:|--------------------------------:|------------:|
| SIRS (klinik kural)          |    -0.014 |   0.665 |   0.028 |          26.174 |                           6.282 |       2     |
| Lojistik regresyon           |     0.238 |   0.72  |   0.056 |          10.796 |                           2.591 |       0.027 |
| LightGBM                     |     0.262 |   0.762 |   0.064 |          12.401 |                           2.976 |       0.018 |
| LightGBM (zaman bilgisi yok) |     0.24  |   0.756 |   0.055 |           9.554 |                           2.293 |       0.025 |

## Özellik önemi (LightGBM, iç düzen)

![](figures/ozellik_onemi.png)

Yatış süresini kodlayan özelliklerin (ICULOS ve `_n` ölçüm sayıları) toplam kazançtaki payı: **%24.4**.

|                |   pay_% |
|:---------------|--------:|
| ICULOS         |    14.7 |
| FiO2_hs        |     3.4 |
| HospAdmTime    |     3.2 |
| HR_n           |     2.4 |
| O2Sat_n        |     2.2 |
| Lactate_hs     |     2.1 |
| Temp_max6      |     1.8 |
| Platelets      |     1.7 |
| WBC            |     1.7 |
| Creatinine     |     1.6 |
| Age            |     1.6 |
| Temp           |     1.5 |
| PTT            |     1.5 |
| shock_index    |     1.5 |
| WBC_delta      |     1.4 |
| bun_creatinine |     1.3 |
| BUN            |     1.3 |
| Temp_dev       |     1   |
| PaCO2_hs       |     1   |
| Resp_mean6     |     1   |

## Yorum

1. **LightGBM klinik kuralı açık ara geçiyor.** İç testte utility 0.083 → 0.451. Lojistik regresyon 0.322; aradaki fark doğrusal olmayan ilişkilerin ve eksik veri örüntülerinin önemli olduğunu gösteriyor.
2. **Skor yüksek ama dürüst okunmalı.** Yarışmanın kazanan skoru (~0,36), eğitimde hiç bulunmayan üçüncü bir hastaneyi de içeren gizli bir test setinden geliyordu. Bizim iç testimiz eğitimde görülen hastanelerden; bu yüzden daha yüksek çıkması beklenir. Asıl ölçü dış doğrulama.
3. **Düşüşün asıl sebebi hastane farkı.** Aynı A modeli A'nın test hastalarında 0.422, B'de 0.262 alıyor: hastane değişince **0.16** puan kayıp. Yarı veriyle eğitmenin etkisi ise küçük görünüyor (0.451 → 0.422, 0.03 puan; test setleri farklı olduğu için kaba bir tahmin). Hastaneler arasında ölçüm alışkanlıkları farklı (ör. EtCO2 A'da hiç ölçülmemiş, sadece B'de var).
4. **Yatış süresi en önemli tek özellik ama model ona bağımlı değil.** ICULOS toplam kazancın %14.7 kadarını alıyor; zaman özellikleri çıkarılınca utility sadece 0.451 → 0.419 düşüyor. Model aynı bilgiyi başka özelliklerden de büyük ölçüde çıkarabiliyor.
5. **Alarm yükü yüksek.** Seçilen eşikte LightGBM saatlerin %14'ünde alarm veriyor (hasta-günü başına ~3.4 alarm saati). Utility skoru yanlış alarmı az cezalandırıyor; gerçek bir yoğun bakımda bu alarm yorgunluğu yaratır. 6. haftada eşik/alarm dengesine bakılacak.
