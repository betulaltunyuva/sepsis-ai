# 1. Keşif Analizi

## Veri boyutu

|        |   hasta |    saat |   sepsis_hasta | sepsis_orani   |   medyan_yatis_saat |   medyan_yas |
|:-------|--------:|--------:|---------------:|:---------------|--------------------:|-------------:|
| A      |   20336 |  790215 |           1790 | 8.8%           |                  39 |        64.67 |
| B      |   20000 |  761995 |           1142 | 5.7%           |                  38 |        62    |
| Toplam |   40336 | 1552210 |           2932 | 7.3%           |                  38 |        63.11 |

- Pozitif etiketli saatlerin oranı: **%1.80** (model eğitirken ciddi sınıf dengesizliği demek).

## Sepsis ne zaman başlıyor?

- Sepsis hastalarında t_sepsis medyanı: **34. saat**
- Sepsis hastalarının **%14.5**'inde sepsis ilk 6 saat içinde başlıyor (bunlarda erken uyarı için çok az geçmiş veri var).

![](figures/sepsis_baslangic.png)

![](figures/yatis_suresi.png)

## Eksik veri

Her değişkenin, tüm saatler içinde **boş** olduğu oran:

|                  | grup      |   eksik_% |
|:-----------------|:----------|----------:|
| Age              | Demografi |       0   |
| ICULOS           | Demografi |       0   |
| Gender           | Demografi |       0   |
| HospAdmTime      | Demografi |       0   |
| HR               | Vital     |       9.9 |
| MAP              | Vital     |      12.5 |
| O2Sat            | Vital     |      13.1 |
| SBP              | Vital     |      14.6 |
| Resp             | Vital     |      15.4 |
| DBP              | Vital     |      31.3 |
| Unit1            | Demografi |      39.4 |
| Unit2            | Demografi |      39.4 |
| Temp             | Vital     |      66.2 |
| Glucose          | Lab       |      82.9 |
| Potassium        | Lab       |      90.7 |
| Hct              | Lab       |      91.1 |
| FiO2             | Lab       |      91.7 |
| Hgb              | Lab       |      92.6 |
| pH               | Lab       |      93.1 |
| BUN              | Lab       |      93.1 |
| WBC              | Lab       |      93.6 |
| Magnesium        | Lab       |      93.7 |
| Creatinine       | Lab       |      93.9 |
| Platelets        | Lab       |      94.1 |
| Calcium          | Lab       |      94.1 |
| PaCO2            | Lab       |      94.4 |
| BaseExcess       | Lab       |      94.6 |
| Chloride         | Lab       |      95.5 |
| HCO3             | Lab       |      95.8 |
| Phosphate        | Lab       |      96   |
| EtCO2            | Vital     |      96.3 |
| SaO2             | Lab       |      96.5 |
| PTT              | Lab       |      97.1 |
| Lactate          | Lab       |      97.3 |
| AST              | Lab       |      98.4 |
| Alkalinephos     | Lab       |      98.4 |
| Bilirubin_total  | Lab       |      98.5 |
| TroponinI        | Lab       |      99   |
| Fibrinogen       | Lab       |      99.3 |
| Bilirubin_direct | Lab       |      99.8 |

![](figures/eksik_veri.png)

## Pozitif ve negatif saatlerde değerler

|            |   Etiket=0 (medyan) |   Etiket=1 (medyan) |
|:-----------|--------------------:|--------------------:|
| HR         |               83    |                90   |
| Temp       |               37    |                37.3 |
| Resp       |               18    |                20   |
| MAP        |               80    |                78   |
| SBP        |              121    |               118   |
| O2Sat      |               98    |                98   |
| Lactate    |                1.8  |                 1.7 |
| WBC        |               10.3  |                11.8 |
| Creatinine |                0.93 |                 1.2 |
| Platelets  |              181    |               163   |

![](figures/deger_dagilimlari.png)
