# 3. Özellik Mühendisliği

Toplam **194 özellik**, her biri sadece o saate kadarki veriden hesaplanır (`tests/test_features.py` gelecekten ve başka hastalardan sızıntı olmadığını doğrular).

## Gruplar

| grup          |   özellik_sayısı |   en_iyi_auroc |   ortalama_auroc |
|:--------------|-----------------:|---------------:|-----------------:|
| Ölçüm geçmişi |               94 |          0.671 |            0.571 |
| Klinik skor   |                7 |          0.644 |            0.571 |
| Yatış         |                6 |          0.637 |            0.545 |
| Vital trendi  |               48 |          0.611 |            0.539 |
| Değer         |               34 |          0.604 |            0.541 |
| Lab farkı     |                5 |          0.559 |            0.541 |

## En bilgilendirici 25 özellik (train seti, tek başına)

![](figures/ozellik_sinyali.png)

| özellik       | grup          |   auroc | yön    |   kapsama_% |
|:--------------|:--------------|--------:|:-------|------------:|
| FiO2_n        | Ölçüm geçmişi |   0.671 | ↑ risk |     100     |
| Magnesium_n   | Ölçüm geçmişi |   0.666 | ↑ risk |     100     |
| Calcium_n     | Ölçüm geçmişi |   0.664 | ↑ risk |     100     |
| BUN_n         | Ölçüm geçmişi |   0.664 | ↑ risk |     100     |
| Phosphate_n   | Ölçüm geçmişi |   0.663 | ↑ risk |     100     |
| WBC_n         | Ölçüm geçmişi |   0.662 | ↑ risk |     100     |
| Creatinine_n  | Ölçüm geçmişi |   0.661 | ↑ risk |     100     |
| Potassium_n   | Ölçüm geçmişi |   0.659 | ↑ risk |     100     |
| PaCO2_n       | Ölçüm geçmişi |   0.657 | ↑ risk |     100     |
| pH_n          | Ölçüm geçmişi |   0.656 | ↑ risk |     100     |
| Platelets_n   | Ölçüm geçmişi |   0.656 | ↑ risk |     100     |
| Hgb_n         | Ölçüm geçmişi |   0.653 | ↑ risk |     100     |
| Hct_n         | Ölçüm geçmişi |   0.65  | ↑ risk |     100     |
| Lactate_n     | Ölçüm geçmişi |   0.65  | ↑ risk |     100     |
| sirs          | Klinik skor   |   0.644 | ↑ risk |     100     |
| MAP_n         | Ölçüm geçmişi |   0.642 | ↑ risk |     100     |
| O2Sat_n       | Ölçüm geçmişi |   0.641 | ↑ risk |     100     |
| HR_n          | Ölçüm geçmişi |   0.641 | ↑ risk |     100     |
| ICULOS        | Yatış         |   0.637 | ↑ risk |     100     |
| Resp_n        | Ölçüm geçmişi |   0.636 | ↑ risk |     100     |
| FiO2_rate     | Ölçüm geçmişi |   0.632 | ↑ risk |     100     |
| Lactate_rate  | Ölçüm geçmişi |   0.626 | ↑ risk |     100     |
| Temp_n        | Ölçüm geçmişi |   0.621 | ↑ risk |     100     |
| Fibrinogen_hs | Ölçüm geçmişi |   0.619 | ↑ risk |      10.528 |
| SBP_n         | Ölçüm geçmişi |   0.618 | ↑ risk |     100     |

## Tahlilin değeri mi, ne sıklıkla istendiği mi?

İlk bakışta en güçlü özellikler ölçüm sayıları (`_n`). Ama dikkat: sayı, yatış süresiyle birlikte büyür ve **sadece saat bilgisi tek başına 0.638 AUROC** veriyor. Yani `_n` sinyalinin büyük kısmı "bu hasta uzun süredir yatıyor" demek.

Bunu ayırmak için ölçüm **sıklığı** (`_rate` = ölçüm sayısı / geçen saat) eklendi. Sıklığa bakınca 26 tahlilin 17'inde sıklık hâlâ değerden daha bilgilendirici; ama gerçekten güçlü kalanlar (AUROC ≥ 0,60): **FiO2, pH, PaCO2, Lactate**. Bunlar gerçek bir "doktor şüphelendi / hasta ağırlaştı" sinyali: pH ve PaCO2 kan gazı tahlilleri, FiO2 solunum desteği, laktat ise sepsis şüphesinde istenen tahlil. Sık kan gazı bakılması, hastanın solunumunun kötüleştiğini düşündürür.

**Model için sonuç:** Saat ve ölçüm sayıları güçlü ama kısmen yatış süresini kodluyor. Model bunlara aşırı yaslanırsa "uzun yatan hasta = riskli" gibi kaba bir kural öğrenebilir; 4. haftada SHAP ile bunu kontrol edeceğiz.

|                  |   değer_auroc |   ölçüm_sayısı_auroc |   ölçüm_sıklığı_auroc |
|:-----------------|--------------:|---------------------:|----------------------:|
| FiO2             |         0.547 |                0.671 |                 0.632 |
| Lactate          |         0.524 |                0.65  |                 0.626 |
| pH               |         0.546 |                0.656 |                 0.608 |
| PaCO2            |         0.517 |                0.657 |                 0.608 |
| Alkalinephos     |         0.524 |                0.607 |                 0.583 |
| AST              |         0.548 |                0.607 |                 0.582 |
| Phosphate        |         0.501 |                0.663 |                 0.582 |
| BaseExcess       |         0.537 |                0.609 |                 0.582 |
| Bilirubin_total  |         0.524 |                0.605 |                 0.58  |
| Magnesium        |         0.52  |                0.666 |                 0.571 |
| SaO2             |         0.503 |                0.59  |                 0.568 |
| Chloride         |         0.515 |                0.613 |                 0.564 |
| PTT              |         0.523 |                0.614 |                 0.563 |
| Calcium          |         0.55  |                0.664 |                 0.562 |
| Potassium        |         0.515 |                0.659 |                 0.56  |
| HCO3             |         0.506 |                0.603 |                 0.559 |
| BUN              |         0.592 |                0.664 |                 0.55  |
| WBC              |         0.564 |                0.662 |                 0.544 |
| Creatinine       |         0.547 |                0.661 |                 0.542 |
| Hct              |         0.558 |                0.65  |                 0.537 |
| Hgb              |         0.563 |                0.653 |                 0.537 |
| Fibrinogen       |         0.577 |                0.539 |                 0.535 |
| Platelets        |         0.514 |                0.656 |                 0.529 |
| Bilirubin_direct |         0.557 |                0.523 |                 0.522 |
| Glucose          |         0.53  |                0.612 |                 0.505 |
| TroponinI        |         0.531 |                0.504 |                 0.501 |

## Tüm özellikler

| özellik               | grup          |   auroc | yön    |   kapsama_% |
|:----------------------|:--------------|--------:|:-------|------------:|
| FiO2_n                | Ölçüm geçmişi |   0.671 | ↑ risk |     100     |
| Magnesium_n           | Ölçüm geçmişi |   0.666 | ↑ risk |     100     |
| Calcium_n             | Ölçüm geçmişi |   0.664 | ↑ risk |     100     |
| BUN_n                 | Ölçüm geçmişi |   0.664 | ↑ risk |     100     |
| Phosphate_n           | Ölçüm geçmişi |   0.663 | ↑ risk |     100     |
| WBC_n                 | Ölçüm geçmişi |   0.662 | ↑ risk |     100     |
| Creatinine_n          | Ölçüm geçmişi |   0.661 | ↑ risk |     100     |
| Potassium_n           | Ölçüm geçmişi |   0.659 | ↑ risk |     100     |
| PaCO2_n               | Ölçüm geçmişi |   0.657 | ↑ risk |     100     |
| pH_n                  | Ölçüm geçmişi |   0.656 | ↑ risk |     100     |
| Platelets_n           | Ölçüm geçmişi |   0.656 | ↑ risk |     100     |
| Hgb_n                 | Ölçüm geçmişi |   0.653 | ↑ risk |     100     |
| Hct_n                 | Ölçüm geçmişi |   0.65  | ↑ risk |     100     |
| Lactate_n             | Ölçüm geçmişi |   0.65  | ↑ risk |     100     |
| sirs                  | Klinik skor   |   0.644 | ↑ risk |     100     |
| MAP_n                 | Ölçüm geçmişi |   0.642 | ↑ risk |     100     |
| O2Sat_n               | Ölçüm geçmişi |   0.641 | ↑ risk |     100     |
| HR_n                  | Ölçüm geçmişi |   0.641 | ↑ risk |     100     |
| ICULOS                | Yatış         |   0.637 | ↑ risk |     100     |
| Resp_n                | Ölçüm geçmişi |   0.636 | ↑ risk |     100     |
| FiO2_rate             | Ölçüm geçmişi |   0.632 | ↑ risk |     100     |
| Lactate_rate          | Ölçüm geçmişi |   0.626 | ↑ risk |     100     |
| Temp_n                | Ölçüm geçmişi |   0.621 | ↑ risk |     100     |
| Fibrinogen_hs         | Ölçüm geçmişi |   0.619 | ↑ risk |      10.528 |
| SBP_n                 | Ölçüm geçmişi |   0.618 | ↑ risk |     100     |
| PTT_n                 | Ölçüm geçmişi |   0.614 | ↑ risk |     100     |
| Chloride_n            | Ölçüm geçmişi |   0.613 | ↑ risk |     100     |
| Glucose_n             | Ölçüm geçmişi |   0.612 | ↑ risk |     100     |
| HR_max6               | Vital trendi  |   0.611 | ↑ risk |      97.293 |
| Temp_max6             | Vital trendi  |   0.61  | ↑ risk |      88.414 |
| BaseExcess_n          | Ölçüm geçmişi |   0.609 | ↑ risk |     100     |
| pH_rate               | Ölçüm geçmişi |   0.608 | ↑ risk |     100     |
| PaCO2_rate            | Ölçüm geçmişi |   0.608 | ↑ risk |     100     |
| AST_n                 | Ölçüm geçmişi |   0.607 | ↑ risk |     100     |
| Alkalinephos_n        | Ölçüm geçmişi |   0.607 | ↑ risk |     100     |
| Temp_mean6            | Vital trendi  |   0.606 | ↑ risk |      88.414 |
| Bilirubin_total_n     | Ölçüm geçmişi |   0.605 | ↑ risk |     100     |
| DBP_n                 | Ölçüm geçmişi |   0.604 | ↑ risk |     100     |
| HR_mean6              | Vital trendi  |   0.604 | ↑ risk |      97.293 |
| HR                    | Değer         |   0.604 | ↑ risk |      97.702 |
| HCO3_n                | Ölçüm geçmişi |   0.603 | ↑ risk |     100     |
| Temp                  | Değer         |   0.602 | ↑ risk |      92.546 |
| Bilirubin_direct_hs   | Ölçüm geçmişi |   0.597 | ↑ risk |       4.569 |
| Resp_mean6            | Vital trendi  |   0.595 | ↑ risk |      95.604 |
| Temp_min6             | Vital trendi  |   0.593 | ↑ risk |      88.414 |
| BUN                   | Değer         |   0.592 | ↑ risk |      79.508 |
| shock_index           | Klinik skor   |   0.591 | ↑ risk |      96.097 |
| SaO2_n                | Ölçüm geçmişi |   0.59  | ↑ risk |     100     |
| HR_min6               | Vital trendi  |   0.589 | ↑ risk |      97.293 |
| Resp_max6             | Vital trendi  |   0.588 | ↑ risk |      95.604 |
| EtCO2_hs              | Ölçüm geçmişi |   0.587 | ↓ risk |       8.338 |
| sofa_lite             | Klinik skor   |   0.586 | ↑ risk |     100     |
| Resp_min6             | Vital trendi  |   0.585 | ↑ risk |      95.604 |
| FiO2_hs               | Ölçüm geçmişi |   0.584 | ↓ risk |      43.638 |
| Alkalinephos_rate     | Ölçüm geçmişi |   0.583 | ↑ risk |     100     |
| AST_rate              | Ölçüm geçmişi |   0.582 | ↑ risk |     100     |
| Phosphate_rate        | Ölçüm geçmişi |   0.582 | ↑ risk |     100     |
| BaseExcess_rate       | Ölçüm geçmişi |   0.582 | ↑ risk |     100     |
| Bilirubin_total_rate  | Ölçüm geçmişi |   0.58  | ↑ risk |     100     |
| Resp                  | Değer         |   0.579 | ↑ risk |      96.952 |
| qsofa                 | Klinik skor   |   0.578 | ↑ risk |     100     |
| Fibrinogen            | Değer         |   0.577 | ↑ risk |      10.528 |
| Magnesium_rate        | Ölçüm geçmişi |   0.571 | ↑ risk |     100     |
| SaO2_rate             | Ölçüm geçmişi |   0.568 | ↑ risk |     100     |
| Chloride_rate         | Ölçüm geçmişi |   0.564 | ↑ risk |     100     |
| WBC                   | Değer         |   0.564 | ↑ risk |      77.563 |
| Hgb                   | Değer         |   0.563 | ↓ risk |      79.058 |
| PTT_rate              | Ölçüm geçmişi |   0.563 | ↑ risk |     100     |
| Calcium_rate          | Ölçüm geçmişi |   0.562 | ↑ risk |     100     |
| Temp_std6             | Vital trendi  |   0.562 | ↑ risk |      49.317 |
| MAP_min6              | Vital trendi  |   0.561 | ↓ risk |      96.409 |
| Potassium_rate        | Ölçüm geçmişi |   0.56  | ↑ risk |     100     |
| HCO3_rate             | Ölçüm geçmişi |   0.559 | ↑ risk |     100     |
| Bilirubin_total_delta | Lab farkı     |   0.559 | ↑ risk |       8.55  |
| HR_dev                | Vital trendi  |   0.559 | ↑ risk |      97.702 |
| Hct                   | Değer         |   0.558 | ↓ risk |      80.587 |
| Bilirubin_direct      | Değer         |   0.557 | ↑ risk |       4.569 |
| bun_creatinine        | Klinik skor   |   0.557 | ↑ risk |      78.585 |
| DBP_min6              | Vital trendi  |   0.554 | ↓ risk |      76.358 |
| SBP_min6              | Vital trendi  |   0.553 | ↓ risk |      94.59  |
| Temp_dev              | Vital trendi  |   0.553 | ↑ risk |      92.546 |
| BUN_rate              | Ölçüm geçmişi |   0.55  | ↑ risk |     100     |
| Calcium               | Değer         |   0.55  | ↓ risk |      71.728 |
| Platelets_delta       | Lab farkı     |   0.549 | ↑ risk |      41.709 |
| TroponinI_hs          | Ölçüm geçmişi |   0.549 | ↑ risk |      15.155 |
| AST                   | Değer         |   0.548 | ↑ risk |      30.651 |
| FiO2                  | Değer         |   0.547 | ↑ risk |      43.638 |
| Creatinine            | Değer         |   0.547 | ↑ risk |      78.658 |
| pH                    | Değer         |   0.546 | ↑ risk |      45.431 |
| PaCO2_hs              | Ölçüm geçmişi |   0.546 | ↓ risk |      44.225 |
| WBC_delta             | Lab farkı     |   0.546 | ↑ risk |      43.481 |
| MAP                   | Değer         |   0.545 | ↓ risk |      97.232 |
| Unit2                 | Yatış         |   0.545 | ↓ risk |      60.316 |
| Unit1                 | Yatış         |   0.545 | ↑ risk |      60.316 |
| WBC_rate              | Ölçüm geçmişi |   0.544 | ↑ risk |     100     |
| SBP_std6              | Vital trendi  |   0.544 | ↑ risk |      90.303 |
| Lactate_delta         | Lab farkı     |   0.542 | ↑ risk |      17.825 |
| Creatinine_rate       | Ölçüm geçmişi |   0.542 | ↑ risk |     100     |
| DBP                   | Değer         |   0.541 | ↓ risk |      79.459 |
| EtCO2_n               | Ölçüm geçmişi |   0.541 | ↑ risk |     100     |
| HR_std6               | Vital trendi  |   0.541 | ↑ risk |      93.327 |
| PTT_hs                | Ölçüm geçmişi |   0.54  | ↑ risk |      44.811 |
| Temp_diff6            | Vital trendi  |   0.539 | ↑ risk |      77.126 |
| Fibrinogen_n          | Ölçüm geçmişi |   0.539 | ↑ risk |     100     |
| O2Sat_std6            | Vital trendi  |   0.539 | ↑ risk |      91.82  |
| DBP_mean6             | Vital trendi  |   0.538 | ↓ risk |      76.358 |
| Potassium_hs          | Ölçüm geçmişi |   0.538 | ↓ risk |      81.792 |
| BaseExcess            | Değer         |   0.537 | ↑ risk |      31.837 |
| Hct_rate              | Ölçüm geçmişi |   0.537 | ↑ risk |     100     |
| MAP_mean6             | Vital trendi  |   0.537 | ↓ risk |      96.409 |
| pH_hs                 | Ölçüm geçmişi |   0.537 | ↓ risk |      45.431 |
| Hgb_rate              | Ölçüm geçmişi |   0.537 | ↑ risk |     100     |
| AST_hs                | Ölçüm geçmişi |   0.536 | ↑ risk |      30.651 |
| Bilirubin_total_hs    | Ölçüm geçmişi |   0.536 | ↑ risk |      30.181 |
| MAP_std6              | Vital trendi  |   0.536 | ↑ risk |      92.2   |
| Alkalinephos_hs       | Ölçüm geçmişi |   0.535 | ↑ risk |      30.33  |
| Fibrinogen_rate       | Ölçüm geçmişi |   0.535 | ↑ risk |     100     |
| O2Sat_min6            | Vital trendi  |   0.534 | ↓ risk |      96.633 |
| SBP                   | Değer         |   0.534 | ↓ risk |      96.111 |
| sofa_rise24           | Klinik skor   |   0.533 | ↑ risk |     100     |
| EtCO2                 | Değer         |   0.533 | ↓ risk |       8.338 |
| HR_diff6              | Vital trendi  |   0.531 | ↑ risk |      82.105 |
| TroponinI             | Değer         |   0.531 | ↑ risk |      15.155 |
| Glucose               | Değer         |   0.53  | ↑ risk |      85.39  |
| Platelets_rate        | Ölçüm geçmişi |   0.529 | ↑ risk |     100     |
| HospAdmTime           | Yatış         |   0.527 | ↑ risk |     100     |
| SBP_mean6             | Vital trendi  |   0.525 | ↓ risk |      94.59  |
| Lactate               | Değer         |   0.524 | ↓ risk |      29.609 |
| Alkalinephos          | Değer         |   0.524 | ↑ risk |      30.33  |
| Bilirubin_total       | Değer         |   0.524 | ↑ risk |      30.181 |
| BaseExcess_hs         | Ölçüm geçmişi |   0.523 | ↓ risk |      31.837 |
| PTT                   | Değer         |   0.523 | ↑ risk |      44.811 |
| Bilirubin_direct_n    | Ölçüm geçmişi |   0.523 | ↑ risk |     100     |
| Bilirubin_direct_rate | Ölçüm geçmişi |   0.522 | ↑ risk |     100     |
| Resp_dev              | Vital trendi  |   0.522 | ↑ risk |      96.952 |
| DBP_max6              | Vital trendi  |   0.521 | ↓ risk |      76.358 |
| MAP_diff6             | Vital trendi  |   0.521 | ↓ risk |      81.685 |
| SBP_diff6             | Vital trendi  |   0.521 | ↓ risk |      80.629 |
| Magnesium             | Değer         |   0.52  | ↑ risk |      72.106 |
| BUN_hs                | Ölçüm geçmişi |   0.519 | ↓ risk |      79.508 |
| DBP_std6              | Vital trendi  |   0.518 | ↑ risk |      72.554 |
| O2Sat_mean6           | Vital trendi  |   0.518 | ↓ risk |      96.633 |
| EtCO2_min6            | Vital trendi  |   0.518 | ↓ risk |       4.638 |
| PaCO2                 | Değer         |   0.517 | ↓ risk |      44.225 |
| Calcium_hs            | Ölçüm geçmişi |   0.517 | ↓ risk |      71.728 |
| EtCO2_dev             | Vital trendi  |   0.517 | ↓ risk |       8.338 |
| Creatinine_hs         | Ölçüm geçmişi |   0.517 | ↓ risk |      78.658 |
| EtCO2_mean6           | Vital trendi  |   0.517 | ↓ risk |       4.638 |
| MAP_dev               | Vital trendi  |   0.516 | ↓ risk |      97.232 |
| Chloride              | Değer         |   0.515 | ↓ risk |      46.383 |
| Potassium             | Değer         |   0.515 | ↓ risk |      81.792 |
| DBP_diff6             | Vital trendi  |   0.515 | ↓ risk |      66.748 |
| SBP_dev               | Vital trendi  |   0.514 | ↓ risk |      96.111 |
| EtCO2_max6            | Vital trendi  |   0.514 | ↓ risk |       4.638 |
| Platelets             | Değer         |   0.514 | ↓ risk |      77.739 |
| Gender                | Yatış         |   0.513 | ↑ risk |     100     |
| Resp_std6             | Vital trendi  |   0.513 | ↑ risk |      90.592 |
| MAP_max6              | Vital trendi  |   0.512 | ↓ risk |      96.409 |
| Hct_hs                | Ölçüm geçmişi |   0.512 | ↓ risk |      80.587 |
| SaO2_hs               | Ölçüm geçmişi |   0.511 | ↑ risk |      30.179 |
| Magnesium_hs          | Ölçüm geçmişi |   0.511 | ↓ risk |      72.106 |
| DBP_dev               | Vital trendi  |   0.511 | ↓ risk |      79.459 |
| O2Sat_max6            | Vital trendi  |   0.51  | ↑ risk |      96.633 |
| pulse_pressure        | Klinik skor   |   0.51  | ↓ risk |      79.458 |
| MAP_hs                | Ölçüm geçmişi |   0.51  | ↓ risk |      97.232 |
| O2Sat_hs              | Ölçüm geçmişi |   0.509 | ↓ risk |      97.536 |
| EtCO2_diff6           | Vital trendi  |   0.509 | ↓ risk |       7.112 |
| O2Sat_dev             | Vital trendi  |   0.509 | ↑ risk |      97.536 |
| Hgb_hs                | Ölçüm geçmişi |   0.507 | ↓ risk |      79.058 |
| O2Sat                 | Değer         |   0.507 | ↓ risk |      97.536 |
| Platelets_hs          | Ölçüm geçmişi |   0.507 | ↓ risk |      77.739 |
| HCO3_hs               | Ölçüm geçmişi |   0.507 | ↑ risk |      43.449 |
| Creatinine_delta      | Lab farkı     |   0.507 | ↑ risk |      42.87  |
| WBC_hs                | Ölçüm geçmişi |   0.507 | ↓ risk |      77.563 |
| SBP_hs                | Ölçüm geçmişi |   0.506 | ↓ risk |      96.111 |
| HCO3                  | Değer         |   0.506 | ↑ risk |      43.449 |
| HR_hs                 | Ölçüm geçmişi |   0.506 | ↓ risk |      97.702 |
| Glucose_rate          | Ölçüm geçmişi |   0.505 | ↑ risk |     100     |
| TroponinI_n           | Ölçüm geçmişi |   0.504 | ↑ risk |     100     |
| SaO2                  | Değer         |   0.503 | ↑ risk |      30.179 |
| Resp_diff6            | Vital trendi  |   0.503 | ↑ risk |      81.383 |
| DBP_hs                | Ölçüm geçmişi |   0.503 | ↓ risk |      79.459 |
| Phosphate_hs          | Ölçüm geçmişi |   0.503 | ↑ risk |      57.297 |
| Temp_hs               | Ölçüm geçmişi |   0.502 | ↓ risk |      92.546 |
| Chloride_hs           | Ölçüm geçmişi |   0.502 | ↑ risk |      46.383 |
| EtCO2_std6            | Vital trendi  |   0.502 | ↓ risk |       4.129 |
| Age                   | Yatış         |   0.502 | ↓ risk |     100     |
| Lactate_hs            | Ölçüm geçmişi |   0.502 | ↑ risk |      29.609 |
| O2Sat_diff6           | Vital trendi  |   0.501 | ↑ risk |      81.946 |
| TroponinI_rate        | Ölçüm geçmişi |   0.501 | ↑ risk |     100     |
| Phosphate             | Değer         |   0.501 | ↓ risk |      57.297 |
| Glucose_hs            | Ölçüm geçmişi |   0.501 | ↑ risk |      85.39  |
| Resp_hs               | Ölçüm geçmişi |   0.5   | ↑ risk |      96.952 |
| SBP_max6              | Vital trendi  |   0.5   | ↑ risk |      94.59  |
