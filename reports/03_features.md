# 3. Feature Engineering

**194 features** in total, each computed only from data up to that hour (`tests/test_features.py` checks that nothing leaks from the future or from other patients).

## Groups

| group               |   n_features |   best_auroc |   mean_auroc |
|:--------------------|-------------:|-------------:|-------------:|
| Measurement history |           94 |        0.671 |        0.571 |
| Clinical score      |            7 |        0.644 |        0.571 |
| Admission           |            6 |        0.637 |        0.545 |
| Vital trend         |           48 |        0.611 |        0.539 |
| Value               |           34 |        0.604 |        0.541 |
| Lab change          |            5 |        0.559 |        0.541 |

## The 25 most informative features (train set, on their own)

![](figures/feature_signal.png)

| feature       | group               |   auroc | direction   |   coverage_% |
|:--------------|:--------------------|--------:|:------------|-------------:|
| FiO2_n        | Measurement history |   0.671 | ↑ risk      |      100     |
| Magnesium_n   | Measurement history |   0.666 | ↑ risk      |      100     |
| Calcium_n     | Measurement history |   0.664 | ↑ risk      |      100     |
| BUN_n         | Measurement history |   0.664 | ↑ risk      |      100     |
| Phosphate_n   | Measurement history |   0.663 | ↑ risk      |      100     |
| WBC_n         | Measurement history |   0.662 | ↑ risk      |      100     |
| Creatinine_n  | Measurement history |   0.661 | ↑ risk      |      100     |
| Potassium_n   | Measurement history |   0.659 | ↑ risk      |      100     |
| PaCO2_n       | Measurement history |   0.657 | ↑ risk      |      100     |
| pH_n          | Measurement history |   0.656 | ↑ risk      |      100     |
| Platelets_n   | Measurement history |   0.656 | ↑ risk      |      100     |
| Hgb_n         | Measurement history |   0.653 | ↑ risk      |      100     |
| Hct_n         | Measurement history |   0.65  | ↑ risk      |      100     |
| Lactate_n     | Measurement history |   0.65  | ↑ risk      |      100     |
| sirs          | Clinical score      |   0.644 | ↑ risk      |      100     |
| MAP_n         | Measurement history |   0.642 | ↑ risk      |      100     |
| O2Sat_n       | Measurement history |   0.641 | ↑ risk      |      100     |
| HR_n          | Measurement history |   0.641 | ↑ risk      |      100     |
| ICULOS        | Admission           |   0.637 | ↑ risk      |      100     |
| Resp_n        | Measurement history |   0.636 | ↑ risk      |      100     |
| FiO2_rate     | Measurement history |   0.632 | ↑ risk      |      100     |
| Lactate_rate  | Measurement history |   0.626 | ↑ risk      |      100     |
| Temp_n        | Measurement history |   0.621 | ↑ risk      |      100     |
| Fibrinogen_hs | Measurement history |   0.619 | ↑ risk      |       10.528 |
| SBP_n         | Measurement history |   0.618 | ↑ risk      |      100     |

## The lab value, or how often the test is ordered?

At first sight the strongest features are measurement counts (`_n`). But careful: a count grows with the length of stay, and **the hour alone gives an AUROC of 0.638**. So much of the `_n` signal just says "this patient has been in the ICU for a long time".

To separate the two, the measurement **rate** (`_rate` = number of measurements / hours elapsed) was added. Looking at the rate, it is still more informative than the value for 17 of the 26 lab tests, but the ones that stay truly strong (AUROC ≥ 0.60) are: **FiO2, pH, PaCO2, Lactate**. These carry a real "the doctor was worried / the patient got worse" signal: pH and PaCO2 are blood gas tests, FiO2 is respiratory support, and lactate is the test ordered when sepsis is suspected. Frequent blood gases suggest the patient's breathing is getting worse.

**What this means for the model:** the hour and the measurement counts are strong but partly encode the length of stay. A model that leans on them too much could learn a crude rule such as "long stay = risky"; this is checked with SHAP in stage 6 (06_explainability.md).

|                  |   value_auroc |   count_auroc |   rate_auroc |
|:-----------------|--------------:|--------------:|-------------:|
| FiO2             |         0.547 |         0.671 |        0.632 |
| Lactate          |         0.524 |         0.65  |        0.626 |
| pH               |         0.546 |         0.656 |        0.608 |
| PaCO2            |         0.517 |         0.657 |        0.608 |
| Alkalinephos     |         0.524 |         0.607 |        0.583 |
| AST              |         0.548 |         0.607 |        0.582 |
| Phosphate        |         0.501 |         0.663 |        0.582 |
| BaseExcess       |         0.537 |         0.609 |        0.582 |
| Bilirubin_total  |         0.524 |         0.605 |        0.58  |
| Magnesium        |         0.52  |         0.666 |        0.571 |
| SaO2             |         0.503 |         0.59  |        0.568 |
| Chloride         |         0.515 |         0.613 |        0.564 |
| PTT              |         0.523 |         0.614 |        0.563 |
| Calcium          |         0.55  |         0.664 |        0.562 |
| Potassium        |         0.515 |         0.659 |        0.56  |
| HCO3             |         0.506 |         0.603 |        0.559 |
| BUN              |         0.592 |         0.664 |        0.55  |
| WBC              |         0.564 |         0.662 |        0.544 |
| Creatinine       |         0.547 |         0.661 |        0.542 |
| Hct              |         0.558 |         0.65  |        0.537 |
| Hgb              |         0.563 |         0.653 |        0.537 |
| Fibrinogen       |         0.577 |         0.539 |        0.535 |
| Platelets        |         0.514 |         0.656 |        0.529 |
| Bilirubin_direct |         0.557 |         0.523 |        0.522 |
| Glucose          |         0.53  |         0.612 |        0.505 |
| TroponinI        |         0.531 |         0.504 |        0.501 |

## All features

| feature               | group               |   auroc | direction   |   coverage_% |
|:----------------------|:--------------------|--------:|:------------|-------------:|
| FiO2_n                | Measurement history |   0.671 | ↑ risk      |      100     |
| Magnesium_n           | Measurement history |   0.666 | ↑ risk      |      100     |
| Calcium_n             | Measurement history |   0.664 | ↑ risk      |      100     |
| BUN_n                 | Measurement history |   0.664 | ↑ risk      |      100     |
| Phosphate_n           | Measurement history |   0.663 | ↑ risk      |      100     |
| WBC_n                 | Measurement history |   0.662 | ↑ risk      |      100     |
| Creatinine_n          | Measurement history |   0.661 | ↑ risk      |      100     |
| Potassium_n           | Measurement history |   0.659 | ↑ risk      |      100     |
| PaCO2_n               | Measurement history |   0.657 | ↑ risk      |      100     |
| pH_n                  | Measurement history |   0.656 | ↑ risk      |      100     |
| Platelets_n           | Measurement history |   0.656 | ↑ risk      |      100     |
| Hgb_n                 | Measurement history |   0.653 | ↑ risk      |      100     |
| Hct_n                 | Measurement history |   0.65  | ↑ risk      |      100     |
| Lactate_n             | Measurement history |   0.65  | ↑ risk      |      100     |
| sirs                  | Clinical score      |   0.644 | ↑ risk      |      100     |
| MAP_n                 | Measurement history |   0.642 | ↑ risk      |      100     |
| O2Sat_n               | Measurement history |   0.641 | ↑ risk      |      100     |
| HR_n                  | Measurement history |   0.641 | ↑ risk      |      100     |
| ICULOS                | Admission           |   0.637 | ↑ risk      |      100     |
| Resp_n                | Measurement history |   0.636 | ↑ risk      |      100     |
| FiO2_rate             | Measurement history |   0.632 | ↑ risk      |      100     |
| Lactate_rate          | Measurement history |   0.626 | ↑ risk      |      100     |
| Temp_n                | Measurement history |   0.621 | ↑ risk      |      100     |
| Fibrinogen_hs         | Measurement history |   0.619 | ↑ risk      |       10.528 |
| SBP_n                 | Measurement history |   0.618 | ↑ risk      |      100     |
| PTT_n                 | Measurement history |   0.614 | ↑ risk      |      100     |
| Chloride_n            | Measurement history |   0.613 | ↑ risk      |      100     |
| Glucose_n             | Measurement history |   0.612 | ↑ risk      |      100     |
| HR_max6               | Vital trend         |   0.611 | ↑ risk      |       97.293 |
| Temp_max6             | Vital trend         |   0.61  | ↑ risk      |       88.414 |
| BaseExcess_n          | Measurement history |   0.609 | ↑ risk      |      100     |
| pH_rate               | Measurement history |   0.608 | ↑ risk      |      100     |
| PaCO2_rate            | Measurement history |   0.608 | ↑ risk      |      100     |
| AST_n                 | Measurement history |   0.607 | ↑ risk      |      100     |
| Alkalinephos_n        | Measurement history |   0.607 | ↑ risk      |      100     |
| Temp_mean6            | Vital trend         |   0.606 | ↑ risk      |       88.414 |
| Bilirubin_total_n     | Measurement history |   0.605 | ↑ risk      |      100     |
| DBP_n                 | Measurement history |   0.604 | ↑ risk      |      100     |
| HR_mean6              | Vital trend         |   0.604 | ↑ risk      |       97.293 |
| HR                    | Value               |   0.604 | ↑ risk      |       97.702 |
| HCO3_n                | Measurement history |   0.603 | ↑ risk      |      100     |
| Temp                  | Value               |   0.602 | ↑ risk      |       92.546 |
| Bilirubin_direct_hs   | Measurement history |   0.597 | ↑ risk      |        4.569 |
| Resp_mean6            | Vital trend         |   0.595 | ↑ risk      |       95.604 |
| Temp_min6             | Vital trend         |   0.593 | ↑ risk      |       88.414 |
| BUN                   | Value               |   0.592 | ↑ risk      |       79.508 |
| shock_index           | Clinical score      |   0.591 | ↑ risk      |       96.097 |
| SaO2_n                | Measurement history |   0.59  | ↑ risk      |      100     |
| HR_min6               | Vital trend         |   0.589 | ↑ risk      |       97.293 |
| Resp_max6             | Vital trend         |   0.588 | ↑ risk      |       95.604 |
| EtCO2_hs              | Measurement history |   0.587 | ↓ risk      |        8.338 |
| sofa_lite             | Clinical score      |   0.586 | ↑ risk      |      100     |
| Resp_min6             | Vital trend         |   0.585 | ↑ risk      |       95.604 |
| FiO2_hs               | Measurement history |   0.584 | ↓ risk      |       43.638 |
| Alkalinephos_rate     | Measurement history |   0.583 | ↑ risk      |      100     |
| AST_rate              | Measurement history |   0.582 | ↑ risk      |      100     |
| Phosphate_rate        | Measurement history |   0.582 | ↑ risk      |      100     |
| BaseExcess_rate       | Measurement history |   0.582 | ↑ risk      |      100     |
| Bilirubin_total_rate  | Measurement history |   0.58  | ↑ risk      |      100     |
| Resp                  | Value               |   0.579 | ↑ risk      |       96.952 |
| qsofa                 | Clinical score      |   0.578 | ↑ risk      |      100     |
| Fibrinogen            | Value               |   0.577 | ↑ risk      |       10.528 |
| Magnesium_rate        | Measurement history |   0.571 | ↑ risk      |      100     |
| SaO2_rate             | Measurement history |   0.568 | ↑ risk      |      100     |
| Chloride_rate         | Measurement history |   0.564 | ↑ risk      |      100     |
| WBC                   | Value               |   0.564 | ↑ risk      |       77.563 |
| Hgb                   | Value               |   0.563 | ↓ risk      |       79.058 |
| PTT_rate              | Measurement history |   0.563 | ↑ risk      |      100     |
| Calcium_rate          | Measurement history |   0.562 | ↑ risk      |      100     |
| Temp_std6             | Vital trend         |   0.562 | ↑ risk      |       49.317 |
| MAP_min6              | Vital trend         |   0.561 | ↓ risk      |       96.409 |
| Potassium_rate        | Measurement history |   0.56  | ↑ risk      |      100     |
| HCO3_rate             | Measurement history |   0.559 | ↑ risk      |      100     |
| Bilirubin_total_delta | Lab change          |   0.559 | ↑ risk      |        8.55  |
| HR_dev                | Vital trend         |   0.559 | ↑ risk      |       97.702 |
| Hct                   | Value               |   0.558 | ↓ risk      |       80.587 |
| Bilirubin_direct      | Value               |   0.557 | ↑ risk      |        4.569 |
| bun_creatinine        | Clinical score      |   0.557 | ↑ risk      |       78.585 |
| DBP_min6              | Vital trend         |   0.554 | ↓ risk      |       76.358 |
| SBP_min6              | Vital trend         |   0.553 | ↓ risk      |       94.59  |
| Temp_dev              | Vital trend         |   0.553 | ↑ risk      |       92.546 |
| BUN_rate              | Measurement history |   0.55  | ↑ risk      |      100     |
| Calcium               | Value               |   0.55  | ↓ risk      |       71.728 |
| Platelets_delta       | Lab change          |   0.549 | ↑ risk      |       41.709 |
| TroponinI_hs          | Measurement history |   0.549 | ↑ risk      |       15.155 |
| AST                   | Value               |   0.548 | ↑ risk      |       30.651 |
| FiO2                  | Value               |   0.547 | ↑ risk      |       43.638 |
| Creatinine            | Value               |   0.547 | ↑ risk      |       78.658 |
| pH                    | Value               |   0.546 | ↑ risk      |       45.431 |
| PaCO2_hs              | Measurement history |   0.546 | ↓ risk      |       44.225 |
| WBC_delta             | Lab change          |   0.546 | ↑ risk      |       43.481 |
| MAP                   | Value               |   0.545 | ↓ risk      |       97.232 |
| Unit2                 | Admission           |   0.545 | ↓ risk      |       60.316 |
| Unit1                 | Admission           |   0.545 | ↑ risk      |       60.316 |
| WBC_rate              | Measurement history |   0.544 | ↑ risk      |      100     |
| SBP_std6              | Vital trend         |   0.544 | ↑ risk      |       90.303 |
| Lactate_delta         | Lab change          |   0.542 | ↑ risk      |       17.825 |
| Creatinine_rate       | Measurement history |   0.542 | ↑ risk      |      100     |
| DBP                   | Value               |   0.541 | ↓ risk      |       79.459 |
| EtCO2_n               | Measurement history |   0.541 | ↑ risk      |      100     |
| HR_std6               | Vital trend         |   0.541 | ↑ risk      |       93.327 |
| PTT_hs                | Measurement history |   0.54  | ↑ risk      |       44.811 |
| Temp_diff6            | Vital trend         |   0.539 | ↑ risk      |       77.126 |
| Fibrinogen_n          | Measurement history |   0.539 | ↑ risk      |      100     |
| O2Sat_std6            | Vital trend         |   0.539 | ↑ risk      |       91.82  |
| DBP_mean6             | Vital trend         |   0.538 | ↓ risk      |       76.358 |
| Potassium_hs          | Measurement history |   0.538 | ↓ risk      |       81.792 |
| BaseExcess            | Value               |   0.537 | ↑ risk      |       31.837 |
| Hct_rate              | Measurement history |   0.537 | ↑ risk      |      100     |
| MAP_mean6             | Vital trend         |   0.537 | ↓ risk      |       96.409 |
| pH_hs                 | Measurement history |   0.537 | ↓ risk      |       45.431 |
| Hgb_rate              | Measurement history |   0.537 | ↑ risk      |      100     |
| AST_hs                | Measurement history |   0.536 | ↑ risk      |       30.651 |
| Bilirubin_total_hs    | Measurement history |   0.536 | ↑ risk      |       30.181 |
| MAP_std6              | Vital trend         |   0.536 | ↑ risk      |       92.2   |
| Alkalinephos_hs       | Measurement history |   0.535 | ↑ risk      |       30.33  |
| Fibrinogen_rate       | Measurement history |   0.535 | ↑ risk      |      100     |
| O2Sat_min6            | Vital trend         |   0.534 | ↓ risk      |       96.633 |
| SBP                   | Value               |   0.534 | ↓ risk      |       96.111 |
| sofa_rise24           | Clinical score      |   0.533 | ↑ risk      |      100     |
| EtCO2                 | Value               |   0.533 | ↓ risk      |        8.338 |
| HR_diff6              | Vital trend         |   0.531 | ↑ risk      |       82.105 |
| TroponinI             | Value               |   0.531 | ↑ risk      |       15.155 |
| Glucose               | Value               |   0.53  | ↑ risk      |       85.39  |
| Platelets_rate        | Measurement history |   0.529 | ↑ risk      |      100     |
| HospAdmTime           | Admission           |   0.527 | ↑ risk      |      100     |
| SBP_mean6             | Vital trend         |   0.525 | ↓ risk      |       94.59  |
| Lactate               | Value               |   0.524 | ↓ risk      |       29.609 |
| Alkalinephos          | Value               |   0.524 | ↑ risk      |       30.33  |
| Bilirubin_total       | Value               |   0.524 | ↑ risk      |       30.181 |
| BaseExcess_hs         | Measurement history |   0.523 | ↓ risk      |       31.837 |
| PTT                   | Value               |   0.523 | ↑ risk      |       44.811 |
| Bilirubin_direct_n    | Measurement history |   0.523 | ↑ risk      |      100     |
| Bilirubin_direct_rate | Measurement history |   0.522 | ↑ risk      |      100     |
| Resp_dev              | Vital trend         |   0.522 | ↑ risk      |       96.952 |
| DBP_max6              | Vital trend         |   0.521 | ↓ risk      |       76.358 |
| MAP_diff6             | Vital trend         |   0.521 | ↓ risk      |       81.685 |
| SBP_diff6             | Vital trend         |   0.521 | ↓ risk      |       80.629 |
| Magnesium             | Value               |   0.52  | ↑ risk      |       72.106 |
| BUN_hs                | Measurement history |   0.519 | ↓ risk      |       79.508 |
| DBP_std6              | Vital trend         |   0.518 | ↑ risk      |       72.554 |
| O2Sat_mean6           | Vital trend         |   0.518 | ↓ risk      |       96.633 |
| EtCO2_min6            | Vital trend         |   0.518 | ↓ risk      |        4.638 |
| PaCO2                 | Value               |   0.517 | ↓ risk      |       44.225 |
| Calcium_hs            | Measurement history |   0.517 | ↓ risk      |       71.728 |
| EtCO2_dev             | Vital trend         |   0.517 | ↓ risk      |        8.338 |
| Creatinine_hs         | Measurement history |   0.517 | ↓ risk      |       78.658 |
| EtCO2_mean6           | Vital trend         |   0.517 | ↓ risk      |        4.638 |
| MAP_dev               | Vital trend         |   0.516 | ↓ risk      |       97.232 |
| Chloride              | Value               |   0.515 | ↓ risk      |       46.383 |
| Potassium             | Value               |   0.515 | ↓ risk      |       81.792 |
| DBP_diff6             | Vital trend         |   0.515 | ↓ risk      |       66.748 |
| SBP_dev               | Vital trend         |   0.514 | ↓ risk      |       96.111 |
| EtCO2_max6            | Vital trend         |   0.514 | ↓ risk      |        4.638 |
| Platelets             | Value               |   0.514 | ↓ risk      |       77.739 |
| Gender                | Admission           |   0.513 | ↑ risk      |      100     |
| Resp_std6             | Vital trend         |   0.513 | ↑ risk      |       90.592 |
| MAP_max6              | Vital trend         |   0.512 | ↓ risk      |       96.409 |
| Hct_hs                | Measurement history |   0.512 | ↓ risk      |       80.587 |
| SaO2_hs               | Measurement history |   0.511 | ↑ risk      |       30.179 |
| Magnesium_hs          | Measurement history |   0.511 | ↓ risk      |       72.106 |
| DBP_dev               | Vital trend         |   0.511 | ↓ risk      |       79.459 |
| O2Sat_max6            | Vital trend         |   0.51  | ↑ risk      |       96.633 |
| pulse_pressure        | Clinical score      |   0.51  | ↓ risk      |       79.458 |
| MAP_hs                | Measurement history |   0.51  | ↓ risk      |       97.232 |
| O2Sat_hs              | Measurement history |   0.509 | ↓ risk      |       97.536 |
| EtCO2_diff6           | Vital trend         |   0.509 | ↓ risk      |        7.112 |
| O2Sat_dev             | Vital trend         |   0.509 | ↑ risk      |       97.536 |
| Hgb_hs                | Measurement history |   0.507 | ↓ risk      |       79.058 |
| O2Sat                 | Value               |   0.507 | ↓ risk      |       97.536 |
| Platelets_hs          | Measurement history |   0.507 | ↓ risk      |       77.739 |
| HCO3_hs               | Measurement history |   0.507 | ↑ risk      |       43.449 |
| Creatinine_delta      | Lab change          |   0.507 | ↑ risk      |       42.87  |
| WBC_hs                | Measurement history |   0.507 | ↓ risk      |       77.563 |
| SBP_hs                | Measurement history |   0.506 | ↓ risk      |       96.111 |
| HCO3                  | Value               |   0.506 | ↑ risk      |       43.449 |
| HR_hs                 | Measurement history |   0.506 | ↓ risk      |       97.702 |
| Glucose_rate          | Measurement history |   0.505 | ↑ risk      |      100     |
| TroponinI_n           | Measurement history |   0.504 | ↑ risk      |      100     |
| SaO2                  | Value               |   0.503 | ↑ risk      |       30.179 |
| Resp_diff6            | Vital trend         |   0.503 | ↑ risk      |       81.383 |
| DBP_hs                | Measurement history |   0.503 | ↓ risk      |       79.459 |
| Phosphate_hs          | Measurement history |   0.503 | ↑ risk      |       57.297 |
| Temp_hs               | Measurement history |   0.502 | ↓ risk      |       92.546 |
| Chloride_hs           | Measurement history |   0.502 | ↑ risk      |       46.383 |
| EtCO2_std6            | Vital trend         |   0.502 | ↓ risk      |        4.129 |
| Age                   | Admission           |   0.502 | ↓ risk      |      100     |
| Lactate_hs            | Measurement history |   0.502 | ↑ risk      |       29.609 |
| O2Sat_diff6           | Vital trend         |   0.501 | ↑ risk      |       81.946 |
| TroponinI_rate        | Measurement history |   0.501 | ↑ risk      |      100     |
| Phosphate             | Value               |   0.501 | ↓ risk      |       57.297 |
| Glucose_hs            | Measurement history |   0.501 | ↑ risk      |       85.39  |
| Resp_hs               | Measurement history |   0.5   | ↑ risk      |       96.952 |
| SBP_max6              | Vital trend         |   0.5   | ↑ risk      |       94.59  |
