# 6. Explainability: What Does the Model Look At?

Exact TreeSHAP values of LightGBM on 60,000 random hours of the internal test set and on all 32,583 alarm hours.

## What does the model look at overall?

![](figures/shap_importance.png)

Share of the total effect by feature group:

|                     |   share_% |
|:--------------------|----------:|
| Measurement history |      31.5 |
| Value               |      22.7 |
| Vital trend         |      20.7 |
| Admission           |      14.9 |
| Clinical score      |       7.8 |
| Lab change          |       2.4 |

Share of the features that encode length of stay (ICULOS and measurement counts): **12.8%** (ICULOS alone: 6.0%).

## How do values affect the prediction?

![](figures/shap_beeswarm.png)

![](figures/shap_dependence.png)

## What does it rely on most when it alarms?

In each alarm hour, the feature that **raises the risk most** was counted:

| feature                                           | group               |   share_of_alarms_% |
|:--------------------------------------------------|:--------------------|--------------------:|
| Hours in ICU                                      | Admission           |                39.6 |
| FiO2 (oxygen given) · hours since last measured   | Measurement history |                32.9 |
| Lactate · hours since last measured               | Measurement history |                 5.3 |
| Time from hospital to ICU admission               | Admission           |                 5.2 |
| Shock index (HR/SBP)                              | Clinical score      |                 4.6 |
| Temperature · 6 h maximum                         | Vital trend         |                 4.4 |
| Temperature                                       | Value               |                 3.8 |
| SOFA rise (24 h)                                  | Clinical score      |                 0.8 |
| Creatinine                                        | Value               |                 0.8 |
| White blood cells · change between last two tests | Lab change          |                 0.7 |
| EtCO2 · hours since last measured                 | Measurement history |                 0.5 |
| ALP · hours since last measured                   | Measurement history |                 0.3 |
| SIRS score                                        | Clinical score      |                 0.2 |
| Platelets                                         | Value               |                 0.2 |
| White blood cells                                 | Value               |                 0.1 |

By group:

|                     |   share_of_alarms_% |
|:--------------------|--------------------:|
| Admission           |                44.7 |
| Measurement history |                39.1 |
| Clinical score      |                 5.6 |
| Value               |                 5.1 |
| Vital trend         |                 4.6 |
| Lab change          |                 0.8 |

## Difference between true sepsis alarms and false alarms

Mean SHAP values. Top: features that drive false alarms more; bottom: features that stand out more in the alarms of septic patients.

| feature                                           |   septic_patient_alarm |   false_alarm |
|:--------------------------------------------------|-----------------------:|--------------:|
| FiO2 (oxygen given) · hours since last measured   |                  0.16  |         0.246 |
| Temperature · 6 h maximum                         |                  0.037 |         0.082 |
| Lactate · hours since last measured               |                  0.067 |         0.108 |
| Temperature                                       |                  0.041 |         0.078 |
| Time from hospital to ICU admission               |                  0.074 |         0.105 |
| Shock index (HR/SBP)                              |                  0.032 |         0.062 |
| Calcium                                           |                  0.012 |         0.001 |
| White blood cells · change between last two tests |                  0.029 |         0.015 |
| Bicarbonate · number of measurements              |                  0.023 |        -0.003 |
| O₂ saturation · number of measurements            |                  0.145 |         0.021 |
| Heart rate · number of measurements               |                  0.156 |         0.025 |
| Hours in ICU                                      |                  0.953 |         0.133 |

## ⚠️ A shortcut that comes from the structure of the dataset

For most alarms the strongest reason is "hours in the ICU". The cause is how the dataset was built:

- Septic patients' records are **cut off** at most a few hours after clinical sepsis onset (exactly 3 hours after: 64% of patients; 2 hours after: 27%). This is where the challenge's scoring window (t_sepsis + 3 h) ends.
- The records of non-septic patients are mostly shorter than 2 days. So most of the patients still recorded at late ICU hours are septic:

|   hour |   patients_still_recorded |   of_which_septic_% |
|-------:|--------------------------:|--------------------:|
|      0 |                     40336 |                 7.3 |
|     24 |                     29795 |                 6.1 |
|     48 |                      8570 |                14.2 |
|     72 |                      1030 |                82.5 |
|     96 |                       694 |                83.9 |
|    144 |                       346 |                81.5 |

The model cannot see when the record will end, so this is **not a leak**. But the relation "recorded for a long time = sepsis" belongs to the structure of this dataset more than to the physiology of a real ICU; it would not work the same way in another hospital or in real use.

### Alarm reasons of the model without time features

What does stage 4's `lgbm_no_time` model (no ICULOS and no measurement counts) rely on when it alarms?

| feature                                           | group               |   share_of_alarms_% |
|:--------------------------------------------------|:--------------------|--------------------:|
| FiO2 (oxygen given) · hours since last measured   | Measurement history |                51.3 |
| Lactate · hours since last measured               | Measurement history |                11.6 |
| Temperature                                       | Value               |                 5.9 |
| SIRS score                                        | Clinical score      |                 5.3 |
| Temperature · 6 h maximum                         | Vital trend         |                 4.5 |
| Time from hospital to ICU admission               | Admission           |                 4.4 |
| EtCO2 · hours since last measured                 | Measurement history |                 2.2 |
| PTT · hours since last measured                   | Measurement history |                 2.2 |
| White blood cells · change between last two tests | Lab change          |                 2   |
| SOFA-lite score                                   | Clinical score      |                 2   |

By group:

|                     |   share_of_alarms_% |
|:--------------------|--------------------:|
| Measurement history |                71.7 |
| Clinical score      |                 8.4 |
| Value               |                 7.2 |
| Vital trend         |                 5.2 |
| Admission           |                 4.4 |
| Lab change          |                 3.1 |

## Interpretation

1. **45% of the full model's alarms rest on admission information** (mostly ICULOS). Although the time features look like a small contribution to the overall score (stage 4: 0.451 → 0.419), looking at individual alarms shows the model leans on this shortcut clearly.
2. **The shortcut comes partly from the structure of the dataset** (table above). So for clinically defensible alarms the model without time features is a more trustworthy candidate; the score cost is ~0.03.
3. **When FiO2 and lactate were measured** is among the strongest signals for both models: a recent measurement (blue dots) raises the risk. In other words, "the patient is on oxygen / lactate is being checked", that is, the clinician's suspicion, is an important input to the model.
4. **False alarms are clinically understandable:** fever, shock index, FiO2 and lactate checks are high in false alarms too. Patients who get a false alarm mostly look genuinely ill.
