# 4. First Models: Logistic Regression and LightGBM

Thresholds were chosen on the validation set to maximize utility; the tables show results on test sets that were never touched.

## Internal test set (both hospitals mixed)

|                             |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |   threshold |
|:----------------------------|----------:|--------:|--------:|---------------:|------------------------------:|------------:|
| SIRS (clinical rule)        |     0.083 |   0.642 |   0.029 |          8.562 |                         2.055 |       3     |
| Logistic regression         |     0.322 |   0.784 |   0.083 |         13.994 |                         3.359 |       0.027 |
| LightGBM                    |     0.451 |   0.852 |   0.125 |         14.031 |                         3.368 |       0.028 |
| LightGBM (no time features) |     0.419 |   0.841 |   0.105 |         18.69  |                         4.486 |       0.023 |

## Same hospital: train on A, test on A's test patients

|                             |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |   threshold |
|:----------------------------|----------:|--------:|--------:|---------------:|------------------------------:|------------:|
| SIRS (clinical rule)        |     0.053 |   0.607 |   0.03  |         34.956 |                         8.389 |       2     |
| Logistic regression         |     0.357 |   0.772 |   0.081 |         19.332 |                         4.64  |       0.027 |
| LightGBM                    |     0.422 |   0.822 |   0.109 |         22.409 |                         5.378 |       0.018 |
| LightGBM (no time features) |     0.364 |   0.799 |   0.087 |         19.57  |                         4.697 |       0.025 |

## External validation: train on A, test on hospital B

This setup uses **the same models** as the previous one; only the test hospital differs.

|                             |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |   threshold |
|:----------------------------|----------:|--------:|--------:|---------------:|------------------------------:|------------:|
| SIRS (clinical rule)        |    -0.014 |   0.665 |   0.028 |         26.174 |                         6.282 |       2     |
| Logistic regression         |     0.238 |   0.72  |   0.056 |         10.796 |                         2.591 |       0.027 |
| LightGBM                    |     0.262 |   0.762 |   0.064 |         12.401 |                         2.976 |       0.018 |
| LightGBM (no time features) |     0.24  |   0.756 |   0.055 |          9.554 |                         2.293 |       0.025 |

## Feature importance (LightGBM, internal setup)

![](figures/feature_importance.png)

Share of total gain taken by the features that encode length of stay (ICULOS and the `_n` measurement counts): **24.4%**.

|                |   share_% |
|:---------------|----------:|
| ICULOS         |      14.7 |
| FiO2_hs        |       3.4 |
| HospAdmTime    |       3.2 |
| HR_n           |       2.4 |
| O2Sat_n        |       2.2 |
| Lactate_hs     |       2.1 |
| Temp_max6      |       1.8 |
| Platelets      |       1.7 |
| WBC            |       1.7 |
| Creatinine     |       1.6 |
| Age            |       1.6 |
| Temp           |       1.5 |
| PTT            |       1.5 |
| shock_index    |       1.5 |
| WBC_delta      |       1.4 |
| bun_creatinine |       1.3 |
| BUN            |       1.3 |
| Temp_dev       |       1   |
| PaCO2_hs       |       1   |
| Resp_mean6     |       1   |

## Interpretation

1. **LightGBM beats the clinical rule by a wide margin.** Internal test utility 0.083 → 0.451. Logistic regression scores 0.322; the gap shows that non-linear relations and missing-data patterns matter.
2. **The score is high but must be read honestly.** The winning challenge score (~0.36) came from a hidden test set that also contained a third hospital never seen in training. Our internal test comes from hospitals seen in training, so a higher score is expected. External validation is the real measure.
3. **The main cause of the drop is the hospital change.** The same A model scores 0.422 on A's test patients and 0.262 on B: a loss of **0.16** points when the hospital changes. Training on half the data seems to matter much less (0.451 → 0.422, 0.03 points; a rough estimate, since the test sets differ). Measurement habits differ between hospitals (e.g. EtCO2 was never measured in A, only in B).
4. **Length of stay is the single most important feature, but the model does not depend on it.** ICULOS takes 14.7% of the total gain; removing the time features lowers utility only from 0.451 to 0.419. The model can recover most of the same information from other features.
5. **The alarm burden is high.** At the chosen threshold LightGBM alarms in 14% of hours (~3.4 alarm hours per patient-day). The utility score barely penalizes false alarms; in a real ICU this would cause alarm fatigue. The threshold / alarm trade-off is studied in stage 7 (07_alarm_burden.md).
