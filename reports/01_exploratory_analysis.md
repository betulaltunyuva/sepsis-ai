# 1. Exploratory Analysis

## Size

|       |   patients |   hours |   septic_patients | sepsis_rate   |   median_stay_h |   median_age |
|:------|-----------:|--------:|------------------:|:--------------|----------------:|-------------:|
| A     |      20336 |  790215 |              1790 | 8.8%          |              39 |        64.67 |
| B     |      20000 |  761995 |              1142 | 5.7%          |              38 |        62    |
| Total |      40336 | 1552210 |              2932 | 7.3%          |              38 |        63.11 |

- Share of hours with a positive label: **1.80%** (a strong class imbalance for training).

## When does sepsis start?

- Median t_sepsis of septic patients: **hour 34**
- In **14.5%** of septic patients sepsis starts within the first 6 hours (little history is available for an early warning).

![](figures/sepsis_onset.png)

![](figures/length_of_stay.png)

## Missing data

Share of all hours in which each variable is **empty**:

|                  | group       |   missing_% |
|:-----------------|:------------|------------:|
| Age              | Demographic |         0   |
| ICULOS           | Demographic |         0   |
| Gender           | Demographic |         0   |
| HospAdmTime      | Demographic |         0   |
| HR               | Vital       |         9.9 |
| MAP              | Vital       |        12.5 |
| O2Sat            | Vital       |        13.1 |
| SBP              | Vital       |        14.6 |
| Resp             | Vital       |        15.4 |
| DBP              | Vital       |        31.3 |
| Unit1            | Demographic |        39.4 |
| Unit2            | Demographic |        39.4 |
| Temp             | Vital       |        66.2 |
| Glucose          | Lab         |        82.9 |
| Potassium        | Lab         |        90.7 |
| Hct              | Lab         |        91.1 |
| FiO2             | Lab         |        91.7 |
| Hgb              | Lab         |        92.6 |
| pH               | Lab         |        93.1 |
| BUN              | Lab         |        93.1 |
| WBC              | Lab         |        93.6 |
| Magnesium        | Lab         |        93.7 |
| Creatinine       | Lab         |        93.9 |
| Platelets        | Lab         |        94.1 |
| Calcium          | Lab         |        94.1 |
| PaCO2            | Lab         |        94.4 |
| BaseExcess       | Lab         |        94.6 |
| Chloride         | Lab         |        95.5 |
| HCO3             | Lab         |        95.8 |
| Phosphate        | Lab         |        96   |
| EtCO2            | Vital       |        96.3 |
| SaO2             | Lab         |        96.5 |
| PTT              | Lab         |        97.1 |
| Lactate          | Lab         |        97.3 |
| AST              | Lab         |        98.4 |
| Alkalinephos     | Lab         |        98.4 |
| Bilirubin_total  | Lab         |        98.5 |
| TroponinI        | Lab         |        99   |
| Fibrinogen       | Lab         |        99.3 |
| Bilirubin_direct | Lab         |        99.8 |

![](figures/missing_data.png)

## Values in positive and negative hours

|            |   Label=0 (median) |   Label=1 (median) |
|:-----------|-------------------:|-------------------:|
| HR         |              83    |               90   |
| Temp       |              37    |               37.3 |
| Resp       |              18    |               20   |
| MAP        |              80    |               78   |
| SBP        |             121    |              118   |
| O2Sat      |              98    |               98   |
| Lactate    |               1.8  |                1.7 |
| WBC        |              10.3  |               11.8 |
| Creatinine |               0.93 |                1.2 |
| Platelets  |             181    |              163   |

![](figures/value_distributions.png)
