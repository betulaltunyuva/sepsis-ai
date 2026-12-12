# 2. Evaluation Setup and Reference Scores

## Setup

- **Patient-level splits:** all hours of a patient are in a single split (`splits/patient_splits.csv`). Train 70%, validation 15%, test 15%, stratified by sepsis status and hospital.
- **External validation:** tune on hospital A, measure on the unseen hospital B.
- **Main metric:** the official PhysioNet 2019 *normalized utility* score. 1 = perfect timing, 0 = never alarm, negative = worse than never alarming. Implemented in `src/sepsisai/metrics.py` and checked against the official code in `tests/test_metrics.py`.
- **Secondary metrics:** AUROC, AUPRC (more honest under class imbalance), alarm rate.
- **Threshold selection:** only on the tuning set, never by looking at the test set.

## Internal test set

| method               |   threshold |   tuning_utility |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |
|:---------------------|------------:|-----------------:|----------:|--------:|--------:|---------------:|------------------------------:|
| Never alarm          |        0.5  |            0     |     0     |   0.5   |   0.018 |          0     |                         0     |
| Alarm every hour     |        0.5  |           -0.612 |    -0.585 |   0.5   |   0.018 |        100     |                        24     |
| SIRS                 |        3    |            0.092 |     0.083 |   0.642 |   0.029 |          8.562 |                         2.055 |
| qSOFA (2 components) |        2    |            0.013 |     0.018 |   0.576 |   0.023 |          3.714 |                         0.891 |
| Shock index          |        1.02 |            0.025 |     0.028 |   0.57  |   0.025 |          7.422 |                         1.781 |

## Same hospital: tuned on A's validation set, reported on A's test set (A → A)

| method               |   threshold |   tuning_utility |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |
|:---------------------|------------:|-----------------:|----------:|--------:|--------:|---------------:|------------------------------:|
| Never alarm          |       0.5   |            0     |     0     |   0.5   |   0.022 |          0     |                         0     |
| Alarm every hour     |       0.5   |           -0.322 |    -0.309 |   0.5   |   0.022 |        100     |                        24     |
| SIRS                 |       2     |            0.102 |     0.053 |   0.607 |   0.03  |         34.956 |                         8.389 |
| qSOFA (2 components) |       2     |            0.012 |     0.018 |   0.562 |   0.026 |          4.33  |                         1.039 |
| Shock index          |       0.979 |            0.031 |     0.014 |   0.526 |   0.025 |         10.292 |                         2.47  |

## External validation: hospital B

| method               |   threshold |   tuning_utility |   utility |   auroc |   auprc |   alarm_rate_% |   alarm_hours_per_patient_day |
|:---------------------|------------:|-----------------:|----------:|--------:|--------:|---------------:|------------------------------:|
| Never alarm          |       0.5   |            0     |     0     |   0.5   |   0.014 |          0     |                         0     |
| Alarm every hour     |       0.5   |           -0.311 |    -1.059 |   0.5   |   0.014 |        100     |                        24     |
| SIRS                 |       2     |            0.092 |    -0.014 |   0.665 |   0.028 |         26.174 |                         6.282 |
| qSOFA (2 components) |       1     |            0.025 |    -0.18  |   0.578 |   0.018 |         31.573 |                         7.578 |
| Shock index          |       0.981 |            0.036 |     0.019 |   0.605 |   0.025 |          8.591 |                         2.062 |

## Interpretation

1. **Clinical rules are weak.** The best rule is SIRS: utility ~0.08 and AUROC ~0.64 on the internal test. The best teams in the challenge scored about 0.36 on the hidden test set. The bar for our models: beat SIRS first, then reach the 0.3 range.
2. **Thresholds do not transfer between hospitals.** The SIRS ≥ 2 threshold chosen on A alarms in ~26% of hours on B and utility turns negative. The same risk applies to ML models: external validation and threshold/calibration tuning will be an important part of the project.
3. **The baseline of AUPRC is the share of positive hours** (~0.018 internal, ~0.014 on B). AUPRC must be read against this baseline; AUROC alone can look misleadingly good.
4. **Normalized utility depends on the hospital's sepsis rate.** "Alarm every hour" scores ~-0.31 on A and ~-1.06 on B. Keep this in mind when comparing scores across hospitals.
