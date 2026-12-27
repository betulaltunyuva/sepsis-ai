# Model Card: SepsisAI LightGBM early-warning model

A one-page summary of what the main SepsisAI model is, what it was tested on, where it works, where it fails and what it must not be used for. It follows the structure of *Model Cards for Model Reporting* (Mitchell et al., 2019). Every number links back to a report in [`reports/`](reports/).

> [!WARNING]
> **Research use only.** This model has never been evaluated prospectively or in a clinical setting and must not be used to make decisions about patients.

---

## 1. Model details

| | |
|---|---|
| **Developer** | Betül ALTUNYUVA |
| **Version / date** | Stage 14, December 2026 |
| **Type** | Gradient-boosted decision trees (LightGBM 4.7, binary objective) |
| **Input** | 194 features per ICU hour, computed only from data available up to that hour: last values, measurement history, 6-hour vital-sign trends, lab changes, clinical scores (SIRS, qSOFA, partial SOFA) and admission fields ([report 3](reports/03_features.md)) |
| **Output** | A risk score every hour; an alarm when the score is above a threshold chosen on validation data |
| **Training** | Early stopping on validation AUPRC (120 trees for the internal model, 210 for the hospital-A model); learning rate 0.05, 63 leaves; no class weighting |
| **Variants** | `lgbm_internal` (trained on both hospitals), `lgbm_external` (hospital A only), plus a "first 48 h only" model used for hospital adaptation ([report 10](reports/10_shortcut_free_training.md)) |
| **Explanations** | Exact TreeSHAP for every alarm; the dashboard shows the top reasons for each hour ([report 6](reports/06_explainability.md)) |
| **License** | Code: MIT. Data and derived files: ODbL v1.0 ([LICENSE](LICENSE)) |

## 2. Intended use

- **Primary use:** research and teaching on early sepsis prediction, shortcut learning, hospital shift, calibration and alarm fatigue.
- **Primary users:** students and researchers in clinical machine learning.
- **Out of scope:**
  - any clinical decision, triage or alerting for real patients;
  - use in a hospital other than the two in the training data without local validation, recalibration and fine-tuning (Sections 6 and 7);
  - patient populations outside adult ICUs, or settings where hourly vital signs are not recorded.

## 3. Training and evaluation data

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) public training set: 40,336 adult ICU patients from two U.S. hospitals (A: 20,336, 8.8% septic; B: 20,000, 5.7% septic), 1.55 million hourly rows, 40 variables. The label turns positive 6 hours before the Sepsis-3 onset time.

| Setup | Training | Threshold chosen on | Tested on |
|---|---|---|---|
| Internal | 28,235 patients (70%, both hospitals) | 6,050 validation patients | 6,051 test patients |
| A → A | 14,235 hospital-A patients | 3,050 hospital-A patients | 3,051 held-out hospital-A patients |
| A → B | same hospital-A model | same | all 20,000 hospital-B patients |

Splits are by patient and stratified by hospital and sepsis status; they are fixed in [`splits/`](splits/).

## 4. Metrics

- **Normalized utility** (official challenge metric): rewards alarms 12 to 6 hours before onset, penalizes late and false alarms. 1 = perfect, 0 = never alarm.
- **AUROC / AUPRC** per hour.
- **Alarm burden:** share of septic patients alarmed in time, share of non-septic patients with any alarm, new alarms per patient-day.
- **Calibration:** expected/observed ratio (E/O), calibration slope, Brier score, ECE.
- **Uncertainty:** 95% patient-level bootstrap intervals; key results repeated with three random seeds.

## 5. Performance

**Complete records** ([report 8](reports/08_results.md)):

| | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|
| Utility [95% CI] | **0.451** [0.414, 0.489] | 0.422 [0.374, 0.468] | 0.262 [0.237, 0.290] |
| AUROC | 0.852 | 0.822 | 0.762 |
| SIRS (clinical rule), utility | 0.083 | 0.053 | −0.014 |

**First 48 hours of each stay**, where the record-length shortcut cannot act ([report 9](reports/09_shortcut_impact.md)): utility **0.234** internally and **0.012** on hospital B, not distinguishable from SIRS (0.023).

**Over ten training seeds** ([report 21](reports/21_seed_ensemble.md)): internal utility 0.439 ± 0.008 (this model, seed 42, is the highest of the ten); first 48 hours 0.215 ± 0.012 internally and 0.036 ± 0.030 on hospital B.

**Alarm burden** at the default threshold, internal test ([report 7](reports/07_alarm_burden.md)): 82% of septic patients alarmed within the ideal window, 30% of non-septic patients receive at least one false alarm, 57% of septic patients get their first alarm more than 12 hours early, 0.47 new alarms per patient-day (0.33 with the 3-hour average rule).

**Calibration**, first 48 hours ([report 12](reports/12_calibration_subgroups.md)):

| | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|
| E/O [95% CI] | 0.98 [0.88, 1.12] | 0.83 [0.72, 1.00] | 0.72 [0.67, 0.79] |
| Slope [95% CI] | 1.05 [0.98, 1.13] | 0.83 [0.73, 0.93] | 0.66 [0.60, 0.73] |

## 6. Factors and subgroups

Evaluated by age, sex, ICU type and hospital ([report 12](reports/12_calibration_subgroups.md)):

- **Age and sex:** no significant utility difference on the internal test. Lowest group: age 80+ (0.371 vs. 0.485; difference 0.114 [−0.002, 0.230]).
- **ICU type:** on hospital B, medical-ICU patients score 0.178 vs. 0.312 for patients with no recorded unit (difference 0.134 [0.069, 0.199]) at the same AUROC. 46% vs. 20% of non-septic patients get an alarm. The unit fields are model inputs and are missing for about half of hospital A's patients, but retraining without them did not close the gap: false alarms moved from the medical to the surgical ICU and the gap shrank only from 0.115 to 0.093 (mean of 3 seeds; [report 13](reports/13_icu_unit_fields.md)). A single threshold for all ICU types is the main issue: per-unit thresholds that give each unit the same false-alarm rate, chosen on ~1,000 local patients, cut the spread in false alarms from 24 to 3 points and raise utility slightly (0.277 → 0.286; [report 14](reports/14_unit_thresholds.md)). Medical-ICU sepsis is still caught in time less often (58% vs. 64–72%).
- **Hospital:** the largest factor. Performance and calibration drop sharply in the unseen hospital.
- **Not available:** ethnicity, insurance, socioeconomic status. Sex is recorded as binary.

## 7. Known failure modes

1. **Record-length shortcut.** In this dataset septic patients' records end about 3 hours after onset, so 83% of patients still recorded at hour 72 are septic. The model uses "hours in ICU" as the top reason for 40% of its alarms. Complete-record scores are therefore optimistic ([report 9](reports/09_shortcut_impact.md)).
2. **New hospitals.** Without local data the model is no better than SIRS on hospital B's first 48 hours (an ensemble of ten seeds is slightly better, 0.054 vs. 0.023). Weak transfer holds in both directions (from B to A: 0.043 ± 0.015). Training shorter is not a reliable fix: it helped from A to B but hurt from B to A ([report 23](reports/23_reverse_direction.md)). Re-tuning the threshold does not help; fine-tuning with about **5,000 local patients** does ([report 11](reports/11_hospital_adaptation.md)).
3. **Miscalibration elsewhere.** Risk percentages are reliable in the training hospitals but underestimate risk by ~28% on hospital B. Local recalibration (~1,000–5,000 patients) fixes the numbers but not the alarms ([report 12](reports/12_calibration_subgroups.md)).
4. **Early alarms.** More than half of septic patients are alarmed more than 12 hours before onset, which the utility metric treats as false alarms.
5. **Record-keeping signals and one threshold for every unit.** Features such as a missing ICU unit or the number of lab measurements reflect documentation habits as well as physiology. Removing the unit fields costs nothing but does not balance alarm burden across ICU types. Per-unit thresholds chosen to equalize false alarms on local data do; thresholds copied from the training hospital make it worse (69% false alarms in hospital B's surgical ICU).

## 8. Recommendations

- Report scores on the first 48 hours and time-stratified AUROC, not only complete-record utility.
- Before any use in a new hospital: validate locally, recalibrate the risk score, fine-tune with several thousand local admissions, and set per-unit thresholds that equalize the false-alarm rate on ~1,000 local patients.
- Treat SHAP reasons as a description of the model, not of the patient's physiology.

## 9. Ethical considerations

- The data are de-identified and public under ODbL; no patient data are stored in this repository except a small, derived demo sample with the same license.
- Over-reliance on an uncalibrated or shortcut-driven score could cause missed sepsis or alarm fatigue. Both risks are measured and documented above.
- Every analysis is reproducible from the scripts with fixed seeds and is covered by automated tests, so each claim above can be checked.

## 10. How to reproduce

Run the 45-step pipeline described in [DETAILS.md](DETAILS.md#-getting-started). Trained models are not included; they are rebuilt from the public data with fixed seeds.
