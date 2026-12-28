# Record-Length Shortcuts and Hospital Shift in Early Sepsis Prediction: A Re-evaluation on the PhysioNet/CinC 2019 Challenge Data

**Betül ALTUNYUVA**

*Draft · December 2026* · [Türkçe sürüm](SepsisAI_paper.tr.md)

> **Note to the author (remove before submission):** affiliation and contact details are left blank. All references were checked against Crossref, PubMed and arXiv on 12 December 2026 (authors, title, journal, year, volume and pages). A targeted literature check ([literature_notes.md](literature_notes.md)) found that the length-of-stay difference had been noted [15] and that ICULOS is sometimes removed as a leakage precaution [16], but no description of the truncation mechanism or of its effect on scores; a full citation search is still advisable before claiming novelty.

---

## Abstract

**Background.** Early sepsis prediction models are often compared on the PhysioNet/Computing in Cardiology Challenge 2019 data by a normalized utility score on complete ICU records. We asked how much of this score reflects recognizing sepsis, and whether models carry over to a new hospital.

**Methods.** On 40,336 ICU patients from two hospitals we trained LightGBM on 194 causal hourly features, sequence models and logistic regression, and retrained the challenge-winning method. We compared them with clinical rules (SIRS, qSOFA) using patient-level splits, an unseen-hospital test, bootstrap confidence intervals and repeated training seeds. We explained alarms with SHAP, restricted evaluation to each patient's first 48 hours, and tested adaptation with 250–10,000 local patients.

**Results.** Septic patients' records end about 3 hours after onset, while 99.4% of other stays are shorter than 60 hours, so 83% of patients still recorded at hour 72 are septic. Hours in the ICU was the main reason for 40% of LightGBM's alarms. Its utility fell from 0.451 (95% CI 0.414–0.489) on complete records to 0.234 (0.174–0.288) on the first 48 hours (means over ten seeds: 0.439 and 0.215; SIRS: 0.083 and 0.008); the challenge-winning method also lost half its score. Discrimination at a fixed ICU time remained (AUROC 0.79–0.84). In the unseen hospital, first-48-hour utility was 0.036 ± 0.030 over ten seeds (SIRS: 0.023). Models trained without the shortcut did not transfer better; fine-tuning with 5,000 local patients raised utility from 0.023 to 0.134 ± 0.007. Local recalibration corrected the predicted risks but not the alarms. Alarms more than 12 hours before onset appeared to mark sicker patients, not approaching sepsis.

**Conclusions.** Complete-record utility on this dataset overstates performance because of how the records end, and models transfer poorly without local data. We recommend horizon-restricted evaluation, several training seeds, and planned fine-tuning with a few thousand local admissions.

---

## 1. Introduction

Sepsis is life-threatening organ dysfunction caused by a dysregulated host response to infection [1]. Earlier treatment is associated with lower mortality [27], which has motivated many models that predict sepsis hours before clinical recognition from routinely collected vital signs and laboratory values. The PhysioNet/Computing in Cardiology Challenge 2019 [2] provided a widely used public benchmark: hourly data from ICU patients in two hospitals, a label that turns positive six hours before the clinical onset defined by Sepsis-3, and a *normalized utility* score that rewards timely alarms and penalizes late or false ones.

Two concerns recur in clinical machine learning. First, models can learn *shortcuts*: features that predict the label in a given dataset for reasons unrelated to the clinical mechanism [3, 4]. Second, models validated in one hospital often degrade in another [4, 5]. This work asks how strongly both affect early sepsis prediction on the PhysioNet 2019 data, and what can be done about them. Our contributions are:

1. **A shortcut and its cause.** Alarm-level SHAP analysis shows that models rely on the length of the record, and the data show why: septic records end shortly after onset, a truncation pattern that the challenge documentation does not describe.
2. **Its effect on reported scores,** measured by horizon-restricted and time-stratified evaluation for clinical rules, gradient boosting, sequence models and the method that won the challenge, which we re-implemented from its public code.
3. **What does and does not help in a new hospital.** Models that cannot learn the shortcut do not transfer better; fine-tuning with local data does, and we measure how much data it needs. Local recalibration repairs probabilities but not alarms.
4. **What the alarms mean:** who is alarmed, how early, and whether an early alarm announces approaching sepsis or marks a sicker patient.
5. **A model-free check** that flags this kind of shortcut in any hourly dataset and suggests an evaluation horizon, released with the code and tested on two further open ICU datasets.

### 1.1 Related work

On this benchmark, the challenge's top entries scored 0.40–0.43 on hidden test data from hospitals A and B but below zero on a third, unseen hospital [19], so poor transfer is well established. A challenge entry noted that non-septic patients almost all leave the ICU within 60 hours while septic patients stay longer, and attributed this to complications of sepsis [15]; recent work removes ICULOS from the inputs to avoid temporal leakage [16]. Neither explains where the difference comes from or measures its effect on reported scores. More generally, choosing prediction times relative to the outcome inflates performance [17], and sepsis models score very differently under continuous, fixed-horizon and peak-score evaluation, partly because cases and controls differ in length of stay [18]. Systematic reviews also report large heterogeneity in how sepsis models are evaluated [22]. Across international ICU databases, fine-tuning on 10% of a new site raised external AUROC from 0.761 to 0.807 [20], and collaborative learning helps data-scarce hospitals [21]; how many local patients are needed under the challenge's utility has not, to our knowledge, been measured.

## 2. Data and methods

### 2.1 Data

The challenge's public training data contain 40,336 ICU patients from hospital A (20,336; 8.8% septic) and hospital B (20,000; 5.7% septic), with 1,552,210 hourly records of 40 variables: 8 vital signs, 26 laboratory values and 6 demographic/admission fields [2]. `SepsisLabel` is 1 from six hours before the clinical sepsis time *t*<sub>sepsis</sub> onward. Only 1.8% of hours are positive, and 83–99% of laboratory values are missing in any given hour.

The data come from the ICUs of two hospital systems in the United States, released only as hospitals A and B; the challenge's third hospital is not public [2, 19]. All patients of the public training data were used, with no exclusions. The records carry no calendar dates (time is counted from ICU admission), so the period of data collection cannot be reported, and treatments are not recorded. The label was derived retrospectively by the organizers, who applied the Sepsis-3 criteria to the records [1, 2]: suspected infection, identified from blood cultures and antibiotics ordered within a set interval of each other, together with an acute rise of at least 2 points in the SOFA score; it involves no manual assessment that could be blinded. Table 1 describes the patients; the two hospitals differ in patient mix, ICU types and measurement practice (EtCO2, for example, is never recorded in hospital A).

**Table 1.** Patients by hospital. Medians (interquartile range) or percentages.

| | Hospital A | Hospital B | All |
|---|:---:|:---:|:---:|
| Patients | 20,336 | 20,000 | 40,336 |
| Septic patients | 1,790 (8.8%) | 1,142 (5.7%) | 2,932 (7.3%) |
| Age, years | 65 (52–76) | 62 (50–72) | 63 (51–74) |
| Male | 58.2% | 53.7% | 55.9% |
| ICU type: medical / surgical / not recorded | 26.3% / 26.9% / 46.8% | 34.6% / 34.9% / 30.5% | 30.4% / 30.9% / 38.7% |
| Hours recorded | 39 (25–47) | 38 (23–47) | 38 (24–47) |
| Hour of the first positive label (septic patients) | 28 (7–71) | 28 (3–73) | 28 (6–71) |
| Hourly records | 790,215 | 761,995 | 1,552,210 |
| Positive hours | 2.2% | 1.4% | 1.8% |
| Missing values per hour, vital signs (range over 8) | 7.7–100% | 12.1–92.4% | 9.9–96.3% |
| Missing values per hour, laboratory values (range over 26) | 85.8–99.9% | 77.8–99.8% | 82.9–99.8% |

### 2.2 Evaluation protocol

- **Splits.** Patients (not hours) were split 70/15/15 into training, validation and test sets, stratified by hospital and sepsis status: 28,235 / 6,050 / 6,051 patients, of whom 2,052 / 440 / 440 were septic.
- **External validation.** Models were also trained on hospital A only (A's training set, 14,235 patients, 1,253 septic; threshold on A's validation set, 3,050 and 268) and evaluated on A's held-out test patients (A → A; 3,051 and 269) and on all of hospital B (A → B; 20,000 and 1,142).
- **Metric.** The challenge's normalized utility [2], re-implemented in vectorized form and verified against a line-by-line port of the reference code. AUROC and AUPRC are reported as secondary metrics.
- **Thresholds** were always chosen on validation data, never on test data.
- **Uncertainty.** 95% confidence intervals from 1,000 patient-level bootstrap resamples, paired across models; key experiments were repeated with three random seeds (42, 7, 123), and the main LightGBM with ten (Section 3.9).
- **Multiple comparisons.** Differences are reported with unadjusted intervals. Afterwards, Holm's correction was applied to all 128 different comparisons, within each analysis and over all of them at once (Appendix A.6).
- **Sample size.** All available patients were used and no sample size was calculated in advance. The smallest test set (hospital A's, for A → A) contains 269 septic patients; the width of the bootstrap intervals shows the resulting precision.

### 2.3 Features and models

LightGBM [6] used 194 hourly features computed only from data available up to that hour: last observed values, measurement history (hours since last measurement, number and rate of measurements), six-hour trends of vital signs, changes between the last two laboratory results, and clinical scores (shock index, SIRS, qSOFA, a partial SOFA score and its 24-hour rise). Unit tests verify that truncating a record at hour *t* never changes the features at hour *t*, and that patients never influence each other.

Sequence models received 109 raw inputs per hour (last value, an observation mask and log time since last measurement for 34 variables, in the spirit of GRU-D [7], plus static fields). The GRU [8] used a 128-unit input embedding and two unidirectional layers; the Transformer [9] used a 64-dimensional embedding with learned positions, two encoder layers, four heads and a causal attention mask. Both were trained with weighted per-hour cross-entropy and early stopping on validation AUPRC; tests verify that future inputs and padding never change earlier outputs.

Missing values were not imputed for LightGBM: features carry each patient's last observed value forward and record the time since the last measurement and the number of measurements, and values that were never measured are left missing, which LightGBM handles natively. The sequence models used the same carry-forward, standardized inputs with training-set means and standard deviations (clipped at ±5) and set never-measured values to the mean, with masks marking what was observed. LightGBM was trained on the hourly label with binary log-loss and no class weighting (learning rate 0.05, 63 leaves, at least 200 hours per leaf, 70% of features and 80% of rows per tree, L2 penalty 1, up to 3,000 trees with early stopping on validation average precision); these settings were fixed in advance; a bounded search afterwards checked whether tuning would change the conclusions (Appendix A.5). The sequence models weighted septic hours five times. Every model outputs an hourly risk score (a probability for LightGBM); an alarm is raised when it exceeds a threshold chosen on validation data to maximize utility.

The clinical rules were built from the variables available in the data. SIRS counted heart rate > 90/min, temperature > 38 °C or < 36 °C, respiratory rate > 20/min or PaCO2 < 32 mmHg, and white cell count > 12 or < 4 × 10⁹/L (band forms are not recorded). qSOFA used its two components available here, respiratory rate ≥ 22/min and systolic blood pressure ≤ 100 mmHg, because mental status is not recorded. The partial SOFA score used the coagulation, liver, renal (creatinine only) and cardiovascular (mean arterial pressure < 70 mmHg) components, because PaO2, the Glasgow Coma Scale, urine output and vasopressor doses are not recorded. Scores were computed hourly from the last observed values, and the alarm cut-off (for example SIRS ≥ 2) was chosen on validation data like the models' thresholds. These are approximations of bedside screening, not the complete clinical tools.

### 2.4 Explanation, shortcut analysis and adaptation

- **SHAP.** Exact TreeSHAP values [10, 11] for LightGBM, computed for random test hours and for every alarm hour.
- **Horizon evaluation.** Every model was re-evaluated on each patient's first *H* ∈ {24, 36, 48, 60} hours, with the threshold re-tuned on the validation set's same horizon.
- **Time-stratified AUROC.** Discrimination was measured within 12-hour bands of ICU time, which neutralizes length of stay.
- **Challenge winner.** The winning entry [23] was re-implemented from its public code: 276 features (raw values including ICULOS, measurement counts divided by ICULOS, moments, log-signatures, short-window extremes) and a LightGBM regressor on the per-hour utility gain of an alarm, with the parameters of the submitted model. With the team's submitted model, our features reproduced their saved alarms for an example patient in 258 of 258 hours. Because that model had seen all public data, the pipeline was retrained on our splits with three seeds and evaluated like our models.
- **Record-length check.** A model-free check (`sepsisai.shortcut_check`) for any dataset with one labelled row per patient per time step. It measures how well the time step alone separates positive from negative rows (each row scored with its time step's label rate; AUROC), the share of positive patients among those still recorded at each step relative to the overall share (enrichment), and how many steps positive records continue after their first positive label (tail). Each measure is flagged at a fixed threshold (AUROC ≥ 0.65, enrichment ≥ 3×, 90th-percentile tail ≤ 12 steps), and the suggested evaluation horizon is the first step at which enrichment exceeds 2×. Synthetic datasets with and without such a pattern serve as tests.
- **Shortcut-free training.** Four LightGBM variants (complete vs. first-48-hour training data, with vs. without time features), three seeds each.
- **Hospital adaptation.** Hospital B was split into an adaptation pool and a 10,000-patient test set (368 patients septic within the first 48 hours) that was never used for adaptation. From the pool we drew 250–10,000 patients, five repeats per size. Strategies: no adaptation; threshold re-tuning only; fine-tuning (100 additional trees on the hospital-A model, learning rate 0.02, using 70% of the sample, threshold on the remaining 30%); a model trained on the hospital-B sample alone; and SIRS with a locally tuned threshold.
- **Calibration.** Expected/observed ratio (E/O), calibration-in-the-large, calibration slope (logistic regression of the label on the logit of the prediction), Brier score, expected calibration error over 20 equal-count bins, and reliability curves [12], with 200 patient-level bootstrap resamples. Hospital B's adaptation samples were also used for Platt scaling [13] and isotonic regression [14], keeping hospital A's probability threshold.
- **Subgroups.** Age (<45, 45–64, 65–79, ≥80), sex, ICU type (medical, surgical, not recorded) and, internally, hospital. Utility on complete records and AUROC on the first 48 hours with patient-level bootstrap CIs; gaps between the best and worst group were tested with independent bootstrap resamples.
- **Decision curves.** Net benefit [28] of acting on LightGBM's hourly probability, on every hour, on no hour and on SIRS ≥ 2, for risk thresholds 0.5–20%, on each patient's first 48 hours (internal test and hospital B), with 200 patient-level bootstrap resamples for the differences.
- **Additional analyses.** The definitions and full results of the analyses summarized in Sections 3.6–3.9 (ICU-unit thresholds, early alarms, tuning, multiple comparisons, training seeds and shorter training) are in Appendix A. For the early-alarm, timing, shorter-training and reverse-direction analyses, the plan and the main comparisons were recorded in the repository before the corresponding test patients were scored.

## 3. Results

### 3.1 Standard evaluation

![Utility of all models with 95% confidence intervals](../reports/figures/readme/results.png)

**Table 2.** Normalized utility on complete records (95% CI).

| Model | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|
| LightGBM (194 features) | **0.451** (0.414–0.489) | **0.422** (0.374–0.468) | 0.262 (0.237–0.290) |
| LightGBM, no time features | 0.419 (0.378–0.458) | 0.364 (0.319–0.414) | 0.240 (0.215–0.264) |
| Causal Transformer | 0.365 (0.324–0.401) | 0.380 (0.329–0.426) | 0.272 (0.245–0.299) |
| GRU | 0.369 (0.328–0.408) | 0.325 (0.269–0.373) | 0.164 (0.137–0.191) |
| Challenge winner, retrained [23] | 0.443 (0.403–0.478) | 0.435 (0.385–0.478) | **0.312** (0.288–0.337) |
| Logistic regression | 0.322 | 0.357 | 0.238 |
| SIRS | 0.083 | 0.053 | −0.014 |
| qSOFA (2 of 3 components) | 0.018 | 0.018 | −0.180 |

LightGBM was best on the same hospitals (internal AUROC 0.852). On hospital B, a single run suggested the Transformer generalized better (0.272 vs. 0.262), but the paired bootstrap difference was not distinguishable from zero (+0.010, CI −0.007 to +0.026), and the mean over three seeds was 0.268 for both. The Transformer was more stable across seeds (SD 0.005 vs. 0.013). Tables 2 and 3 show single models trained with seed 42, which was fixed in advance; on the internal test set this was a favorable seed for LightGBM, and the averages over ten seeds are given in Section 3.9.

### 3.2 A record-length shortcut

On the internal test set, "hours in ICU" was the single largest SHAP contribution for 40% of the full model's alarms, and admission-related features drove 45% of them. Removing time features cost only 0.033 utility, which had hidden this reliance.

![Share of septic patients among those still recorded](../reports/figures/readme/shortcut.png)

The cause lies in how records end. Septic patients' records end at most about three hours after *t*<sub>sepsis</sub> (exactly three hours for 64%, two hours for 27%), which is where the utility window closes. In contrast, 99.4% of non-septic stays are shorter than 60 hours. As a result, the share of septic patients among those still recorded rises from 7.3% overall to 83% at hour 72 (1,030 patients). A causal model cannot see when a record will end, so this is not leakage; but "still being in the ICU" carries information here that it would not carry in a real ICU. The length-of-stay difference itself was noted during the challenge and read as a clinical effect [15]. The organizers' documentation describes truncation only at ICU discharge and at two weeks [2, 19], and we found no description of septic records ending at the close of the utility window.

The model-free check finds this pattern without any model, in both hospitals and on all three measures: the ICU hour alone separates the hourly labels with AUROC 0.70, enrichment reaches 11.5×, and 90% of septic records stop within 9 hours of the first positive label (that is, about 3 hours after onset). Median stay, the usual sanity check, would have missed it (38 hours for septic and 39 for non-septic patients). The check suggests evaluating the first 49 hours, close to the 48 hours chosen here by inspection; on the first 48 hours the time-only AUROC falls to 0.57 and only the tail flag remains.

On two other open ICU datasets the check behaved as expected (Appendix A.1). It detected nothing in the PhysioNet/CinC 2012 data [24], where every record is cut at 48 hours by design, and nothing for death or decompensation [26] in the eICU demo [25]. With a Sepsis-3-style label, the eICU demo showed a weaker pattern (one of three flags; cross-fitted time-only AUROC 0.63), because septic patients stay longer. But their records continued for a median of 64 hours after the first positive label, against 9 hours in PhysioNet 2019. Longer stays of septic patients are a clinical effect; records that stop within hours of onset are not, so the strength of the shortcut in PhysioNet 2019 reflects how its records were prepared.

### 3.3 Impact of the shortcut

![Utility by evaluated horizon](../reports/figures/readme/truncation_horizon.png)

**Table 3.** Utility on each patient's first 48 hours (95% CI).

| Model | Internal test | A → B |
|---|:---:|:---:|
| LightGBM | 0.234 (0.174–0.288) | 0.012 (−0.017–0.042) |
| LightGBM, no time features | 0.212 (0.141–0.269) | 0.049 (0.020–0.076) |
| GRU | 0.162 (0.105–0.215) | −0.027 (−0.056–0.002) |
| Causal Transformer | 0.102 (0.049–0.147) | 0.024 (−0.006–0.051) |
| Challenge winner, retrained [23] | 0.224 (0.166–0.275) | **0.083** (0.054–0.110) |
| SIRS | 0.008 (−0.005–0.023) | 0.023 (0.014–0.035) |

Restricted to the first 48 hours, LightGBM's internal utility fell from 0.451 to 0.234. Part of the inflation comes from the evaluation population rather than the model: SIRS, which uses no time information, also rose from 0.008 (first 48 hours) to 0.083 (complete records), because after hour 60 almost any alarm falls on a septic patient. On hospital B, LightGBM was not distinguishable from SIRS in the first 48 hours (difference −0.012, CI −0.041 to +0.018); almost all of its 0.262 complete-record score came after hour 60 (0.047 within the first 60 hours).

The physiological signal itself was real. Within 12-hour ICU-time bands of the first 48 hours, LightGBM's AUROC was 0.79–0.84 on the internal test set, whereas a score that only knows the hour reached 0.48–0.56. The difficulty lies in the *timing* that utility rewards, especially for patients who become septic soon after admission.

**The challenge-winning method behaves the same way.** In the model the winning team submitted [23], ICULOS carried 30.4% of the total split gain, nine times the next feature. Retrained on our splits (Tables 2 and 3; values for seed 42), it matched our LightGBM on the same hospitals (difference on the internal first 48 hours −0.010, CI −0.042 to +0.021) and lost a similar share of its score when only the first 48 hours were evaluated: 0.443 → 0.224 internally and 0.312 → 0.085 on hospital B (means of three seeds). Hours in ICU was the largest SHAP reason for 57% of its alarms on complete records (our LightGBM: 40%). On hospital B's first 48 hours, however, it kept clearly more signal than our models (0.085 ± 0.003 over three seeds; +0.070 over our LightGBM, CI +0.050 to +0.091, and +0.059 over SIRS), mostly in the first 12 hours (AUROC 0.65 vs. 0.59). This is still far below its score on its own hospital (0.197) and below local fine-tuning (Section 3.5).

![The challenge winner by evaluated horizon](../reports/figures/challenge_winner.png)

### 3.4 Training without the shortcut

![Shortcut-free training](../reports/figures/readme/shortcut_free.png)

**Table 4.** Utility on the first 48 hours, mean ± SD over three seeds.

| Variant | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|
| Complete records, all features | 0.220 ± 0.012 | 0.172 ± 0.009 | 0.027 ± 0.024 |
| Complete records, no time features | 0.202 ± 0.014 | 0.149 ± 0.012 | 0.036 ± 0.016 |
| First 48 h only | 0.216 ± 0.016 | 0.149 ± 0.004 | 0.020 ± 0.010 |
| First 48 h only, no time features | 0.201 ± 0.005 | 0.149 ± 0.015 | 0.009 ± 0.010 |
| SIRS | 0.008 | 0.001 | 0.023 |

Training only on the first 48 hours removes the opportunity to learn the shortcut and cost almost nothing internally (0.216 vs. 0.220); it also reduced the SHAP share of time features from 9.1% to 6.7%. It did **not** improve transfer: on hospital B all variants stayed at the level of the clinical rule, with differences no larger than seed-to-seed variation.

Two single-seed results did not survive replication. With seed 42, the model without time features appeared significantly better than the full model on hospital B (+0.037, CI +0.022 to +0.053), and first-48-hour training appeared significantly better as well (+0.020, CI +0.003 to +0.036); averaged over three seeds, neither difference was consistent. The first survived even a correction over all comparisons (Appendix A.6), so a correction would not have caught it. Patient-level bootstrap intervals capture test-set variability but not training randomness.

### 3.5 Hospital adaptation

![Hospital adaptation](../reports/figures/readme/adaptation.png)

**Table 5.** Utility on hospital B's held-out test set (first 48 hours), mean ± SD over five repeats.

| Hospital-B patients used | 250 | 1,000 | 2,500 | 5,000 | 10,000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Septic patients in the sample (mean) | 10 | 37 | 94 | 190 | 375 |
| No adaptation | 0.023 | 0.023 | 0.023 | 0.023 | 0.023 |
| Threshold re-tuning only | 0.011 ± 0.015 | 0.014 ± 0.009 | 0.018 ± 0.011 | 0.022 ± 0.001 | 0.021 ± 0.000 |
| **Fine-tuning** | 0.025 ± 0.062 | 0.075 ± 0.041 | 0.068 ± 0.047 | **0.134 ± 0.007** | **0.173 ± 0.020** |
| Hospital-B model only | −0.017 ± 0.045 | 0.019 ± 0.053 | 0.053 ± 0.029 | 0.112 ± 0.018 | 0.139 ± 0.021 |
| SIRS, local threshold | 0.008 ± 0.009 | 0.008 ± 0.009 | 0.011 ± 0.008 | 0.015 ± 0.000 | 0.015 ± 0.000 |

Re-tuning only the threshold had no effect at any sample size; the hospital-A model's AUROC on hospital B (0.709) shows that the problem is ranking, not the operating point. Fine-tuning became consistent from 5,000 patients (about 190 septic) and reached 0.173 with 10,000, above the same model's score on its own hospital (0.149); in the first repeat the gain over no adaptation was +0.132 (CI +0.094 to +0.169). It outperformed a model trained on hospital-B data alone at every size (0.173 vs. 0.139 at 10,000; difference −0.047, CI −0.077 to −0.015; significant after correction within this analysis but not over all comparisons). Below about 2,500 patients the gain varied widely between repeats (SD 0.04–0.06), although AUROC already improved from 0.709 to 0.742 with 250 patients. The likely bottleneck is selecting a threshold from a handful of septic patients.

### 3.6 Calibration and subgroups

![Calibration curves](../reports/figures/readme/calibration.png)

**Table 6.** Calibration of the main LightGBM model on each patient's first 48 hours (95% CI).

| Test set | E/O | Calibration-in-the-large | Slope | AUROC |
|---|:---:|:---:|:---:|:---:|
| Internal test | 0.98 (0.88–1.12) | 0.02 (−0.11–0.14) | 1.05 (0.98–1.13) | 0.815 |
| A → A | 0.83 (0.72–1.00) | 0.19 (0.00–0.35) | 0.83 (0.73–0.93) | 0.773 |
| A → B | 0.72 (0.67–0.79) | 0.34 (0.25–0.41) | 0.66 (0.60–0.73) | 0.683 |

The model was well calibrated on the internal test set: hours with a predicted risk of about 5% had a positive-label rate of about 5%. On hospital B it underestimated risk by about 28% and its predictions were too extreme. The shortcut also affected calibration: on hospital B's complete records the same model *over*estimated risk (E/O 1.25, CI 1.13–1.39), so the direction of the error depended on which hours were evaluated. The first-48-hour model behaved similarly on the first 48 hours (E/O 0.74, slope 0.73 on B) and underestimated risk on complete records (E/O 0.55–0.73), as expected for a model that never saw the late, mostly-septic hours.

Recalibrating the hospital-A first-48-hour model with hospital-B patients (the same samples as Section 3.5) fixed its probabilities: with 5,000 patients, Platt scaling gave E/O 1.04 ± 0.06 and slope 1.02 ± 0.06, whereas 250 patients gave unstable results (E/O SD 0.40). Keeping hospital A's probability threshold, utility did not improve (0.021 ± 0.002 vs. 0.023 without adaptation; isotonic regression 0.012 ± 0.012). The threshold does not transfer because the model ranks hospital-B patients poorly, not because its probabilities are off.

No difference by age or sex was significant on the internal test set. On hospital B, patients in the medical ICU scored 0.178 against 0.312 for patients with no recorded ICU unit (difference 0.134, CI 0.069 to 0.199), at nearly identical AUROC (0.688 vs. 0.675). The gap came from false alarms: 46% against 20% of non-septic patients were alarmed. Retraining without the ICU-unit fields did not close it. Per-unit alarm thresholds that equalize the false-alarm rate, chosen on 1,000 or more local patients, reduced the spread in false alarms across units from 24 to 3 percentage points without lowering utility, but sepsis in the medical ICU was still caught in time less often (58% vs. 64% and 72%). Details are in Appendix A.2.

### 3.7 Alarm burden and early alarms

At the utility-optimal threshold on complete records, LightGBM alarmed 82% of septic patients within the ideal window (12 hours before to 3 hours after onset), but 30% of non-septic patients received at least one false alarm and 57% of septic patients received their first alarm more than 12 hours before onset. Averaging the risk over the last three hours reduced new alarms per patient-day by 29% (0.47 to 0.33) at essentially unchanged utility (0.450).

We then asked what the alarms more than 12 hours before onset mean (Appendix A.3). In the first 48 ICU hours, patients who later developed sepsis were in alarm 3.47 times as often as never-septic patients at the same ICU hour (CI 3.01–3.99), and 2.35 times in the new hospital (2.11–2.64). The ratio did not grow as onset approached (internal test: 3.6 at 12–24 hours before onset, 3.3 at more than 48 hours). The early alarms therefore appear to mark sicker patients rather than the coming event. The restriction to 48 hours was added after the planned comparison over all hours (1.56 and 1.09) turned out to be diluted by the shortcut. None of the alarm rules we tried changed this picture. A model trained only to tell the last 12 hours before onset from earlier hours reached a same-hour AUROC of just 0.60 (CI 0.56–0.64; new hospital 0.57), against 0.56 for a control that saw only admission data, so the records seem to hold little information about when sepsis will begin.

### 3.8 Decision curves

On each patient's first 48 hours, acting on the model's risk gave a higher net benefit than alarming on every hour or on none for risk thresholds of 0.5–7.5% on the internal test set, but only for 0.75–4% on hospital B (Appendix A.4). The model beat SIRS ≥ 2 at every threshold from 2% on in both test sets. Net benefit on retrospective data describes the trade-off between true and false alarms; it does not show that patients would benefit, which needs a prospective evaluation.

### 3.9 Robustness of the findings

- **Training seeds (Appendix A.7).** The main model's seed had the highest internal utility of ten: 0.451 against a mean of 0.439 ± 0.008 on complete records, and 0.234 against 0.215 ± 0.012 on the first 48 hours. On hospital B's first 48 hours it was among the weaker ones (0.012 against 0.036 ± 0.030, range −0.003 to 0.070). The averages summarize the method better, and both main findings hold for them: the score halves on the first 48 hours, and transfer is weak. An ensemble of the ten models was slightly better than the average single model.
- **Tuning (Appendix A.5).** A random search over 16 settings did not improve on the main model, and every setting showed the same halving and the same gap to hospital B. Retraining one unchanged setting lowered internal utility by 0.044, so differences of a few hundredths between single training runs should not be over-read.
- **Multiple comparisons (Appendix A.6).** Of 71 differences whose interval excluded zero, 46 remained significant after Holm's correction within their analysis and 40 after correction over all 128 comparisons. The main findings held under both.
- **Shorter training (Appendix A.8 and A.9).** On hospital B, longer training went with weaker transfer. Models shortened by the one-standard-error rule [29], chosen on hospital A alone, transferred better from A to B (0.073 vs. 0.036, mean of ten seeds), but the same rule failed from B to A (0.006 vs. 0.043). We do not recommend it. Transfer was weak in both directions.

## 4. Discussion

**Complete-record utility is optimistic on this dataset.** The record-length artifact rewards any signal correlated with time in the ICU, and even a time-agnostic rule benefits from the late, mostly-septic population. Comparisons on these data should therefore also report horizon-restricted utility and time-stratified discrimination. This is a benchmark-specific case of a known problem: when the time of prediction depends on the outcome, performance is overstated [17], and differences in length of stay between cases and controls distort evaluation [18]. The method that won the challenge relies on the same shortcut, so the challenge's hidden-test scores on hospitals A and B (0.43) include it as well. Aggregate ablations are not enough to detect such reliance: removing time features changed utility by only 0.03, while per-alarm explanations showed that 40% of alarms depended on it.

**Hospital shift is the larger problem, and it is not caused by the shortcut.** Models that could not learn the shortcut transferred no better. The two hospitals differ in patient mix and measurement practice (for example, EtCO2 is never recorded in hospital A), and the hospital-A model's ranking of hospital-B patients is weak. Re-tuning the threshold, the cheapest form of local calibration, cannot fix a ranking problem. The winning method's design (a regression on the per-hour utility gain, sampling-rate and moment features, path signatures) kept more early signal on hospital B than our models; which of these choices helps transfer remains to be tested. The challenge itself showed the same pattern on its hidden third hospital [19].

**Calibration and transfer are different problems.** A model can be well calibrated at home and miscalibrated in a new hospital, and the record-length artifact can even flip the direction of the error. Local recalibration is cheap (two parameters) and makes displayed risk percentages meaningful with roughly 1,000–5,000 local patients, but it leaves the ranking, and therefore alarm utility, unchanged. Subgroup results point the same way: the largest gap on hospital B was explained by ICU-type-dependent false alarms, which removing the unit fields did not resolve. Per-unit thresholds that equalize the false-alarm rate, chosen on about 1,000 local patients, balanced the alarm burden at no cost in utility; the remaining gap in timely detection needs model-side work.

**Local fine-tuning is effective but needs data.** Starting from the hospital-A model was better than training locally from scratch at every sample size, and a few thousand local admissions were enough to exceed the original hospital's performance. With fewer patients the result was unreliable, mainly because too few septic cases were available to choose an operating point. This agrees with multi-site work in which fine-tuning on a small share of a new site recovered much of the lost discrimination [20, 21]; our contribution is the sample-size curve under the challenge's own utility metric.

**An early alarm is not a countdown.** More than half of the septic patients received their first alarm over 12 hours before onset, which could be read as very early detection. Our comparison suggests otherwise: these alarms seem to fall on sicker patients, they do not become more frequent as onset approaches, and the recorded variables say little about when sepsis will begin. On these data, "high risk" is a defensible reading of an alarm, and "sepsis within hours" is not. Predicting the time of onset probably needs information that is not in this dataset, such as treatments, cultures or clinical notes.

**Methodological lessons.** Patient-level intervals from a single training seed produced two "significant" differences that did not replicate across seeds, and one of them would also have passed a strict correction for multiple comparisons. A remedy for weak transfer that looked convincing over ten seeds from A to B failed from B to A (Appendix A.8 and A.9). Neither a narrow interval nor a corrected p-value shows that a result carries over to another training run or another pair of hospitals. Reporting training-seed variability next to test-set uncertainty is cheap for gradient-boosted models and should be routine.

**Limitations.** Only two hospitals were available; the challenge's third, hidden hospital is not public, and adaptation was tested on a single new hospital. Labels come from a retrospective application of Sepsis-3 criteria. The clinical rules are partial (qSOFA without mental status, SOFA without its respiratory and neurological components), and treatments such as antibiotics, fluids or vasopressors are not recorded, so neither the models nor the rules can take care already given into account. The data contain no ethnicity or socioeconomic fields, so the fairness analysis was limited to age, sex and ICU type. The correction for multiple comparisons was added after the analyses, with families defined afterwards, and decision-curve intervals were read threshold by threshold without correction. Hyperparameters were tuned only in a bounded search of 16 settings with one training run each, fine-tuning settings were fixed, the early-alarm comparison on the first 48 hours was added after its planned version had been seen, and no prospective or clinical evaluation was performed. The models are for research only and must not be used for clinical decisions.

## 5. Conclusion

On the PhysioNet/CinC 2019 data, a strong gradient-boosted model clearly outperforms clinical rules, but standard complete-record evaluation overstates its performance because of how records were truncated, and it transfers poorly to an unseen hospital. The method that won the challenge shows the same reliance on record length. Removing the shortcut does not solve transfer; fine-tuning with a few thousand local ICU admissions does. Early alarms point to sicker patients, not to the time of onset. Horizon-restricted evaluation, time-stratified discrimination, alarm-level explanations, multi-seed reporting and an explicit plan for local adaptation should accompany models developed on this benchmark, and the released record-length check can be run on other hourly datasets before a model is trained on them.

## Code and data availability

All code, tests and reports are in the project repository (scripts `01`–`45`, run in order; the record-length check is `python -m sepsisai.shortcut_check`). The data are publicly available from PhysioNet under the Open Data Commons Open Database License [2].

## Ethics statement

This study used only the publicly available, de-identified PhysioNet/CinC 2019 Challenge data [2]. No new data were collected and no patients were contacted, so no ethics approval or informed consent was required.

## Protocol, registration and patient involvement

No study protocol was prepared in advance and the study was not registered; analysis decisions are recorded in the order they were made in the project log in the repository, and four later analyses (Appendix A.3, A.8 and A.9) had their plan recorded there before their test patients were scored. Patients and the public were not involved in the design, conduct or reporting of this study.

## Funding and competing interests

This work was carried out as an independent personal project and received no specific funding. The author declares no competing interests.

## References

1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*. 2016;315(8):801–810.
2. Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217.
3. Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. *Nature Machine Intelligence*. 2020;2:665–673.
4. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLOS Medicine*. 2018;15(11):e1002683.
5. Wong A, Otles E, Donnelly JP, et al. External Validation of a Widely Implemented Proprietary Sepsis Prediction Model in Hospitalized Patients. *JAMA Internal Medicine*. 2021;181(8):1065–1070.
6. Ke G, Meng Q, Finley T, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems* 30. 2017.
7. Che Z, Purushotham S, Cho K, Sontag D, Liu Y. Recurrent Neural Networks for Multivariate Time Series with Missing Values. *Scientific Reports*. 2018;8:6085.
8. Cho K, van Merriënboer B, Gulcehre C, et al. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *Proceedings of EMNLP*. 2014.
9. Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. *Advances in Neural Information Processing Systems* 30. 2017.
10. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems* 30. 2017.
11. Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. 2020;2:56–67.
12. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Medicine*. 2019;17:230.
13. Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers*. MIT Press; 1999.
14. Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of KDD*. 2002.
15. Singh J, Oshiro K, Krishnan R, Sato M, Ohkuma T, Kato N. Utilizing Informative Missingness for Early Prediction of Sepsis. *Computing in Cardiology* 2019;46. doi:10.22489/CinC.2019.280
16. Jin H, Lee H. Leakage-Aware Federated Learning for ICU Sepsis Early Warning: Fixed Alert-Rate Evaluation on PhysioNet/CinC 2019 and MIMIC-IV. *Applied Sciences*. 2026;16(6):2735. doi:10.3390/app16062735
17. Sherman E, Gurm H, Balis U, Owens S, Wiens J. Leveraging Clinical Time-Series Data for Prediction: A Cautionary Tale. *AMIA Annual Symposium Proceedings*. 2017;2017:1571–1580.
18. Do DK, Rockenschaub P, Boie SD, Kumpf O, Volk HD, Balzer F, von Dincklage F, Lichtner G. The Impact of Evaluation Strategy on Sepsis Prediction Model Performance Metrics in Intensive Care Data: Retrospective Cohort Study. *Journal of Medical Internet Research*. 2026;28:e72083. doi:10.2196/72083
19. Reyna MA, Clifford GD. Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. arXiv:2012.11013. 2020.
20. Moor M, Bennett N, Plečko D, Horn M, Rieck B, Meinshausen N, Bühlmann P, Borgwardt K. Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine*. 2023;62:102124. doi:10.1016/j.eclinm.2023.102124
21. Ding R, Rong F, Han X, Wang L. Cross-center Early Sepsis Recognition by Medical Knowledge Guided Collaborative Learning for Data-scarce Hospitals. *Proceedings of the ACM Web Conference (WWW '23)*. 2023. doi:10.1145/3543507.3583989
22. Moor M, Rieck B, Horn M, Jutzeler CR, Borgwardt K. Early Prediction of Sepsis in the ICU Using Machine Learning: A Systematic Review. *Frontiers in Medicine*. 2021;8:607952.
23. Morrill J, Kormilitzin A, Nevado-Holgado A, Swaminathan S, Howison S, Lyons T. The Signature-Based Model for Early Detection of Sepsis From Electronic Health Records in the Intensive Care Unit. *Computing in Cardiology*. 2019;46. doi:10.22489/CinC.2019.014
24. Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting in-hospital mortality of ICU patients: the PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*. 2012;39:245–248.
25. Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data*. 2018;5:180178.
26. Harutyunyan H, Khachatrian H, Kale DC, Ver Steeg G, Galstyan A. Multitask learning and benchmarking with clinical time series data. *Scientific Data*. 2019;6:96.
27. Seymour CW, Gesten F, Prescott HC, Friedrich ME, Iwashyna TJ, Phillips GS, et al. Time to Treatment and Mortality during Mandated Emergency Care for Sepsis. *New England Journal of Medicine*. 2017;376(23):2235–2244.
28. Vickers AJ, Elkin EB. Decision Curve Analysis: A Novel Method for Evaluating Prediction Models. *Medical Decision Making*. 2006;26(6):565–574.
29. Breiman L, Friedman JH, Olshen RA, Stone CJ. *Classification and Regression Trees*. Belmont, CA: Wadsworth; 1984.

## Appendix A. Additional analyses

### A.1 The record-length check on other ICU data

The check also behaves as expected on other open ICU data. On the PhysioNet/CinC 2012 challenge data [24] (4,000 patients, every record cut at 48 hours by design, in-hospital death) it detects nothing: enrichment stays at 1.0× and time carries no signal. On the eICU Collaborative Research Database demo [25] (2,507 ICU stays from many US hospitals, whole stays ending at discharge or death), checked for 24-hour decompensation [26] and ICU mortality, it also detects nothing: stays that end in death are somewhat longer (median 40 vs. 36 hours), but enrichment reaches only 2.4× after about 200 hours and, out of sample, time does not separate the labels (cross-fitted time-only AUROC 0.45 and 0.57, against 0.70 on PhysioNet 2019). With a Sepsis-3-style label built the same way as the PhysioNet 2019 label (first systemic antibiotic order as suspected infection, because the demo has almost no culture data, and a partial SOFA rise of at least 2 points; 109 of 2,507 stays septic), septic eICU stays are clearly longer (median 66 vs. 35 hours), so record length does carry some sepsis signal in real ICUs: the check gives *possible* (one flag; enrichment 3.3× after 168 hours, cross-fitted time-only AUROC 0.63). But septic eICU records continue for a median of 64 hours after the first positive label, against 9 hours in PhysioNet 2019, and the enrichment is a third as large. Longer stays of septic patients are a clinical effect; records that stop within hours of onset are not, so the strength of the shortcut in PhysioNet 2019 reflects how its records were prepared. The eICU label is an approximation on a small sample and supports, rather than proves, this reading.

### A.2 Subgroups, ICU-unit fields and per-unit thresholds

![Subgroup performance](../reports/figures/readme/subgroups.png)

Across subgroups of the main model, no difference by age or sex was significant on the internal test set; the lowest group was age 80 and over (0.371 vs. 0.485 for ages 65–79; difference 0.114, CI −0.002 to 0.230). On hospital B, patients in the medical ICU scored 0.178 versus 0.312 for patients with no recorded ICU unit (difference 0.134, CI 0.069 to 0.199), at nearly identical AUROC (0.688 vs. 0.675). The gap came from false alarms (46% vs. 20% of non-septic patients alarmed). The unit fields are model inputs and are missing for about half of hospital A's patients; one explanation is that the model learned "unit not recorded" as a sign of low risk, which we test below. Younger patients on hospital B had lower AUROC (0.648 under 45 vs. 0.723 for 80 and over; difference 0.074, CI 0.010 to 0.143), but this did not survive correction for multiple comparisons (Appendix A.6); the ICU-unit difference did.

To test whether the ICU-unit gap was caused by the unit fields themselves, we retrained LightGBM without `Unit1` and `Unit2` (192 features, three seeds, both setups). Overall utility was unchanged within seed variation (internal 0.440 vs. 0.439; hospital B 0.268 vs. 0.255, means of three seeds). With seed 42, medical-ICU utility on hospital B improved significantly (+0.037, CI +0.018 to +0.057), but this did not replicate across seeds (0.178 → 0.174, 0.178 → 0.215, 0.224 → 0.216). False alarms moved between units (medical ICU 42% → 32%, surgical ICU 36% → 48% of non-septic patients), within-unit AUROC was unchanged, and the gap between patients with no recorded unit and medical-ICU patients narrowed only from 0.115 to 0.093. The unit fields are therefore not the main cause; a single threshold for all ICU types is a more likely one.

We then kept the model fixed and changed only the alarm threshold, comparing three rules on the held-out half of hospital B (10,000 patients): one threshold, per-unit thresholds that maximize utility, and per-unit thresholds that give every unit the same false-alarm rate as the single threshold has overall. Thresholds were chosen on hospital A or on 1,000–10,000 patients from hospital B's adaptation pool (Section 3.5), with three seeds. Utility-maximizing per-unit thresholds did not help (difference −0.001, CI −0.004 to +0.002, with seed 42) and were harmful with 1,000 local patients (0.257 vs. 0.270). Equal-false-alarm thresholds chosen on local data reduced the spread in false alarms across units from 24 to 3 percentage points, left the overall false-alarm rate and timely detection unchanged, and did not lower utility (0.277 vs. 0.286, higher in all three seeds; the seed-42 difference of +0.013, CI +0.003 to +0.022, was not significant after correction, Appendix A.6); 1,000 local patients were enough. The same rule tuned on hospital A doubled false alarms in hospital B's surgical ICU (69%). The utility gap between units remained, because medical-ICU sepsis was caught in time less often at the same false-alarm rate (58% vs. 64% and 72%).

### A.3 Alarms long before onset

We then asked what the alarms more than 12 hours before onset are, comparing patients who later developed sepsis with never-septic patients at the same hour in the ICU. Over all hours, the comparison we had planned, they were in alarm 1.56 times as often in the internal test set (CI 1.38–1.78) and 1.09 times in the new hospital (1.07–1.13). These ratios were diluted by the shortcut: from hour 60 on the model alarmed in 95% and 81% of the hours of the two groups. On the first 48 ICU hours, an analysis added after seeing this, the ratios were 3.47 (3.01–3.99) and 2.35 (2.11–2.64). They did not grow as onset approached (internal test: 3.6 at 12–24 hours before onset, 3.3 at more than 48 hours), so the early alarms appear to mark sicker patients rather than the coming event. A pre-specified rule that waits for a rise over the patient's own average risk did not give fewer too-early first alarms than a higher threshold that was allowed to miss as many patients (+1.8 points, CI 0.7 to 3.2, adjusted p = 0.13), and no other rule changed the picture. A small pre-specified trial then asked whether the records contain a timing signal at all: a model trained only on patients who develop sepsis, to tell the last 12 hours before onset from earlier hours, reached an AUROC of 0.60 at the same ICU hour (CI 0.56–0.64; new hospital 0.57, 0.54–0.60), against 0.56 for a control that saw only admission data. Using it in the alarm did not reduce too-early first alarms, so although our pre-set criterion for training a full time-to-onset model (0.60) was narrowly met, we did not pursue it.

### A.4 Decision curves

![Decision curves](../reports/figures/decision_curve.png)

On each patient's first 48 hours, acting on the model's risk gave a higher net benefit than raising an alarm on every hour or on none, with the 95% interval of the difference above zero for risk thresholds of 0.5–7.5% on the internal test set (at 2%: 3.8 true alarm-hours per 1,000 hours net of weighted false alarms, CI of the advantage 2.8–4.8) but only 0.75–4% on hospital B (at 2%: 0.8, CI 0.5–1.1). SIRS ≥ 2 had positive net benefit only up to a threshold of about 2%, that is, only if 49 false alarm-hours were acceptable for each true one; beyond that it was worse than raising no alarm. The model beat SIRS at every threshold from 2% on in both test sets, while at 1% on hospital B the two were indistinguishable. On these retrospective data the model therefore has a higher net benefit than the default strategies at home, but on a new hospital, where its probabilities are also too low (Section 3.6), only within a narrow range of thresholds.

### A.5 Hyperparameter tuning

A random search over 16 LightGBM settings (leaves, minimum leaf size, feature and row fractions, L2 penalty; learning rate fixed), judged on internal validation average precision, ranked the setting fixed in advance 11th (0.136 vs. 0.145 for the best, a more regularized setting). Under the same training conditions the tuned setting scored slightly higher on the internal test set (first 48 hours: +0.024, CI 0.000–0.048; not significant after correction, Appendix A.6). But retraining the fixed setting alone, with histogram bins built from a different random sample of rows, made early stopping halt at 48 instead of 120 trees and lowered utility by 0.044 (CI 0.020–0.069), so the tuned model was not better than the main model. On hospital B's first 48 hours the settings made no difference (+0.001, CI −0.011 to +0.013), while the training run did (0.051 for both retrained models vs. 0.012 for the main model; SIRS 0.023). Every setting showed the halving on the first 48 hours and the gap to hospital B, so the conclusions do not depend on the untuned settings; differences of a few hundredths in utility between single training runs should not be over-read.

### A.6 Correction for multiple comparisons

We collected all 128 different utility and AUROC differences behind this paper and applied Holm's correction, within each of the nine analyses and, as the strictest reading, over all of them. The p-values came from the bootstrap intervals by a normal approximation; for best-minus-worst subgroup gaps they were first multiplied by the number of group pairs. The nine families were defined after the results were known. Of 71 differences whose interval excluded zero, 46 remained significant within their analysis and 40 over all comparisons. The main findings held under both: LightGBM over SIRS on the internal first 48 hours, fine-tuning with 10,000 local patients over no adaptation, the challenge winner over LightGBM on hospital B's first 48 hours (all adjusted p < 0.001), and the ICU-unit gap on hospital B (0.002 within its analysis, 0.014 overall). Three smaller ones did not: the utility gain from equal-false-alarm thresholds, the age difference in AUROC on hospital B and the gain from tuning. Two differences survived even the strictest correction but were not consistent across training seeds (Section 3.4 and Appendix A.2), so the correction complements repeated training and does not replace it.

### A.7 Training seeds and an ensemble

We trained the main LightGBM with ten seeds fixed in advance and averaged their predictions. The main model (seed 42) turned out to have the highest internal utility of the ten: 0.451 against a mean of 0.439 ± 0.008 on complete records, and 0.234 against 0.215 ± 0.012 on the first 48 hours. On hospital B's first 48 hours it was among the weaker ones (0.012 against 0.036 ± 0.030, range −0.003 to 0.070). The ensemble beat the average single model on the first 48 hours, internally (+0.019, CI 0.008–0.031) and on hospital B (+0.018, CI 0.010–0.027); on hospital A's own test patients the gain was not measurable. On hospital B the ensemble was slightly better than SIRS (0.054 vs. 0.023; +0.030, CI 0.008–0.051; Holm-adjusted p = 0.039 within this analysis, not significant if corrected together with the comparisons of Appendix A.6).

On hospital B the spread between seeds followed the number of trees at which early stopping halted (69–284; rank correlation with utility −0.94). Cutting the same models at fixed lengths supports this reading: at 50 trees all ten scored 0.077–0.093 on hospital B's first 48 hours, and the five models long enough fell to 0.008–0.024 at 200 trees, while utility on hospital A changed little (0.173 vs. 0.162). Later trees probably fit details of hospital A that do not carry over, which validation data from the same hospital barely show. This was explored after seeing hospital B's results; 50 trees is an explanation, not a tuned setting.

### A.8 Shorter models chosen without the new hospital

We then asked whether hospital A's own data could have pointed to shorter models. For each of the ten seeds we applied the one-standard-error rule [29]: the fewest trees whose validation average precision lies within one standard error (patient-level bootstrap) of the best. The rule and the range of lengths it chose were recorded in the repository's history before the test sets were scored. The rule kept 10–30 trees. On hospital B's first 48 hours utility rose from 0.036 ± 0.030 to 0.073 ± 0.009 (+0.037, CI 0.024–0.050; nine of ten seeds improved, all scored above SIRS). It cost performance at home: internal utility on the first 48 hours fell from 0.215 to 0.169 (−0.047, CI −0.063 to −0.031); on hospital A alone the loss was smaller and not significant (−0.018, CI −0.046 to +0.009). The result remained well below fine-tuning with 5,000 local patients (0.134). The rule did not use hospital B, but the idea came from Appendix A.7, which did, so it needed a test elsewhere.

### A.9 The reverse direction

We repeated the experiment from hospital B to hospital A: ten models trained on hospital B, the unchanged rule applied to its validation patients, and all of hospital A as the new hospital. No model trained on hospital B had been scored there before, and the main comparison (the rule minus early stopping, average of ten seeds, first 48 hours) was recorded in the repository before training. The rule failed. Utility on hospital A's first 48 hours fell from 0.043 ± 0.015 to 0.006 ± 0.032 (−0.037, CI −0.045 to −0.028; eight of ten seeds got worse), a change as large as the gain in the other direction. Early stopping had already kept fewer trees on hospital B (35–108), and there the number of trees was unrelated to utility on hospital A (rank correlation 0.02 vs. −0.94), so the rule may have cut models that had nothing to spare. We therefore do not recommend shorter training as a remedy. Weak transfer itself held in both directions: on the first 48 hours, models trained on hospital B scored 0.272 at home and 0.043 on hospital A, and models trained on hospital A 0.171 at home and 0.036 on hospital B.
