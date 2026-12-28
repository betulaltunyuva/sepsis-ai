# SepsisAI: Project Log and Roadmap

> **Last updated:** 28 December 2026
> **Status:** The 8-week plan is complete. After it, stage 9 measured the impact of the record-length shortcut, stage 10 tried training that cannot use the shortcut (it did not fix transfer), stage 11 adapted the model to a new hospital (fine-tuning with ~5,000 local patients works), stage 12 analyzed calibration and subgroups, stage 13 trained without the ICU unit fields and stage 14 chose per-unit alarm thresholds. Repository: https://github.com/betulaltunyuva/sepsis-ai.

This document keeps in one place what has been done so far, which decisions were taken and why, the problems met along the way and the next steps for improving the project. It is the first file to read when coming back to the project after a break.

---

## Contents

1. [The project at a glance](#1-the-project-at-a-glance)
2. [Work by week and stage](#2-work-by-week-and-stage)
3. [Key decisions and why](#3-key-decisions-and-why)
4. [Problems met and how they were solved](#4-problems-met-and-how-they-were-solved)
5. [Technical setup](#5-technical-setup)
6. [Known limitations](#6-known-limitations)
7. [Future work](#7-future-work)
8. [Study guide](#8-study-guide)
9. [Commit history](#9-commit-history)

---

## 1. The project at a glance

**Question:** Can we predict that an ICU patient will develop sepsis, hours before the clinical diagnosis, from routine measurements alone?

**Data:** PhysioNet / Computing in Cardiology Challenge 2019. Two hospitals (A and B), 40,336 ICU patients, 1,552,210 hourly records, 40 variables per hour.

**What the project produced:**
- A 45-step analysis pipeline that runs in order and reproduces the same results (`scripts/01` to `scripts/45`; steps 16, 23 and 24 make the README figures, step 25 makes the dashboard's demo bundle)
- A **demo mode** for the dashboard: without the full data and models it runs on a 57-patient bundle in `demo/` (0.5 MB); live on Streamlit Community Cloud at https://sepsisai-demo.streamlit.app (`app/requirements.txt`)
- 6 models: clinical rules, logistic regression, two LightGBM models, GRU, causal Transformer
- 25 reports (`reports/`) and a paper in English and Turkish with print-ready PDFs and a TRIPOD+AI checklist (`paper/`)
- An interactive four-tab ICU dashboard (`app/panel.py`)
- 120 automated tests (`tests/`, about 95% of the package code), run with code checks on every push
- One command that runs all steps in dependency order (`python -m sepsisai.pipeline`)
- A reusable, model-free record-length shortcut check (`python -m sepsisai.shortcut_check`), tested on two more open ICU datasets

**Main results** (normalized utility; 1 = perfect, 0 = never alarming; 95% confidence interval in brackets):

| Model | Internal test | A → A | A → B |
|---|---|---|---|
| **LightGBM** | **0.451** [0.414, 0.489] | **0.422** [0.374, 0.468] | 0.262 [0.237, 0.290] |
| LightGBM (no time features) | 0.419 [0.378, 0.458] | 0.364 [0.319, 0.414] | 0.240 [0.215, 0.264] |
| Causal Transformer | 0.365 [0.324, 0.401] | 0.380 [0.329, 0.426] | 0.272 [0.245, 0.299] |
| GRU | 0.369 [0.328, 0.408] | 0.325 [0.269, 0.373] | 0.164 [0.137, 0.191] |
| Logistic regression | 0.322 | 0.357 | 0.238 |
| SIRS (clinical rule) | 0.083 | 0.053 | -0.014 |

**Findings in short:**
1. LightGBM is far better than the clinical rules (0.45 vs. 0.08).
2. The model struggles clearly when moved to another hospital (0.42 on A, 0.26 on B).
3. On B the Transformer cannot be told apart from LightGBM, but it loses less when the hospital changes and is more stable across seeds.
4. The dataset has a shortcut: septic patients' records end ~3 hours after sepsis onset, which is why the model leans on "hours in ICU".
5. A "3-hour average" alarm rule cuts new alarms by ~30% while keeping the score.
6. In the first 48 hours, where the shortcut cannot act, scores halve (0.451 → 0.234), and on the unseen hospital models fall to the level of the clinical rule. At a fixed ICU hour, though, discrimination is real (AUROC 0.79–0.84).
7. Training so that the shortcut cannot be learned (first-48-hour training) costs almost nothing on the same hospital, but does not fix transfer to another hospital.
8. Fine-tuning with the new hospital's data does fix transfer: 0.023 → 0.134 with 5,000 patients from B, 0.173 with 10,000. Re-tuning only the threshold is not enough.
9. The model is well calibrated on its own hospital (E/O 0.98) but not on B (0.72). Local recalibration fixes the numbers but not the alarms. No significant differences by age or sex; on B the alarm burden varies with ICU type.
10. Removing the unit fields from the model costs nothing but does not close this gap; false alarms just move between units. The real problem appears to be the single threshold.
11. In a new hospital, choosing thresholds that give each unit the same false-alarm rate on ~1,000 local patients balances the alarm burden (spread 24 → 3 points) without lowering utility.

---

## 2. Work by week and stage

### Week 1: Getting to know the data · `6dadbe0`

**Goal:** Download the data, merge it into one table and understand it.

**Done:**
- `scripts/01_download_data.py`: downloads the 40,336 separate patient files from PhysioNet and resumes where it stopped if interrupted.
- `scripts/02_build_parquet.py`: merges them into one Parquet table (`data/processed/sepsis.parquet`, 16.5 MB).
- `scripts/03_eda.py`: exploratory analysis → [reports/01_exploratory_analysis.md](reports/01_exploratory_analysis.md)

**Findings:**
- 7.3% of patients are septic (8.8% on A, 5.7% on B).
- Positive-label hours are only **1.8%** of all hours, a severe class imbalance.
- Median sepsis onset is at hour 34 of the stay; for 14.5% of septic patients sepsis starts within the first 6 hours.
- 83–99% of laboratory values are missing; lactate is missing in 97% of hours.

### Week 2: A sound evaluation setup · `9faf1ea`

**Goal:** Build the setup that measures models fairly and correctly, before building any model.

**Done:**
- `src/sepsisai/metrics.py`: the challenge's official utility score. `tests/test_metrics.py` checks that it gives exactly the same result as the official code.
- `scripts/04_make_splits.py`: patient-level split, 70% / 15% / 15% (28,235 / 6,050 / 6,051 patients), keeping the sepsis rate and hospital balance. The splits are kept in Git as `splits/patient_splits.csv`.
- **External validation setup:** train on hospital A, test on hospital B.
- `scripts/05_baselines.py`: reference scores from clinical rules → [reports/02_evaluation.md](reports/02_evaluation.md)

**Findings:**
- The best clinical rule is SIRS: utility 0.083, AUROC 0.64.
- When the threshold chosen on A is moved to B, SIRS alarms in 26% of hours and the score turns negative. Thresholds do not transfer between hospitals.

### Week 3: Feature engineering · `11850b2`

**Goal:** Turn the raw measurements into 194 features the model can use.

**Done:**
- `src/sepsisai/features.py`: features in six groups.
  - Last value
  - Measurement history: hours since last measurement, number of measurements, measurement rate
  - Vital-sign trends: 6-hour mean, std, min, max, difference; deviation from the patient's own mean
  - Laboratory differences
  - Clinical scores: shock index, SIRS, qSOFA, SOFA-lite, 24-hour SOFA rise
  - Admission information
- `tests/test_features.py`: checks that no feature takes information from the future or from other patients.
- `scripts/07_feature_signal.py`: how much signal does each feature carry on its own? → [reports/03_features.md](reports/03_features.md)

**Findings:**
- Measurement counts looked strongest. But "which hour of the stay" alone gives an AUROC of 0.638, so most of that signal comes from length of stay.
- Per-hour measurement rates that stay truly strong: **FiO2, pH, PaCO2, lactate**, the tests tied to blood gases, respiratory support and suspected sepsis.

### Week 4: First models · `22d8e39`

**Goal:** Train logistic regression and LightGBM and compare them with the clinical rules.

**Done:**
- The utility score was vectorized: **31× faster** (191 s → 6 s).
- `scripts/08_train_models.py`: models trained in three setups: internal test, A→A, A→B. A LightGBM "without time features" (ICULOS and measurement counts removed) was trained as well.
- `scripts/09_report_models.py` → [reports/04_models.md](reports/04_models.md)
- First version of the dashboard (`app/panel.py`).

**Findings:**
- LightGBM reached 0.451 utility and 0.852 AUROC on the internal test set.
- The same A model scored 0.422 on A and 0.262 on B. The drop is caused by the hospital difference, not by the amount of data.
- EtCO2 is never measured in hospital A, only in B. The hospitals have different measurement habits.

### Week 5: Deep learning · `960eb33`

**Goal:** Try models that learn from raw hourly sequences without hand-made features.

**Done:**
- `src/sepsisai/sequences.py`: 109 inputs per hour: value, a "measured this hour?" mask and time since the last measurement (the GRU-D idea).
- `src/sepsisai/deep.py`: causal GRU and Transformer. `tests/test_deep.py` checks that they cannot see the future.
- `scripts/10_train_deep.py`, `scripts/11_report_deep.py` → [reports/05_deep_learning.md](reports/05_deep_learning.md)

**Findings:**
- On the same hospitals LightGBM leads; hand-made features are still very valuable.
- On B, with a single seed, the Transformer scored 0.272 and LightGBM 0.262. This difference was tested in week 8 and **could not be told apart**.
- Combining LightGBM and the GRU did not help.

### Week 6: Explainability and alarm burden · `7e4b4b4`

**Goal:** Why does the model alarm? How can the alarm burden be balanced?

**Done:**
- `scripts/12_explain_shap.py`: exact TreeSHAP values for LightGBM → [reports/06_explainability.md](reports/06_explainability.md)
- `scripts/13_alarm_policy.py`: alarm policies and operating points → [reports/07_alarm_burden.md](reports/07_alarm_burden.md)
- A "why did the model give this risk?" section and model selection were added to the dashboard.

**Findings:**
- **A dataset-specific shortcut:** septic patients' records end at most ~3 hours after sepsis onset (exactly 3 hours for 64%, 2 hours for 27%). As a result, **82.5% of patients still recorded at hour 72 are septic**. For 40% of the full model's alarms the top reason is "hours in ICU".
- In the model without time features the reasons are clinically meaningful: when FiO2 and lactate were measured, fever, SIRS.
- The "3-hour average" rule lowers new alarms from 0.47 to 0.33 per patient-day (29% fewer); utility goes from 0.451 to 0.450, almost unchanged.
- Capping false alarms at 10% lowers the share of patients caught in time from 82% to 56%.
- For 57% of septic patients the first alarm comes more than 12 hours early, and no simple rule fixes that.

### Week 7: Polishing the dashboard · `a84b985`

**Done:**
- Three tabs: Patient timeline, Model comparison, About.
- Alarm policy choice: raw score or 3-hour average.
- A warning that names the script to run when a file is missing.
- `tests/test_panel.py`: smoke tests that actually run the dashboard.
- Fixed a mismatch between the dashboard's and the report's definition of "caught in time".

### Week 8: Robustness of the results · `c53b707`

**Goal:** Answer the question "are these differences real or luck?".

**Done:**
- `src/sepsisai/stats.py`: patient-level, paired bootstrap (1,000 resamples) for 95% confidence intervals.
- `scripts/14_robustness.py`: the LightGBM and Transformer trained on A were retrained with three seeds (42, 7, 123).
- `scripts/15_final_report.py` → [reports/08_results.md](reports/08_results.md)
- README prepared for GitHub.

**Findings:**
- Transformer − LightGBM (on B): +0.010 [-0.007, +0.026], **not distinguishable**. Seed means are 0.268 for both.
- Loss when the hospital changes: LightGBM 0.159, Transformer 0.107. The difference, +0.052 [+0.012, +0.091], is significant, but it comes from the Transformer starting lower on A.
- Seed-to-seed variation (B): LightGBM std 0.013 (0.258–0.283), Transformer std 0.005.
- Contribution of time features (internal test): +0.033 [+0.009, +0.057], significant, but partly caused by record truncation.

### After that: GitHub and the READMEs (6 November 2026)

- The project was uploaded to GitHub.
- `README.md` is detailed and in English (a Turkish copy existed until the public release). At the top: a banner (`assets/banner.svg`), an animated patient demo (`assets/demo.gif`, `scripts/23_readme_demo.py`) and "the story in four charts" cards (`scripts/24_readme_story.py`); stage details are in collapsible sections. `scripts/16_readme_figures.py` draws the detailed figures in both languages.

### Stage 9: Measuring the impact of the shortcut (28 November 2026)

**Goal:** Measure how much the record-length shortcut found in week 6 inflates the scores.

**Done:**
- `scripts/17_truncation_robust.py`: two new evaluations without retraining:
  - **Time horizon:** only each patient's first *H* hours were evaluated (24, 36, 48, 60 h and the full record); the threshold was re-chosen on the validation set at each horizon.
  - **Hour-stratified AUROC:** discrimination among hours from the same ICU-time band.
  - Paired bootstrap at the 48-hour horizon.
- `scripts/18_report_truncation.py` → [reports/09_shortcut_impact.md](reports/09_shortcut_impact.md) (also draws the horizon and stratified-AUROC figures)

**Findings:**
- **Complete-record scores are optimistic:** in the first 48 hours LightGBM drops 0.451 → 0.234 (internal test). Part of this comes from the test population itself: even SIRS, which knows nothing about time, goes 0.008 → 0.083 on complete records, because after hour 60 almost only septic patients are left in the records.
- **The signal is real:** at a fixed hour, LightGBM's AUROC in the first 48 hours is 0.79–0.84, "hour only" 0.48–0.56.
- **On the unseen hospital the honest score is at the level of the clinical rule:** in B's first 48 hours LightGBM scores 0.012 and SIRS 0.023, a difference that cannot be told apart. Almost all of the 0.262 on B comes after hour 60.
- With a single seed (42), the LightGBM without time features looked significantly better than the full model in B's first 48 hours (+0.037 [+0.022, +0.053]). **Stage 10 showed that this was not consistent across three seeds.**

### Stage 10: Training that cannot use the shortcut (28 November 2026)

**Goal:** Do models that cannot learn the shortcut transfer better to hospital B?

**Done:**
- `scripts/19_shortcut_free_training.py`: four LightGBM variants × 3 seeds (42, 7, 123) × 2 setups:
  - Complete records, all features (the existing model)
  - Complete records, no time features
  - **Trained on the first 48 h** (new): trained only on each patient's first 48 hours; early stopping also on the validation set's first 48 hours
  - **Trained on the first 48 h, no time features** (new)
- Evaluation as in stage 9 (horizons, threshold re-chosen at each horizon), plus bootstrap for seed 42 and the SHAP share of time features.
- `scripts/20_report_shortcut_free.py` → [reports/10_shortcut_free_training.md](reports/10_shortcut_free_training.md)
- The seed-42 models are saved as `models/lgbm_h48*_{internal,external}.txt`.

**Findings (negative but important):**
- **Shortcut-free training does not fix transfer to B:** in B's first 48 hours the seed means of the four variants are 0.009–0.036; SIRS is 0.023. The differences are as small as seed-to-seed variation. The difficulty on B is most likely the difference between hospitals (patient mix, measurement habits), not the shortcut.
- **Almost free on the same hospital:** the model trained on the first 48 hours equals the existing model on the internal test (0.216 vs. 0.220) and is ~0.02 lower on A → A.
- **It leans less on time:** the SHAP share of time features drops 9.1% → 6.7%, and "hours in ICU" leaves the top five. A more defensible candidate for real use.
- **Lesson:** single-seed bootstrap intervals do not measure training randomness. Both stage 9's "the model without time features is better on B" and "first-48-hour training is better on B" (seed 42: +0.020 [+0.003, +0.036]) were not consistent across three seeds.
- Next direction: **hospital adaptation** (tuning the threshold or the model with a small amount of B's data).

### Stage 11: Hospital adaptation (29 November 2026)

**Goal:** How much does the model trained on A improve with a small amount of B's data, and how many patients are enough?

**Done:**
- B's 20,000 patients were split in two, keeping the sepsis rate: an adaptation pool (10,000) and a B test set that is never touched (10,000). The split is in `splits/hospital_b_adaptation.csv`.
- Samples of 250, 500, 1,000, 2,500, 5,000 and 10,000 patients from the pool; 5 repeats per size.
- Starting model: stage 10's "trained on the first 48 h" LightGBM. Everything is on the first 48 hours.
- Strategies: no adaptation, threshold only, **fine-tuning** (100 new trees on the A model with 70% of the B sample), B-only model, SIRS.
- `scripts/21_hospital_adaptation.py` and `scripts/22_report_adaptation.py` → [reports/11_hospital_adaptation.md](reports/11_hospital_adaptation.md)

**Findings (positive):**
- **Re-tuning only the threshold does not help** (0.011–0.022; 0.023 without adaptation). The problem is ranking: the A model's AUROC on B is 0.709.
- **Fine-tuning is strong with enough data:** 0.134 ± 0.007 with 5,000 B patients, 0.173 ± 0.020 with 10,000. That is higher than the model's score on its own hospital (A → A, 0.149).
- **Below ~2,500 patients it is down to luck** (std 0.04–0.06), although AUROC rises from 0.709 to 0.742 even with 250 patients; the likely bottleneck is choosing a threshold from few septic patients.
- **A's knowledge helps:** fine-tuning beats a B-only model trained from scratch at every size (0.173 vs. 0.139 at 10,000).
- **Practical takeaway:** for a new hospital, fine-tune with ~5,000 local ICU patients (~190 septic).

### Stage 12: Calibration and subgroups (4 December 2026)

**Goal:** When the model says "5% risk", is it really 5% (calibration)? And does the model work equally well across age, sex and ICU type (subgroups)?

**Done:**
- `src/sepsisai/calibration.py`: E/O, calibration-in-the-large, calibration slope, Brier score, ECE, reliability curve, patient-level bootstrap, Platt and isotonic recalibration (7 tests: `tests/test_calibration.py`).
- Calibration of the main LightGBM and the "first 48 h" LightGBM on internal test / A → A / A → B, on the first 48 hours and on complete records.
- Recalibration on B with stage 11's samples (250, 1,000, 5,000 patients × 5 repeats), keeping A's probability threshold.
- Subgroups: age, sex, ICU type (Unit1/Unit2/not recorded), hospital; utility and first-48-hour AUROC with 95% confidence intervals.
- `scripts/26_calibration_subgroups.py` and `scripts/27_report_calibration.py` → [reports/12_calibration_subgroups.md](reports/12_calibration_subgroups.md)

**Findings:**
- **Well calibrated on its own hospital:** on the internal test's first 48 hours, E/O 0.98 [0.88, 1.12], slope 1.05.
- **Not on the new hospital:** on B, E/O 0.72 [0.67, 0.79] (risk underestimated by ~28%), slope 0.66 (predictions too extreme). On complete records E/O is 1.25: the shortcut even flips the direction of miscalibration.
- **Recalibration fixes the numbers, not the alarms:** with 5,000 B patients Platt scaling gives E/O 1.04 ± 0.06 and slope 1.02, but utility stays at 0.021 (0.023 without adaptation). The threshold does not transfer because of ranking (AUROC 0.70), not calibration, which supports stage 11.
- **No significant differences by age or sex** (on the internal test, 80+ is lowest, borderline).
- **ICU type matters on B:** medical ICU 0.178, patients with no recorded unit 0.312 (difference 0.134 [0.069, 0.199]); AUROC is the same, and the gap comes from false alarms (46% vs. 20%). The model appears to have learned "unit not recorded" as a sign of low risk.
- **Practical takeaway:** in a new hospital the dashboard's risk percentage should be recalibrated with ~1,000–5,000 patients; good alarms still need fine-tuning.
- **Technical note:** refitting the logistic model from scratch in every bootstrap resample was too slow on ~700,000 hours; two Newton steps from the point estimate (within 1e-6 of the full solution) cut the run time to 6 minutes.

### Stage 13: Training without the ICU unit fields (4 December 2026)

**Goal:** Stage 12 suggested that B's medical-ICU gap came from the "unit not recorded" signal. Does the gap close when the unit fields are removed?

**Done:**
- The main LightGBM was retrained without Unit1 and Unit2 (192 features) with 3 seeds in both setups and compared with the existing model.
- Shared subgroup code moved to `src/sepsisai/subgroups.py` (2 tests: `tests/test_subgroups.py`).
- `scripts/28_no_unit_features.py` and `scripts/29_report_no_unit.py` → [reports/13_icu_unit_fields.md](reports/13_icu_unit_fields.md)

**Findings (mixed):**
- **No overall cost:** internal test 0.440 → 0.439, A → B 0.268 → 0.255 (mean of 3 seeds; within seed variation).
- **The seed-42 improvement did not replicate:** there was a "significant" +0.037 [0.018, 0.057] improvement in the medical ICU; across three seeds 0.178 → 0.174, 0.178 → 0.215, 0.224 → 0.216.
- **False alarms move around:** medical ICU 42% → 32%, surgical ICU 36% → 48%. Within-unit AUROC does not change.
- **The gap narrows but does not close:** 0.115 → 0.093.
- **Takeaway:** the main cause is not the unit fields but applying one threshold to all ICU types. The natural next step is per-unit thresholds or recalibration.

### Stage 14: Per-unit alarm thresholds (4 December 2026)

**Goal:** According to stage 13, a single alarm threshold is the main cause of the unit gap. Keeping the model fixed, does choosing a separate threshold for each ICU type balance the alarm burden or raise utility?

**Done:**
- Three threshold rules: one threshold, per-unit thresholds that maximize utility, and per-unit thresholds that give every unit the same false-alarm rate.
- Thresholds chosen on A or on 1,000–10,000 of B's patients (stage 11's pool and samples); evaluated on B's held-out half with 3 seeds.
- `src/sepsisai/subgroups.py`: `group_thresholds`, `equal_alarm_thresholds`, `apply_thresholds`; `src/sepsisai/metrics.py`: a fast `alarm_rates` (3 new tests).
- `scripts/30_unit_thresholds.py` and `scripts/31_report_unit_thresholds.py` → [reports/14_unit_thresholds.md](reports/14_unit_thresholds.md)

**Findings:**
- **Utility-maximizing per-unit thresholds do not help:** −0.001 [−0.004, 0.002] on B; harmful with 1,000 patients (0.257 vs. 0.270).
- **The equal-false-alarm rule works with local data:** the spread in false alarms across units goes from 24 to 3 points and utility from 0.277 to 0.286 (seed 42: +0.013 [0.003, 0.022], not significant after the later correction in report 20; higher in all three seeds). 1,000 local patients are enough.
- **Chosen on A, it backfires:** 69% false alarms in B's surgical ICU.
- **The units' utility gap remains:** at the same false-alarm rate, sepsis is caught in time less often in the medical ICU (58%; 64% and 72% in the others). That is a model-side problem.
- **Lesson:** the threshold that is best on the selection data is not the best on the test data; a rule tied to the score distribution of non-septic patients is more stable.

**Added to the dashboard (5 December 2026):** an "Alarm threshold" option in the sidebar: one threshold, or equal false alarms per unit. `scripts/32_panel_unit_thresholds.py` chooses the thresholds on the internal validation set and on B's adaptation pool; the dashboard shows false-alarm rates by unit and the patient's unit and threshold. On B, lgbm, raw score: false alarms 46%/39%/20% → 32%/31%/31%. The demo bundle was updated as well (`demo/14_panel_unit_thresholds.json`). Shared code lives in `sepsisai.dashboard` (2 new tests, dashboard tests extended).

### Stage 15: The challenge-winning method (11 December 2026)

**Goal:** Is the record-length shortcut a weakness of our model, or of the benchmark? Test the method that won the challenge.

**Done:**
- The winning entry ("Can I get your signature?", Morrill et al.) has public code on PhysioNet (`sources/CanIgetyoursignature.zip`). It needs Python 3.6/3.7 and 2019 libraries, so it was re-implemented in `src/sepsisai/challenge_winner.py`: 276 features (raw values with ICULOS, measurement counts ÷ ICULOS, counts in the last 7 h, 2nd/3rd moments over 8 h, order-3 log-signatures of lead-lag paths, 5-hour max/min) and a LightGBM regressor on the per-hour utility gain with the submitted model's parameters. 4 new tests.
- **Fidelity:** the submitted model was read from the archive as LightGBM text (no unpickling). With our features it reproduces the team's saved alarms for patient p000009 in 258/258 hours.
- `scripts/33_challenge_winner.py`: retrained on our splits (3 seeds, internal and external setups), evaluated like stages 9–10 (horizons, threshold on validation, bootstrap against SIRS and our LightGBM, hour-stratified AUROC, SHAP of alarms). `scripts/34_report_challenge_winner.py` → [reports/15_challenge_winner.md](reports/15_challenge_winner.md)

**Findings:**
- **The winner uses the shortcut too:** in the submitted model ICULOS has 30.4% of the split gain, nine times the next feature; retrained, ICULOS is the largest reason for 57% of its alarms (our LightGBM: 40%).
- **Its score halves in the first 48 hours** (0.443 → 0.224 internal; 0.312 → 0.085 on B). At home it is not distinguishable from our LightGBM. So the shortcut is a property of the benchmark, and the challenge's hidden-test scores include it.
- **Unexpected: it transfers better in the first 48 hours.** On B's first 48 hours it scores 0.085 ± 0.003 vs. 0.012 for our LightGBM (+0.070 [0.050, 0.091]) and 0.023 for SIRS, mostly in the first 12 hours. Still far below its home score (0.197) and below fine-tuning (0.134).
- **Open question:** which part of its design helps transfer: the utility-regression target, the sampling-rate and moment features, or the signatures? A small ablation would answer it.
- Added to both papers (new methods bullet, rows in Tables 1–2, a results paragraph, reference 23), the blog post and the README.

**Added to the dashboard (11 December 2026):** a "📉 Record-length shortcut" tab. A slider over ICU hours shows how many patients are still recorded and how many of them are septic (14% at hour 48, 82% at hour 60); a second slider chooses how many hours of each patient are scored and shows every model's score next to its full-record score, including the challenge winner. The data is a 17 kB file built by `scripts/35_shortcut_tab_data.py` (`demo/shortcut.json`), used in both dashboard modes. 2 new dashboard tests. A planned ablation of the winner (which ingredient helps transfer) was prepared but not run, to keep the computer free; it is kept in a git stash.

### Stage 16: A reusable shortcut check (12 December 2026)

**Goal:** The shortcut was found by explaining a trained model. Can it be found automatically, before any model is trained, so that other datasets can be checked?

- `src/sepsisai/shortcut_check.py`: a model-free check for any dataset with one labelled row per patient per time step. Three measures, each flagged at a rule-of-thumb threshold: time-only AUROC (each row scored with its time step's label rate; ≥ 0.65), enrichment (share of positives among patients still recorded at step t ÷ overall share; ≥ 3×) and tail (steps recorded after the first positive label; 90th percentile ≤ 12). Verdict: 2–3 flags *likely*, 1 *possible*, 0 *not detected*. Suggested horizon: the first step where enrichment exceeds 2×. Command line: `python -m sepsisai.shortcut_check FILE --id ... --time ... --label ... --out DIR` (Markdown, JSON and a figure).
- 4 new tests: a synthetic dataset with the pattern (positives' records stop 3 h after the event) is flagged on all three measures, a synthetic clean one (length independent of the outcome) on none; curve counts and row ordering; the command line writes its files.
- `scripts/36_shortcut_check.py` → [reports/16_shortcut_check.md](reports/16_shortcut_check.md). Takes about 3 seconds per dataset and little memory.

**Results:** both hospitals, A and B all *likely* (3/3): time-only AUROC 0.70–0.71, enrichment 11.2–12.0×, 90% of septic records stop within 9 h of the first positive label (6 h label offset + 3 h). Median stay is nearly equal (38 vs. 39 h), so the usual length-of-stay comparison would miss the shortcut. Suggested horizon 49 h, matching the 48 h chosen by hand in stage 9. On the first 48 h only: AUROC 0.57, enrichment 1.0×, verdict *possible* (the tail flag remains).

- Added to both papers (contribution 7, a methods bullet, a results paragraph in 3.2, the conclusion and code availability) and the README (highlight, finding 21, a details section, script 36, report 16).

### Stage 17: The shortcut check on other ICU data (12 December 2026)

**Goal:** Is the record-length shortcut a property of ICU records in general or of how PhysioNet 2019 was prepared? And does the check stay quiet where no shortcut should exist? Chosen because it needs almost no computing: the check uses only stay lengths and outcomes.

- `scripts/37_shortcut_check_external.py` downloads two open PhysioNet datasets (about 7 MB, into the cache, never into the repository): PhysioNet/CinC 2012 set A (4,000 patients, records cut at 48 h, in-hospital death) and the eICU demo patient table (2,507 usable ICU stays, 126 ICU deaths). From eICU two hourly tasks are built: 24-hour decompensation and ICU mortality on every hour. → [reports/17_shortcut_check_external.md](reports/17_shortcut_check_external.md)
- **Statistics lesson:** the check's time-only AUROC is in-sample. On the small eICU data it was inflated (0.57 in-sample vs. 0.45 out of sample), and a plain bootstrap made it worse (the estimate sat at the lower edge of its own interval). The report therefore adds a 5-fold cross-fitted AUROC with a percentile interval. Without any signal, cross-fitted values fall slightly below 0.5 (a fold with more positives at an hour leaves fewer for the others), which the report explains.

**Results:** PhysioNet 2012 *not detected* (enrichment 1.0×, cross-fitted AUROC 0.47); eICU *not detected* for both tasks (enrichment 2.4× after ~200 h; cross-fitted AUROC 0.45 [0.37–0.53] and 0.57 [0.40–0.64]); PhysioNet 2019 *likely* (0.70 [0.69–0.71], 11.5×). Death ends a stay, sepsis onset does not, yet PhysioNet 2019's septic records stop ~3 h after onset: the shortcut comes from the dataset's preparation. Added to both papers (references 24–26), the README and the figure style (two-line panel titles, horizon label kept inside the plot).

**Fact and clinical check (12 December 2026):** all 27 references were checked against Crossref, PubMed and arXiv (authors, title, journal, year, volume, pages); every in-text citation resolves and every reference is cited. Every number in the paper was matched against the reports, result files or the data. Read with a clinician's eye, the paper gained: the exact clinical rules (SIRS criteria, two-component qSOFA, partial SOFA and which components the data lack), a qSOFA row in Table 2 (A → A computed by `scripts/05_baselines.py`, now also in report 02), the Sepsis-3 label criteria in more detail (suspected infection from cultures and antibiotics, SOFA rise of at least 2 points), a reference for the benefit of early treatment (Seymour et al., NEJM 2017, replacing the README's overstated "every hour increases mortality"), and a limitation on partial scores and missing treatment data. "Leak" was replaced by "shortcut" throughout, since the paper itself explains that the record-length effect is not leakage in the strict sense.

**Average scores in the headline, version 1.0.0 (28 December 2026):** the README opened with the main model's 0.451 → 0.234, the best of ten training runs, and mentioned the average only under the limitations. It now opens with the averages, 0.439 → 0.215, next to the three-run average of the winning method; the figure is marked as one run. `CITATION.cff` still named "stage-14", which had no tag; it and `pyproject.toml` now say 1.0.0, tagged `v1.0.0`.

**Paper reorganized (28 December 2026):** the paper had grown with every analysis: a 580-word abstract and 13 results sections of equal weight, while the early-alarm finding was missing from the discussion. (1) The abstract is about 300 words and gives the averages over ten seeds next to the main model, whose seed was the best of the ten. (2) The results have nine sections; the full text of the secondary analyses moved unchanged to Appendix A (A.1 to A.9). A script checked that no number, figure or reference was lost and that both languages carry the same numbers. (3) The discussion now says what an early alarm means. (4) "Adds clinical value" became "higher net benefit on retrospective data", because the model was never tested in practice. The TRIPOD+AI checklist and the submission abstract follow the new structure.

**Timing signal (27 December 2026):** `scripts/45_timing_signal.py` → [reports/25_timing_signal.md](reports/25_timing_signal.md). A small trial before a larger training: among patients who become septic, can a model tell the last 12 hours before onset from earlier hours, at the same ICU hour? AUROC 0.60 at home and 0.57 in a new hospital; a control that sees only admission data reaches 0.56. The alarms did not improve. The criterion fixed in advance (`611e7b5`) was met by 0.001, and the full model was still not trained: the criterion had not asked for a clear lead over the control, a result in the new hospital or better alarms. Lesson: a go/no-go rule should include the thing one actually wants to improve.

**Early alarms (27 December 2026):** `scripts/44_early_alarms.py` → [reports/24_early_alarms.md](reports/24_early_alarms.md). Planned and committed before the test patients were scored (`a7d946a`). Early alarms are a real signal (3.5 times as frequent as in never-septic patients at the same ICU hour, 2.4 times in a new hospital, first 48 hours), but the signal does not grow as sepsis approaches, and 80% of them begin on the first ICU day. The planned rule (wait for a rise in risk) failed. **A trap in my own plan:** the ratio over all hours was only 1.56 and 1.09, and I first read this as "nearly random alarms". An alarm table by ICU hour showed the reason: after hour 60 the model alarms on almost everyone, so the shortcut had diluted the comparison even though the hour was held fixed. Both numbers are in the report, the second marked as added later.

**Dashboard in plain language (27 December 2026):** the dashboard spoke to people who already knew the project ("raw score", "internal test set", a risk of 0.028). It now opens with one patient and a two-sentence story, shows the risk relative to the alarm line (1 = alarm), writes every model feature in words (`src/sepsisai/plain.py`), and keeps the settings and technical charts folded away. When the strongest reason for a risk is only the time in the ICU, it says so. The definitions and numbers behind it did not change; a test checks that no code name of a feature can reach the reader.

**Reverse direction (27 December 2026):** `scripts/43_reverse_direction.py` → [reports/23_reverse_direction.md](reports/23_reverse_direction.md). Report 22's rule, unchanged, from hospital B to hospital A. The plan and the main comparison were committed and pushed before training (`104c1f7`). **The rule failed:** on A's first 48 hours the average of ten seeds fell from 0.043 ± 0.015 to 0.006 ± 0.032, as large a change as the gain from A to B, with the opposite sign. The recommendation to train shorter for an unseen hospital was withdrawn in report 22, README, DETAILS, the model card, the blog post and both papers. What did hold: transfer is weak in both directions (at home 0.272 and 0.171, in the other hospital 0.043 and 0.036). Lesson: a corrected p-value below 0.001 over ten seeds says that an effect is real for these patients, not that it carries over to another pair of hospitals.

**README around one message (26 December 2026):** the README opened with 15 findings and nine badges, and the main one was hard to spot. It now leads with the record-length shortcut: what it is, what it costs, that the challenge winner shares it, and how to check other data. The other results are a short question-and-answer table; everything removed was already in DETAILS.md.

**Shorter models for transfer (25 December 2026):** `scripts/42_shorter_models.py` → [reports/22_shorter_models.md](reports/22_shorter_models.md). Report 21 showed after the fact that short hospital-A models transfer better; the question here was whether hospital A alone could have told us. One rule, the one-standard-error rule on validation AUPRC, was committed together with the range it chose before the test sets were scored (`52203de`). It keeps 10–30 trees instead of 69–284. On hospital B's first 48 hours utility goes from 0.036 ± 0.030 to 0.073 ± 0.009 (9 of 10 seeds better, all above SIRS); on the training hospitals' own patients it falls from 0.215 to 0.169. So the right length seemed to depend on where the model will be used (the entry of 27 December shows that this did not hold from B to A). The main model is kept. Still open: the idea came from hospital B, so a third hospital has to confirm it.

**Seed ensemble (25 December 2026):** `scripts/41_seed_ensemble.py` → [reports/21_seed_ensemble.md](reports/21_seed_ensemble.md). Ten LightGBM models per setup, seeds fixed in advance. (1) The main model (seed 42) has the highest internal score of the ten: 0.451 against 0.439 ± 0.008; now stated wherever the score is summarized. (2) The ensemble beats the average single model by about 0.02 on the first 48 hours, internally and on hospital B. (3) On B the spread between seeds comes mostly from where early stopping halts: cut at 50 trees all ten models score 0.077–0.093, at 200 trees 0.008–0.024, while hospital A's score barely changes. Seen after the fact, so it is an explanation and a next step, not a new setting. "No better than SIRS on B" was softened, because the ensemble is slightly better there (0.054 vs. 0.023). The main model is kept. **Correction:** report 19, the paper and this log blamed 32-bit input for the retrained model stopping at 48 instead of 120 trees. That was a guess and it was wrong; the features were always 32-bit. Tested one at a time, the cause is that the search built its histogram bins without the training seed. **A bug caught on the way:** LightGBM ignores `seed` while binning data read in batches, without a warning. The first 20 models were trained that way and discarded; the test passed because its data were small enough for every row to be used. The fix passes the derived seed by name, the test now samples rows and fails on the old code, and seed 42 reproduces the main model exactly.

**Correction for multiple comparisons (24 December 2026):** the third item of the review. `scripts/40_multiple_comparisons.py` → [reports/20_multiple_comparisons.md](reports/20_multiple_comparisons.md). Holm's method on every saved difference in reports 8–15 and 19 (135 entries, 128 different), within each report and over all at once; no retraining. p-values come from the interval widths, because 1,000 draws cannot resolve p below about 0.002; best-minus-worst gaps are first multiplied by the number of group pairs. Of 71 significant differences 46 hold within their report and 40 overall. Every main finding holds. Softened in the paper and reports: the utility gain from equal-false-alarm thresholds, the age gap in AUROC on B, the gain from tuning. Lesson: two differences that pass even the strictest correction did not replicate across seeds, so both checks are needed. The families were defined after the results were known; the report says so.

**Dependency advisories (22 December 2026):** GitHub flagged two advisories in pinned packages, both already at their latest release with no fix published yet. LightGBM ≤ 4.7.0 (GHSA-fhjh-xqqj-cjf5, high): a crafted text model can write out of bounds during SHAP prediction. Here SHAP runs only on models the project trains itself; the one external model, the challenge winner's (step 33), is only used for prediction and gain importance, and the live demo does not use LightGBM. Step 33 now also checks the downloaded archive against a pinned SHA-256 before parsing it (the pinned file reproduced all 258 of the team's saved hourly outputs). Pillow ≤ 13.0.0 (GHSA-rr9w-vmjp-9cg9, moderate): integer division in ImageMath on a crafted TIFF can crash the process. The project opens only PNGs it has just rendered with matplotlib (step 23) and never uses ImageMath. Both pins will be raised when fixed releases appear.

**Hyperparameter search (22 December 2026):** the second item of the same review. `scripts/39_tune_lgbm.py` → [reports/19_model_tuning.md](reports/19_model_tuning.md). 16 LightGBM settings (the fixed one plus 15 random draws from a grid; learning rate fixed) were trained on the internal training set and chosen by validation AUPRC; the fixed setting ranked 11th (0.136 vs. 0.145). The first attempt read the features as 64-bit numbers and peaked at 5.6 GB, so it was stopped; the search now builds a 32-bit matrix batch by batch (peak about 2.5 GB), is resumable, and runs under a watcher that stops it below 1.5 GB of free memory. Because the search builds its histogram bins without the training seed (first blamed on 32-bit input; corrected in the entry of 25 December), the fixed setting was also retrained the same way: that alone stopped at 48 instead of 120 trees and moved utility by −0.044 internally and +0.038 on hospital B (first 48 h), as much as tuning did. Under equal training the tuned setting was slightly better internally (+0.024) and the same on B (+0.001). Conclusions unchanged: the halving at 48 h and the hospital gap hold for every setting; the main model is kept. Lesson: single-run differences of a few hundredths should not be read as real; this repeats the lesson of stage 10 that single-seed bootstrap intervals do not measure training randomness.

**Engineering checks (22 December 2026):** asked how a senior engineer would rate the project, the answer named missing infrastructure; this is the first item. (1) **Code checks:** `ruff` (pycodestyle, pyflakes, import order, bugbear, pyupgrade) now runs in CI. It found no real bug: nine "function uses loop variable" warnings were closures called within the same loop iteration; they now bind their variables explicitly. Unused imports and variables were removed and imports sorted. Report scripts rerun afterwards gave byte-identical outputs. (2) **Coverage:** CI reports test coverage; the package is at about 95%. The sequence-model training loop was untested (0%); a new test trains both models on toy data and checks learning, row order and reproducibility (now 94%). (3) **Pipeline runner:** `python -m sepsisai.pipeline` runs the 38 steps in dependency order (the numbering follows the order of writing, so steps 16, 23, 24 and 25 move), with `--from/--to`, `--only`, `--reports-only`, `--list` and `--dry-run`; tests check that every script appears once and that dependencies run first. 72 tests in total.

**Decision-curve analysis (17 December 2026):** `scripts/38_decision_curve.py` → [reports/18_decision_curve.md](reports/18_decision_curve.md). Net benefit [Vickers & Elkin 2006] of hourly decisions on the first 48 hours, from the saved LightGBM predictions (no retraining), against alarming on every hour, on none and SIRS ≥ 2, with patient-level bootstrap intervals. Internally the model beats both defaults for thresholds 0.5–7.5%, on hospital B only for 0.75–4%; SIRS ≥ 2 is useful only below ~2%. Added as Section 3.8 (reference 28) in both papers, finding 23 and a key finding in the README; roadmap item checked.

**eICU with a sepsis label (13 December 2026):** script 37 now also builds a Sepsis-3-style hourly label for the eICU demo the way the PhysioNet 2019 label was built (first systemic antibiotic order as suspected infection, since the demo's culture table is almost empty; a partial SOFA rise of at least 2 points within 48 h before to 24 h after it; label from 6 h before onset). 109 of 2,507 stays are septic. Septic stays are clearly longer (66 vs. 35 h), so the check says *possible* (enrichment 3.3×, cross-fitted AUROC 0.63 [0.49–0.67]), but septic records continue 64 h after the first label, against 9 h in PhysioNet 2019. Longer stays are a clinical effect; records stopping within hours of onset are not. Added to report 17, both papers and the README.

**Shorter README (13 December 2026):** the README had grown past 900 lines. It now holds the overview (about 190 lines: demo, key findings, the story in four figures, getting started, the paper and documents, limitations); everything else moved unchanged to [DETAILS.md](DETAILS.md). Stale step counts (31/32 steps) were corrected to 37.

**Preprint kit (12 December 2026):** `paper/build_pdf.py` turns both papers into print-ready A4 PDFs (embedded, numbered figures; repository links turned into GitHub links; the note to the author removed) through headless Edge/Chrome, since no TeX is installed. An ethics statement was added to both papers. `paper/SUBMISSION.md` lists what is still needed (affiliation, funding and competing-interest statements), compares medRxiv and arXiv, and gives a 1,741-character abstract for the submission forms.

**TRIPOD+AI (12 December 2026):** the paper was checked item by item against the TRIPOD+AI reporting guideline (Collins et al., BMJ 2024). Gaps were filled in both papers: setting, eligibility, missing dates and treatments, how the label was derived (2.1); a new Table 1 with patient characteristics and missingness by hospital (tables renumbered 2–6); patients and septic patients in every split; sample size; missing-data handling, class imbalance, fixed LightGBM settings and model output (2.3); protocol, registration and patient-involvement statements. `paper/TRIPOD_AI_checklist.md` (and its PDF) maps every item to the manuscript; funding and competing interests are left for the author to declare.

**Declarations (12 December 2026):** the author confirmed that the project is an independent personal project with no funding and no competing interests; a "Funding and competing interests" section was added to both papers and the checklist updated.

### Preparing the public release (5 December 2026)

- Reports, dashboard, code comments, tests and this log were translated to English. The paper exists in English and Turkish (`paper/SepsisAI_paper.md`, `paper/SepsisAI_paper.tr.md`). The Turkish README and model card were removed so that only one version has to be kept up to date; the Turkish figures in `reports/figures/readme/tr/` are kept for the Turkish paper.
- Report and figure files were given English names (for example `reports/09_shortcut_impact.md`, `reports/figures/feature_importance.png`), and the keys in `reports/results/*.json` and `demo/*.json` were renamed to English (for example `timely_%`, `false_alarm_%`, `alarm_hours_per_day`). The values did not change.
- The figure code of `scripts/17_truncation_robust.py` moved to `scripts/18_report_truncation.py`, so the figures can be redrawn without the ~10-minute computation.

---

## 3. Key decisions and why

| Decision | Why |
|---|---|
| **Patient-level split** | If hours of the same patient are in both training and test, the model "memorizes" the patient and the score is falsely high. |
| **Official utility score** | On plain accuracy, "never alarm" scores 98%. Utility rewards early alarms and penalizes missed sepsis. |
| **Train on A, test on B** | In real life the model will be used in another hospital. This is the honest measure. |
| **Thresholds chosen only on the validation set** | Choosing a threshold by looking at the test set makes the result look optimistic. |
| **Features use only the past (causal)** | In a real ICU the model cannot see the future. Verified by tests. |
| **Try clinical rules first** | A floor is needed to know whether the model is "good". |
| **A "no time features" model** | To measure how much the model leans on the length-of-stay shortcut. |
| **SHAP** | A score alone does not say *why* a model is good. The shortcut only became visible with SHAP. |
| **Bootstrap + several seeds** | To tell whether differences of 0.01 are real or noise. |
| **Virtual environment and download cache outside OneDrive** | So OneDrive does not try to sync tens of thousands of small files and slow the computer down. |
| **Raw data and models are not in Git** | Data license (ODbL) and size. The scripts regenerate everything. |
| **Data splits are in Git** | So every experiment uses the same patients and results are comparable. |

---

## 4. Problems met and how they were solved

| Problem | Solution | Lesson |
|---|---|---|
| The download silently froze at 68% (no timeout) | Each file is written to a cache one by one; short timeouts and retry rounds | Long jobs must be able to resume after interruption |
| PhysioNet cut the file listing short | Retries added to the listing, and the listing is saved to disk | Do not trust network requests; retry |
| One file always timed out | Read timeout raised from 30 s to 60 s | |
| LightGBM could not write to a path containing non-ASCII characters ("Masaüstü") | The model is converted to text and written/read with Python (`sepsisai.modeling.load_lgbm`) | On Windows, non-ASCII paths can break some C++ libraries |
| PowerShell mangled double quotes in a commit message and the commit was silently not created | The commit message is passed from a file (`git commit -F`) | Check with `git log` after every commit |
| The dashboard showed 25% "caught in time", the report 80% | The two used different definitions; the dashboard now uses the report's | A metric must be computed with a single definition everywhere |
| The impression that "the Transformer is better on B" | Tested in week 8 with confidence intervals and several seeds; not distinguishable | Do not draw conclusions from a single run |
| Removing time features cost little, so the model was assumed not to depend on them | SHAP showed that 40% of alarms relied on ICULOS | An aggregate score and the reasons behind individual predictions can tell different stories |
| Measurement counts looked like "the strongest features" | Most of the signal disappeared when divided by the hour; it came from length of stay | Ask what a strong-looking feature actually represents |
| Removing the unit fields showed a "significant" medical-ICU improvement (seed 42) | Repeated with three seeds; present in only one | Bootstrap intervals do not cover seed variation; confirm important results with several seeds |
| Utility-maximizing per-unit thresholds were no better than one threshold on new patients | A rule targeting "equal false alarms" directly both balanced and slightly improved | What is best on the selection data may not be best on the test data; prefer stable rules with few parameters |

---

## 5. Technical setup

**Environment:** Python 3.11, virtual environment outside the project folder (so OneDrive does not sync it). No GPU needed. Moved from Python 3.10 to 3.11 because security fixes (Pillow 13, Streamlit 1.67) need 3.11; the saved models give exactly the same scores in the new environment.

**Repository:** https://github.com/betulaltunyuva/sepsis-ai. The local `main` branch tracks `origin/main`; `git push` after committing is enough.

**Libraries:** pandas, pyarrow, scikit-learn, LightGBM, PyTorch (CPU), Streamlit, Plotly, matplotlib/seaborn, pytest

**Running:**
- Overview: [README.md](README.md); all steps and setup: [DETAILS.md](DETAILS.md)
- Dashboard: **F5** in VS Code ("SepsisAI dashboard") or `streamlit run app/panel.py` → `http://localhost:8501`
- Tests: the Testing tab in VS Code or `pytest tests`

**File map:**

```
app/panel.py                 Streamlit dashboard (4 tabs)
scripts/01-38                steps that run in order
src/sepsisai/
  config.py                  paths, variable lists, seed
  features.py                194 hourly features + feature display names (EN/TR)
  sequences.py               patient sequences for the deep models
  deep.py                    GRU and causal Transformer
  deep_training.py           training the sequence models
  modeling.py                LightGBM training/loading, SHAP
  metrics.py                 utility score, alarm-burden metrics
  calibration.py             calibration measures, recalibration
  subgroups.py               patient groups, bootstrap AUROC, per-unit thresholds
  challenge_winner.py        the 2019 winning method, re-implemented
  shortcut_check.py          record-length shortcut check for any hourly dataset
  dashboard.py               shared dashboard helpers
  plain.py                   plain-language texts of the dashboard
  stats.py                   bootstrap confidence intervals
tests/                       120 tests
reports/                     25 reports, figures, result files
paper/                       paper draft (English and Turkish)
splits/                      patient-level splits, hospital-B adaptation split
data/, models/               data and models (not in Git)
```

**Run times (on a laptop):** download ~1 h · features ~45 s · LightGBM models ~7 min · deep models ~35 min · robustness analysis ~30 min

---

## 6. Known limitations

- **Two hospitals:** external validation was done on a single hospital (B).
- **Record truncation:** complete-record scores are optimistic; in the first 48 hours LightGBM scores 0.234 instead of 0.451 and on hospital B cannot be told apart from SIRS (see stage 9).
- **A new hospital needs local data:** without adaptation no variant is clearly better than SIRS in B's first 48 hours (stage 10); fine-tuning needs ~5,000 local patients to be reliable (stage 11). Only one new hospital was tested.
- **Limited fairness analysis:** the dataset has no ethnicity or socioeconomic fields; only age, sex and ICU type could be studied (stage 12).
- **Label definition:** SepsisLabel comes from a retrospective application of the Sepsis-3 criteria; the real clinical diagnosis time may differ.
- **Limited tuning:** only a bounded search of 16 LightGBM settings with one training run each (report 19); the conclusions held, but single runs vary by up to ±0.04 in utility.
- **Very early alarms:** for 57% of septic patients the first alarm comes more than 12 hours early; not solved. Report 24: they mark sicker patients rather than approaching sepsis, and no rule on top of the model removes them.
- **Not prospective:** not tested in a real ICU with clinicians.
- **How the code was written:** much of the code was written with AI assistance (Claude Code); the design decisions, experiments and their interpretation are documented in this log and the reports.

---

## 7. Future work

In order of priority. Items marked ⭐ add the most value.

### A. Visibility (short term, a few hours)
- [x] ⭐ **Choose a code license:** code is MIT; data and derived files are ODbL (`LICENSE`).
- [x] ⭐ **Upload to GitHub:** uploaded on 6 November 2026.
- [ ] **Make the repository public:** license, ODbL attribution, security updates and English documentation are ready; only the visibility setting on GitHub is left (Settings → General → Danger Zone).
- [x] ⭐ **English README:** `README.md` is detailed and in English (figures, pipeline diagram, stage-by-stage story).
- [x] ⭐ **English reports and code:** all reports, the dashboard, code comments and tests are in English (5 December 2026).
- [x] **Dashboard screenshot:** at the top of the README, together with the results and shortcut figures and a pipeline diagram.
- [x] **Short dashboard GIF:** an animated patient replay at the top of the README (`assets/demo*.gif`).
- [x] **GitHub Actions:** tests run on every push with Python 3.11; dashboard tests that need the full data are skipped, and the dashboard is tested in demo mode.
- [x] **Pin library versions:** `requirements.txt` and `app/requirements.txt` with exact versions.
- [x] **Model card and citation:** `MODEL_CARD.md` (intended use, performance, calibration, subgroups, failure modes) and `CITATION.cff` for GitHub's "Cite this repository" button.

### B. Improving the model
- [x] ⭐ **Evaluation unaffected by record truncation:** done in stage 9 with time horizons and hour-stratified AUROC.
- [x] ⭐ **Training that cannot use the shortcut:** done in stage 10; almost free on the same hospital, but does not fix transfer.
- [x] ⭐ **Hospital adaptation:** done in stage 11; fine-tuning with ~5,000 local patients works, threshold re-tuning alone does not.
- [ ] ⭐ **Adaptation with less data:** reduce the variance of small samples: choose the threshold with cross-validation, more cautious fine-tuning (fewer trees, regularization), a model updated continuously as local data accumulates.
- [ ] **Fewer very early alarms:** rules (report 24) and a small timing model (report 25) did not help; probably needs other data, such as treatments, cultures or notes.
- [x] **Hyperparameter search for LightGBM:** a bounded search of 16 settings (report 19); the Transformer was not tuned.
- [x] **Calibration:** done in stage 12; well calibrated on its own hospital, fixed with Platt scaling and ~1,000–5,000 patients on a new one.
- [x] **Seed ensemble:** ten seeds averaged (report 21); about +0.02 over the average single model on the first 48 hours.
- [x] **Shorter models for transfer:** better from A to B (report 22), worse from B to A (report 23); not recommended.
- [ ] **True GRU-D:** the original GRU-D architecture, which "decays" missing values toward the mean over time.

### C. Deeper evaluation
- [x] ⭐ **Subgroup analysis:** done in stage 12; no significant differences by age or sex, alarm burden varies with ICU type on B.
- [x] **Removing the unit fields from the model:** tried in stage 13; free, but does not close the unit gap.
- [x] **Per-unit thresholds:** done in stage 14; thresholds that equalize false alarms on local data balance the alarm burden.
- [ ] ⭐ **Earlier detection in the medical ICU:** thresholds balance the alarms, but sepsis is still caught later in the medical ICU; this needs model-side work.
- [x] **Per-unit thresholds in the dashboard:** an "Alarm threshold" option in the sidebar (5 December 2026).
- [ ] **Decision curve analysis**; calibration curves were done in stage 12.
- [ ] **Alarm-level metrics:** the probability that a patient is really septic when an alarm goes off (PPV), the most meaningful metric from a nurse's point of view.
- [ ] **External validation on another dataset:** MIMIC-IV or eICU. Requires PhysioNet credentialing and a short training course.

### D. Dashboard and product
- [ ] **Live stream simulation:** replay a patient's data as if it were arriving hour by hour and show the alarm moment live.
- [ ] **Natural-language explanations:** turn SHAP results into sentences such as "Fever rose and lactate was measured, so the risk went up".
- [x] **Deploy the dashboard:** live at https://sepsisai-demo.streamlit.app (Streamlit Community Cloud, demo bundle, 5 December 2026). It redeploys on every push to `main`.
- [ ] **Docker:** run the project on another computer with a single command.

### E. Academic
- [x] **Literature check:** [paper/literature_notes.md](paper/literature_notes.md) (10 December 2026). The length-of-stay difference was noted before (a CinC 2019 entry) and ICULOS is sometimes dropped as a leakage precaution, but the truncation mechanism and its effect on scores were not found described; fine-tuning at a new site is known in principle. Both papers now have a related-work section with 8 new references.
- [ ] **Full citation search** (Google Scholar, papers citing the challenge paper) before submission.
- [x] **Paper draft:** [paper/SepsisAI_paper.md](paper/SepsisAI_paper.md) (English) and [paper/SepsisAI_paper.tr.md](paper/SepsisAI_paper.tr.md) (Turkish), with the findings of all stages. Before submission: check references and literature, add affiliation, convert to PDF/LaTeX.
- [ ] **Application:** adapt the draft for TÜBİTAK 2209-A or a Turkish symposium.
- [x] **Blog post draft:** [docs/blog/record-length-shortcut.md](docs/blog/record-length-shortcut.md) (10 December 2026), ready to publish on Medium or LinkedIn; numbers and code snippet re-checked on the data.

---

## 8. Study guide

Suggested method: for each week, read the matching report, open the matching code, try the matching part of the dashboard, then try to answer the questions below **in your own words**.

### Weeks 1–2: Data and evaluation
*Read: [01_exploratory_analysis.md](reports/01_exploratory_analysis.md), [02_evaluation.md](reports/02_evaluation.md), `src/sepsisai/metrics.py`*
- [ ] What is sepsis? Why does `SepsisLabel` turn 1 six hours before sepsis?
- [ ] Why are only 1.8% of hours positive? How does that affect the model?
- [ ] Why use the utility score instead of accuracy? How does utility score early, late and false alarms?
- [ ] What would have happened without a patient-level split?
- [ ] Why does "train on A, test on B" matter?

### Week 3: Features
*Read: [03_features.md](reports/03_features.md), `src/sepsisai/features.py`, `tests/test_features.py`*
- [ ] What does "causal feature" mean? How do the tests verify it?
- [ ] Why can how often a test is ordered be a signal?
- [ ] Why were measurement counts misleading, and why is the measurement rate more honest?
- [ ] Why is the SOFA rise related to the Sepsis-3 definition?

### Weeks 4–5: Models
*Read: [04_models.md](reports/04_models.md), [05_deep_learning.md](reports/05_deep_learning.md)*
- [ ] How does LightGBM work (a sum of decision trees)? Why is it better than logistic regression?
- [ ] What is early stopping, and why is it done on the validation set?
- [ ] How was the threshold chosen? Why not on the test set?
- [ ] What is the difference between a GRU and a Transformer? What does a "causal mask" do?
- [ ] Why could the deep models not beat LightGBM?

### Week 6: Explainability and alarms
*Read: [06_explainability.md](reports/06_explainability.md), [07_alarm_burden.md](reports/07_alarm_burden.md); the "why this risk?" section of the dashboard*
- [ ] What does a SHAP value show? What do positive and negative SHAP values mean?
- [ ] Explain the record-truncation shortcut in your own words. Why is it not leakage, and why is it still a problem?
- [ ] What is alarm fatigue? How does the "3-hour average" reduce it?
- [ ] What is the cost of reducing false alarms?

### Week 8 and stages 9–17: Robustness, shortcut and adaptation
*Read: [08_results.md](reports/08_results.md), [09_shortcut_impact.md](reports/09_shortcut_impact.md), [11_hospital_adaptation.md](reports/11_hospital_adaptation.md), `src/sepsisai/stats.py`*
- [ ] What is the bootstrap? Why resample patients rather than hours?
- [ ] What does it mean when a confidence interval contains 0?
- [ ] Why was the impression "the Transformer is better on B" wrong?
- [ ] Why does re-tuning only the threshold not help on a new hospital, while fine-tuning does?
- [ ] Why can a model be well calibrated and still alarm poorly?
- [ ] Septic and non-septic patients have almost the same median stay. Why is record length still a shortcut? (Hint: `reports/16_shortcut_check.md`)

### Final goal: explaining the project
- [ ] **A 2-minute pitch:** problem, data, best model, most interesting finding, limitation.
- [ ] **A 15-minute talk:** progress by week, decisions and why, a live example from the dashboard.
- [ ] Interview question: *"What was the most important mistake you made, or the most important thing you fixed, in this project?"* (Hint: section 4)

---

## 9. Commit history

| Commit | Content |
|---|---|
| `f112cc6` | Project status and roadmap document (this file) |
| `c53b707` | Week 8: results, confidence intervals and limitations |
| `a84b985` | Week 7: dashboard polish |
| `7e4b4b4` | Week 6: explainability (SHAP) and alarm burden |
| `960eb33` | Week 5: deep learning (GRU and causal Transformer) |
| `22d8e39` | Week 4: first models and patient dashboard |
| `11850b2` | Week 3: feature engineering |
| `9faf1ea` | Week 2: evaluation setup and clinical-rule baselines |
| `6dadbe0` | Week 1: data download, merging and exploratory analysis |

> For the full commit list: `git log --oneline`, or the "commits" link on the GitHub repository page.
>
> Update this document after every important step: change the date at the top, add the work to the matching section and tick finished items in section 7.
