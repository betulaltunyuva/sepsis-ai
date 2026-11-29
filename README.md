<div align="center">

# 🩺 SepsisAI

### Early prediction of sepsis in the ICU, hours before clinical diagnosis

An end-to-end machine learning project on real intensive-care data: data engineering, causal feature engineering,
gradient boosting and deep sequence models, honest external validation, SHAP explanations, alarm-burden analysis
and an interactive ICU dashboard.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-2a78d6)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/tests-29%20passing-0ca30c)](#tests)
[![Data](https://img.shields.io/badge/data-PhysioNet%202019-52514e)](https://physionet.org/content/challenge-2019/1.0.0/)

[Results](#results) · [Key findings](#key-findings) · [What was built](#what-was-built) · [Dashboard](#icu-dashboard) · [Getting started](#getting-started) · [Roadmap](#roadmap)

🇬🇧 English · **🇹🇷 [Türkçe](README.tr.md)**

</div>

<br>

![SepsisAI ICU dashboard](reports/figures/panel.png)

<p align="center"><sub>The dashboard replaying a held-out ICU patient hour by hour: the model's risk crosses the alarm threshold (▲) seven hours before clinical sepsis onset (red line); the green band is the ideal alarm window. The interface is in Turkish.</sub></p>

> [!WARNING]
> This is an educational and research project. It must not be used for clinical decision-making.

---

## Highlights

- 🏆 **LightGBM beats the standard clinical screening rule by a wide margin:** normalized utility **0.451** vs. **0.083** for SIRS (AUROC 0.85 vs. 0.64).
- 🏥 **Models lose a lot when moved to a new hospital:** trained on hospital A, LightGBM scores 0.422 on A's held-out patients but **0.262 on unseen hospital B**, and the drop is driven by the hospital, not by the smaller training set.
- 🔍 **A hidden dataset shortcut, found with SHAP:** septic patients' records end ~3 hours after onset while 99.4% of non-septic stays are under 60 hours, so **83% of patients still recorded at hour 72 are septic**. "Hours in ICU" is the top reason for 40% of the full model's alarms. It isn't leakage, but it would not hold in a real ICU.
- 📉 **...and its impact was measured:** evaluating only each patient's **first 48 hours**, where the shortcut cannot act, LightGBM's utility halves (**0.451 → 0.234**), and on the unseen hospital every model drops to the level of the clinical rule (LightGBM 0.012 vs. SIRS 0.023). The underlying signal is real, though: with time held constant, AUROC stays at **0.79–0.84**.
- 🧪 **Removing the shortcut does not fix transfer (a negative result):** models trained only on first-48-hour data, with or without time features, score **0.009–0.036** on hospital B's first 48 hours (mean of 3 seeds) vs. **0.023** for SIRS. They cost little on the same hospital, so moving to a new hospital remains the open problem.
- 🏥 **...but adaptation with local data works:** fine-tuning the A model with data from hospital B lifts utility on B's first 48 hours from **0.023 to 0.134** with 5,000 B patients and **0.173** with 10,000, above the model's score on its own hospital (0.149). Re-tuning only the alarm threshold does nothing; below ~2,500 patients the gain depends on luck.
- 🔔 **Fewer alarms at almost no cost:** averaging the risk over 3 hours cuts new alarms by **29%** while utility stays at 0.450.
- 📏 **Claims are tested, not eyeballed:** patient-level bootstrap confidence intervals and multiple random seeds showed that an apparent "Transformer beats LightGBM on hospital B" result was noise.

<div align="center">

| 🏥 Patients | ⏱️ Hourly records | 🧪 Inputs | 🤖 Models | 📄 Reports | ✅ Tests |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **40,336** | **1.55 million** | **40 variables → 194 features** | **6** | **11** | **29** |

</div>

---

## Why this project?

**Sepsis** is a life-threatening organ dysfunction caused by a dysregulated response to infection, and one of the leading causes of death in intensive care. Every hour of delayed treatment increases mortality, yet the early signs are buried in dozens of noisy, irregularly measured signals.

The project asks two questions:

> 1. *Can we predict that a patient will develop sepsis **hours before** clinicians recognize it, using only routine hourly measurements (heart rate, blood pressure, temperature, lab tests)?*
> 2. *Does such a model still work in a **hospital it has never seen**, and can we explain **why** it raises an alarm?*

---

## Results

![Normalized utility of all models with 95% confidence intervals](reports/figures/readme/results.png)

The metric is the official **normalized utility** of the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/). It rewards alarms raised 12 to 6 hours before sepsis onset, gives less credit to late alarms, penalizes missed sepsis heavily and false alarms lightly. **1** means perfect timing; **0** is what you get by never raising an alarm.

| Model | Internal test | A → A | A → B (external) |
|---|:---:|:---:|:---:|
| **LightGBM** (194 features) | **0.451** <sub>[0.414–0.489]</sub> | **0.422** <sub>[0.374–0.468]</sub> | 0.262 <sub>[0.237–0.290]</sub> |
| LightGBM (no time features) | 0.419 <sub>[0.378–0.458]</sub> | 0.364 <sub>[0.319–0.414]</sub> | 0.240 <sub>[0.215–0.264]</sub> |
| Causal Transformer | 0.365 <sub>[0.324–0.401]</sub> | 0.380 <sub>[0.329–0.426]</sub> | **0.272** <sub>[0.245–0.299]</sub> |
| GRU | 0.369 <sub>[0.328–0.408]</sub> | 0.325 <sub>[0.269–0.373]</sub> | 0.164 <sub>[0.137–0.191]</sub> |
| Logistic regression | 0.322 | 0.357 | 0.238 |
| SIRS (clinical rule) | 0.083 | 0.053 | −0.014 |

<sub>Brackets: 95% patient-level bootstrap confidence interval (1,000 resamples). **Internal test:** both hospitals mixed, patient-level 70/15/15 split. **A → A / A → B:** model trained on hospital A only, evaluated on A's held-out patients and on all of hospital B. The challenge's winning score (~0.36) came from a hidden test set that included a third hospital absent from training, so it is not directly comparable.</sub>

> [!IMPORTANT]
> These are **full-record** scores, the standard way this dataset is evaluated. Because of the record-length shortcut they are optimistic: on each patient's first 48 hours LightGBM scores **0.234** internally and **0.012** on hospital B. See [stage 9](#9-measuring-the-shortcuts-impact).

---

## Key findings

| # | Finding | Evidence |
|:---:|---|---|
| 1 | Machine learning clearly beats the clinical rule | LightGBM 0.451 vs. SIRS 0.083 (internal); AUROC 0.852 vs. 0.642 |
| 2 | Hand-crafted features still win on this dataset | LightGBM − Transformer = −0.086 [−0.113, −0.060] (internal) |
| 3 | Moving to a new hospital costs 0.11–0.16 utility | Same A model: 0.422 on A vs. 0.262 on B; EtCO2 is never measured in hospital A |
| 4 | Transformer and LightGBM are **tied** on the unseen hospital | Difference +0.010 [−0.007, +0.026]; mean over 3 seeds 0.268 for both |
| 5 | On full records, the Transformer loses less when changing hospitals and is more stable | Drop 0.107 vs. 0.159 (difference +0.052 [+0.012, +0.091]); seed std 0.005 vs. 0.013 |
| 6 | The dataset contains a length-of-stay shortcut | 83% of patients recorded at hour 72 are septic; "hours in ICU" drives 40% of alarms |
| 7 | Smoothing the risk score reduces alarm fatigue | 3-hour average: −29% new alarms, utility 0.451 → 0.450 |
| 8 | Many first alarms come too early | 57% of septic patients get their first alarm more than 12 h before onset |
| 9 | **Full-record scores are optimistic** | First 48 h: LightGBM 0.451 → 0.234 (internal); on hospital B 0.012, not distinguishable from SIRS (−0.012 [−0.041, +0.018]) |
| 10 | **The signal itself is real** | With time held constant, LightGBM's AUROC is 0.79–0.84 in every 12 h band of the first 48 h; "hour only" scores 0.48–0.56 |
| 11 | **Training without the shortcut does not fix transfer** | First 48 h on hospital B, mean of 3 seeds: 0.009–0.036 for four LightGBM variants vs. SIRS 0.023 |
| 12 | **Single-seed confidence intervals can mislead** | A seed-42 "significant" difference on hospital B (+0.037 [+0.022, +0.053]) did not hold across 3 seeds |
| 13 | **Fine-tuning with local data fixes transfer** | B's first 48 h: 0.023 → 0.134 ± 0.007 (5,000 B patients) → 0.173 ± 0.020 (10,000); re-tuning only the threshold: 0.011–0.022 |
| 14 | **About 5,000 patients (~190 septic) are needed** | Below 2,500 B patients the fine-tuned score varies by ±0.04–0.06 between repeats |

---

## How it works

```mermaid
flowchart LR
    A["📥 PhysioNet 2019<br/>40,336 patients"] --> B["🧱 One table<br/>1.55 M hours"]
    B --> C["✂️ Patient-level splits<br/>internal · A→A · A→B"]
    B --> D["🧮 194 causal features"]
    B --> E["📈 Raw hourly sequences<br/>109 inputs"]
    D --> F["🌳 LightGBM"]
    E --> G["🧠 GRU · Transformer"]
    F --> H["📏 Evaluation<br/>utility · bootstrap · 3 seeds"]
    G --> H
    C --> H
    H --> I["🔍 SHAP explanations"]
    H --> J["🔔 Alarm burden"]
    H --> L["🏥 Hospital adaptation"]
    I --> K["🩺 ICU dashboard"]
    J --> K
```

---

## What was built

The project was developed in eleven stages. Each stage has its own script(s), a written report and, where relevant, tests.

### 1. Data pipeline

- **Resumable downloader** (`scripts/01`) for the ~40,000 individual patient files on PhysioNet. Each file is cached on disk, so an interrupted download continues where it stopped; requests use short timeouts and several retry rounds. Files are then packed into one zip per hospital.
- **One analysis table** (`scripts/02`): all patients merged into a single Parquet file (1,552,210 rows × 44 columns, 16.5 MB).
- **Exploratory analysis** (`scripts/03`) of size, missingness, label balance and onset timing.

| | Hospital A | Hospital B | Total |
|---|:---:|:---:|:---:|
| Patients | 20,336 | 20,000 | **40,336** |
| Hourly records | 790,215 | 761,995 | **1,552,210** |
| Septic patients | 8.8% | 5.7% | **7.3%** |

Only **1.8%** of hours carry a positive label, the median onset is at ICU hour 34, and 14.5% of septic patients develop sepsis within their first 6 hours, leaving almost no history to learn from.

![Missing data by variable](reports/figures/readme/missingness.png)

### 2. Evaluation design (before any model)

- **Official utility metric**, re-implemented as a vectorized NumPy computation and verified against a line-by-line port of the challenge's reference code on thousands of random patients. Vectorizing made it **31× faster** (191 s → 6 s), which made threshold search practical.

  | Alarm timing relative to sepsis onset | Reward |
  |---|---|
  | More than 12 h before | small penalty (−0.05), treated like a false alarm |
  | 12 h → 6 h before | rises linearly to the maximum (+1) |
  | 6 h before → 3 h after | falls back to 0 |
  | Missed sepsis | penalty growing to −2 |
  | False alarm on a non-septic patient | −0.05 per hour |

- **Patient-level splits** (70/15/15, stratified by hospital and sepsis: 28,235 / 6,050 / 6,051 patients), stored in Git so every experiment uses the same patients.
- **External validation:** train on hospital A, test on hospital B, which the model has never seen.
- **Thresholds are chosen on the validation set only**, never on the test set.
- **Clinical baselines** (SIRS, a two-component qSOFA, shock index) to set the bar. Thresholds tuned on hospital A made SIRS alarm in 26% of hospital B's hours, pushing its utility below zero: thresholds do not transfer across hospitals.

### 3. Feature engineering

194 hourly features (`src/sepsisai/features.py`), each computed **only from data up to that hour**:

| Group | Count | Examples |
|---|:---:|---|
| Last observed value | 34 | heart rate, lactate, platelets (forward-filled) |
| Measurement history | 94 | hours since last measured, number of measurements, measurement rate |
| Vital-sign trends | 48 | 6 h mean / std / min / max, 6 h change, deviation from the patient's own mean |
| Lab changes | 5 | change between the last two lactate, creatinine, platelet, WBC, bilirubin results |
| Clinical scores | 7 | shock index, pulse pressure, BUN/creatinine, SIRS, qSOFA, SOFA-lite, 24 h SOFA rise (Sepsis-3) |
| Demographics & admission | 6 | age, sex, ICU unit, time from hospital to ICU admission, hours in ICU |

**Leakage tests** (`tests/test_features.py`) recompute features on records truncated at hour *t* and check that hour *t* is unchanged, and that patients never influence each other.

A single-feature analysis exposed a trap: measurement **counts** looked like the strongest signals, but the hour index alone reaches AUROC 0.638, because counts grow with length of stay. Dividing by elapsed time leaves genuine signal only for **FiO2, pH, PaCO2 and lactate**: blood gases, oxygen support and the lactate test ordered when sepsis is suspected.

### 4. Gradient boosting and baselines

- **Logistic regression** (median imputation, standardization, L2) as a linear reference.
- **LightGBM** (learning rate 0.05, 63 leaves, feature and row subsampling, early stopping on validation AUPRC). Trains in about 40 seconds on a laptop CPU.
- **LightGBM without time features** (hours in ICU and measurement counts removed) to measure reliance on length of stay.

Three setups (internal, A → A, A → B) separate two effects: the **hospital** change and the **smaller training set**. The same A-trained model loses 0.16 utility between A and B, while halving the data costs only about 0.03.

![Same model, same hospital vs. unseen hospital](reports/figures/readme/hospital_shift.png)

### 5. Deep sequence models

Instead of hand-crafted features, each hour is represented by **109 raw inputs**: last value, an "observed this hour" mask, and log time since last measurement for 34 variables (in the spirit of GRU-D), plus 7 static inputs.

| Model | Architecture |
|---|---|
| **GRU** | linear embedding (128) → 2-layer unidirectional GRU (128) → per-hour logit |
| **Causal Transformer** | linear embedding (64) + learned positions → 2 encoder layers, 4 heads, causal attention mask → per-hour logit |

Training: per-hour weighted binary cross-entropy, AdamW, length-bucketed batches, gradient clipping, early stopping on validation AUPRC. About 10 minutes per model on CPU. Tests check that both models are causal: changing future hours, or padding, never changes earlier outputs.

**Result:** neither beats LightGBM on the same hospitals (0.365–0.369 vs. 0.451), and a LightGBM + GRU blend did not help (0.422). Feature engineering still matters at this data size.

### 6. Explainability: finding the shortcut

Exact **TreeSHAP** values (LightGBM's native implementation) for 60,000 random test hours and every alarm hour.

![SHAP feature importance](reports/figures/readme/shap.png)

The strongest genuine signal is **when** a test was last ordered: a recent FiO2 or lactate measurement raises the risk. In effect the model reads the clinicians' suspicion. But "hours in ICU" was the single largest reason for **40% of the full model's alarms**, which led to a closer look at the data:

![Share of septic patients among those still recorded](reports/figures/readme/shortcut.png)

- Septic patients' records **end at most ~3 hours after sepsis onset** (exactly 3 h for 64% of them, 2 h for 27%), which is exactly where the utility window ends.
- **99.4% of non-septic stays are shorter than 60 hours.**
- So **83% of patients still recorded at hour 72 are septic**, and "being in the ICU for a long time" becomes a strong signal.

This is not leakage (the model cannot see when a record will end), but it is a property of how the dataset was built and would not hold in a real ICU. The model without time features alarms for clinically meaningful reasons instead (FiO2 and lactate measurement, temperature, SIRS) at a cost of 0.03 utility. The ablation's small score drop hid this; only looking at individual alarms revealed it.

### 7. Alarm burden

Utility counts hours, but nurses hear **alarms**. Clinically oriented metrics were added: share of septic patients alarmed in the ideal window, share of non-septic patients who get any false alarm, and new alarms per patient-day.

<table>
<tr>
<td width="55%"><img src="reports/figures/readme/alarms.png" alt="Alarm trade-off"></td>
<td width="45%">

| Rule (internal test) | Utility | Caught in window | False-alarmed patients | New alarms / day |
|---|:---:|:---:|:---:|:---:|
| Raw score | 0.451 | 82% | 30% | 0.47 |
| **3 h average** | **0.450** | 80% | 28% | **0.33** |
| 3 h in a row | 0.438 | 80% | 28% | 0.32 |
| False alarms ≤ 20% | 0.407 | 72% | 19% | 0.32 |
| False alarms ≤ 10% | 0.321 | 56% | 9% | 0.19 |

Smoothing the score over 3 hours merges flickering alarms: **29% fewer alarms at the same utility**. Capping false alarms has a real cost in missed patients, and that choice belongs to clinicians.

</td>
</tr>
</table>

### 8. Robustness

- **Patient-level, paired bootstrap** (1,000 resamples): every score gets a 95% CI, and model differences are tested on the same resampled patients.
- **Multiple seeds:** A-trained LightGBM models and the Transformer were retrained with three seeds (42, 7, 123).

| On unseen hospital B | Mean of 3 seeds | Seed range | Std |
|---|:---:|:---:|:---:|
| LightGBM | 0.268 | 0.258–0.283 | 0.013 |
| Causal Transformer | 0.268 | 0.263–0.272 | 0.005 |
| LightGBM (no time features) | 0.227 | 0.209–0.240 | 0.016 |

A single run had suggested that the Transformer generalizes better (0.272 vs. 0.262). With CIs and seeds the difference is **not distinguishable** (+0.010 [−0.007, +0.026]). The Transformer does lose significantly less when changing hospitals, but only because it starts lower on hospital A.

### 9. Measuring the shortcut's impact

Stage 6 found the shortcut; this stage measures how much of every score above it explains (`scripts/17`, report: [`09_kisayol_etkisi.md`](reports/09_kisayol_etkisi.md)). The trained models are left unchanged; only the evaluation changes:

1. **Time horizon:** only each patient's first *H* hours are evaluated (24, 36, 48, 60 h and the full record), with the threshold re-tuned on the validation set's same horizon. Within the first 48 hours non-septic patients are still recorded, so the shortcut cannot act (grey band below).
2. **Time-stratified AUROC:** discrimination is measured among hours of the same ICU-time band, which neutralizes "how long has this patient been here". A score that only knows the hour serves as reference.
3. **Paired bootstrap** (1,000 resamples) at the 48 h horizon.

![Utility by evaluated horizon](reports/figures/readme/truncation_horizon.png)

| First 48 h | Internal test | A → B |
|---|:---:|:---:|
| LightGBM | 0.234 <sub>[0.174–0.288]</sub> | 0.012 <sub>[−0.017–0.042]</sub> |
| LightGBM (no time features) | 0.212 <sub>[0.141–0.269]</sub> | **0.049** <sub>[0.020–0.076]</sub> |
| Causal Transformer | 0.102 <sub>[0.049–0.147]</sub> | 0.024 <sub>[−0.006–0.051]</sub> |
| GRU | 0.162 <sub>[0.105–0.215]</sub> | −0.027 <sub>[−0.056–0.002]</sub> |
| SIRS (clinical rule) | 0.008 <sub>[−0.005–0.023]</sub> | 0.023 <sub>[0.014–0.035]</sub> |

![AUROC within ICU-hour bands](reports/figures/readme/truncation_stratified.png)

What this shows:

- **About half of the internal score comes from the evaluation setup.** LightGBM drops from 0.451 to 0.234. Not all of it is the model's shortcut: SIRS, which knows nothing about time, also jumps from 0.008 to 0.083 on full records, because after hour 60 almost only septic patients remain and nearly any late alarm counts as correct.
- **The physiological signal is real.** With time held constant, LightGBM's AUROC is 0.79–0.84 in every band of the first 48 hours, while "hour only" sits at 0.48–0.56. What is hard is the *timing* that utility rewards, especially for patients who become septic soon after admission.
- **On an unseen hospital, the honest score is close to the clinical rule.** In hospital B's first 48 hours, LightGBM is not distinguishable from SIRS (−0.012 [−0.041, +0.018]); almost all of its 0.262 full-record score comes after hour 60.
- **A single-seed result that did not survive.** On B's first 48 hours the seed-42 model *without* time features looked significantly better than the full model (+0.037 [+0.022, +0.053]). Stage 10 retrained both with three seeds and the difference was not consistent: bootstrap intervals capture test-patient randomness, not training randomness.

### 10. Training without the shortcut

If the shortcut were the reason models fail on hospital B, models that *cannot* learn it should transfer better. Four LightGBM variants were trained with three seeds each (`scripts/19`, report: [`10_kisayolsuz_egitim.md`](reports/10_kisayolsuz_egitim.md)):

| Variant | Features | Training data |
|---|---|---|
| Full records, all features (current) | 194 | full records |
| Full records, no time features | 168 (no ICU hours, no measurement counts) | full records |
| **Trained on first 48 h** | 194 | only each patient's first 48 hours |
| **Trained on first 48 h, no time features** | 168 | only each patient's first 48 hours |

Models trained on the first 48 hours never see the late hours where almost only septic patients remain, so they cannot learn the shortcut (early stopping also uses the validation set's first 48 hours).

![Shortcut-free training](reports/figures/readme/shortcut_free.png)

| First 48 h, mean ± std of 3 seeds | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|
| Full records, all features (current) | 0.220 ± 0.012 | 0.172 ± 0.009 | 0.027 ± 0.024 |
| Full records, no time features | 0.202 ± 0.014 | 0.149 ± 0.012 | 0.036 ± 0.016 |
| Trained on first 48 h | 0.216 ± 0.016 | 0.149 ± 0.004 | 0.020 ± 0.010 |
| Trained on first 48 h, no time features | 0.201 ± 0.005 | 0.149 ± 0.015 | 0.009 ± 0.010 |
| SIRS (clinical rule) | 0.008 | 0.001 | 0.023 |

What this shows:

- **Removing the shortcut does not fix transfer.** On hospital B every variant stays at the level of the clinical rule, and the differences between them are no larger than the seed-to-seed variation. The difficulty on B is most likely the difference between the hospitals themselves (patient mix, measurement habits; EtCO2 is never measured in A), not the record-length shortcut.
- **On the same hospital, it is almost free.** The model trained on the first 48 hours matches the current model internally (0.216 vs. 0.220) while relying less on time: the share of time features in SHAP drops from 9.1% to 6.7% and "hours in ICU" leaves the top five, replaced by BUN, creatinine and the shock index. That makes it the more defensible candidate for real use.
- **Single-seed results can mislead.** A seed-42 bootstrap said "trained on first 48 h" was significantly better on B (+0.020 [+0.003, +0.036]); averaged over seeds the order reverses (0.020 vs. 0.027).

This negative result points the next step towards **hospital adaptation**: using a small amount of data from the new hospital to re-tune thresholds or fine-tune the model.

### 11. Hospital adaptation

If the model cannot simply be carried to a new hospital, how much data from that hospital fixes it? (`scripts/21`, report: [`11_hastaneye_uyarlama.md`](reports/11_hastaneye_uyarlama.md))

- Hospital B's 20,000 patients were split in half, stratified by sepsis: an **adaptation pool** and a **B test set** of 10,000 patients that no adaptation step ever touches (`splits/hospital_b_adaptation.csv`).
- Samples of **250, 500, 1,000, 2,500, 5,000 and 10,000** patients were drawn from the pool; each size was repeated **5 times** with different patients.
- Starting point: the A-trained "first 48 h" LightGBM from stage 10. All training, threshold selection and evaluation use each patient's first 48 hours.

| Strategy | What it does |
|---|---|
| No adaptation | A model with the threshold chosen on A's validation set (today's situation) |
| Threshold only | Same A model; the threshold is re-tuned on the B sample. The model does not change |
| **Fine-tuning** | 100 extra trees are added to the A model using 70% of the B sample (learning rate 0.02); threshold tuned on the other 30% |
| B-only model | A is ignored; a new model is trained on 70% of the B sample; threshold tuned on the other 30% |
| SIRS | Clinical rule with its threshold tuned on the B sample |

![Hospital adaptation](reports/figures/readme/adaptation.png)

| Utility on B test (first 48 h), mean ± std of 5 repeats | 250 | 1,000 | 2,500 | 5,000 | 10,000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Septic patients in the sample (mean) | 10 | 37 | 94 | 190 | 375 |
| No adaptation | 0.023 | 0.023 | 0.023 | 0.023 | 0.023 |
| Threshold only | 0.011 ± 0.015 | 0.014 ± 0.009 | 0.018 ± 0.011 | 0.022 ± 0.001 | 0.021 ± 0.000 |
| **Fine-tuning** | 0.025 ± 0.062 | 0.075 ± 0.041 | 0.068 ± 0.047 | **0.134 ± 0.007** | **0.173 ± 0.020** |
| B-only model | −0.017 ± 0.045 | 0.019 ± 0.053 | 0.053 ± 0.029 | 0.112 ± 0.018 | 0.139 ± 0.021 |
| SIRS (threshold tuned on B) | 0.008 ± 0.009 | 0.008 ± 0.009 | 0.011 ± 0.008 | 0.015 ± 0.000 | 0.015 ± 0.000 |

What this shows:

- **Re-tuning the threshold alone does nothing.** Whatever the sample size, it stays at 0.011–0.022. The problem is not where the alarm line is drawn but how the model *ranks* patients: the A model's AUROC on B is 0.709.
- **Fine-tuning works, given enough data.** From 5,000 B patients (about 190 septic) it is consistent across repeats at **0.134 ± 0.007**, and with 10,000 it reaches **0.173**, above the same model's score on its own hospital (0.149). In the first repeat the gain over no adaptation is +0.132 [+0.094, +0.169].
- **Below ~2,500 patients the result depends on luck.** The fine-tuned score varies by ±0.04–0.06 between repeats and sometimes falls below the unadapted model, even though AUROC already rises from 0.709 to 0.742 with 250 patients. The likely bottleneck is choosing a threshold from a handful of septic patients.
- **Keeping A's knowledge helps.** Fine-tuning beats a model trained only on B at every size (0.173 vs. 0.139 at 10,000; B-only − fine-tuning = −0.047 [−0.077, −0.015]); with small samples a B-only model is worse than doing nothing.

**Practical takeaway:** this model should not be deployed in a new hospital as is, and adjusting only its alarm threshold is not enough. Fine-tuning it on roughly **5,000 local ICU patients (~190 with sepsis)** recovers performance at the level of its original hospital.

---

## Engineering challenges and lessons learned

| Problem | Solution | Lesson |
|---|---|---|
| Download of 40,000 files silently froze at 68% (no timeouts) | Per-file cache, short timeouts, retry rounds, cached file listing | Long jobs must be resumable |
| LightGBM's C++ core could not write to a path containing "Masaüstü" (Turkish characters) | Serialize models to strings and write them from Python | Non-ASCII paths break some native libraries on Windows |
| Measurement counts looked like the best features | Normalized by elapsed time; most of the signal vanished | Ask what a strong feature actually encodes |
| Removing time features barely lowered the score | SHAP on individual alarms showed 40% still relied on ICU time | Aggregate scores and per-prediction explanations can tell different stories |
| One run suggested "Transformer generalizes better" | Bootstrap CIs and three seeds: not distinguishable | Never conclude from a single run |
| Dashboard and report reported different "caught on time" rates (25% vs. 80%) | One shared definition across all code | One metric, one definition |
| A git commit with quotes in the message failed silently under PowerShell 5.1 | Commit messages written from a file (`git commit -F`) | Verify every commit with `git log` |

---

## Design decisions

| Decision | Why |
|---|---|
| Patient-level splits | Hours of the same patient in both train and test would let the model memorize patients |
| Official utility instead of accuracy | "Never alarm" scores 98% accuracy; utility rewards timely alarms |
| Train on A, test on B | Real deployment means a different hospital; this is the honest test |
| Causal features only, verified by tests | A real ICU model cannot see the future |
| Clinical rules first | A model is only "good" relative to what clinicians already use |
| A "no time features" model | Measures how much the model relies on length of stay |
| SHAP on every alarm | Scores alone don't say why a model works |
| Bootstrap + multiple seeds | Separates real 0.01-level differences from noise |
| Raw data and models kept out of Git | Data license (ODbL) and size; scripts rebuild everything |
| Splits kept in Git | Every experiment uses exactly the same patients |

---

## ICU dashboard

```bash
streamlit run app/panel.py
```

Opens at `http://localhost:8501` with three tabs:

| Tab | Content |
|---|---|
| 🩺 **Patient tracking** | Replays a held-out patient hour by hour: vital signs, risk score, alarms, true sepsis onset, and the SHAP reasons behind the risk at the selected hour. Switch the model (full / no time features), the alarm rule (raw / 3 h average) and the cohort (internal / hospital B); filter patients by outcome (caught on time, missed, false alarm...). |
| 📊 **Model comparison** | Scores of all models, alarm rules and summary charts |
| ℹ️ **About** | Data, methods, findings and limitations |

Steps 8, 10 and 13 of the pipeline must have been run first; if a file is missing, the dashboard says which script to run.

---

## Getting started

Python 3.10+ is enough; no GPU is needed and everything runs on a regular laptop.

```bash
git clone https://github.com/betulaltunyuva/SepsisAI.git
cd SepsisAI
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> [!TIP]
> If the project lives in a synced folder (OneDrive, Dropbox), create the virtual environment outside it; otherwise thousands of library files will be synced.

### Pipeline

Every script uses a fixed random seed and reproduces the same results.

<details>
<summary><b>Show all 22 steps</b></summary>

<br>

| Step | Command | What it does | Time |
|:---:|---|---|:---:|
| 1 | `python scripts/01_download_data.py` | Downloads ~40,000 patient files (resumable) | ~1 h |
| 2 | `python scripts/02_build_parquet.py` | Merges them into `data/processed/sepsis.parquet` | 1 min |
| 3 | `python scripts/03_eda.py` | Exploratory analysis → `reports/01_kesif_analizi.md` | 1 min |
| 4 | `python scripts/04_make_splits.py` | Patient-level splits → `splits/` | sec |
| 5 | `python scripts/05_baselines.py` | Clinical-rule baselines → `reports/02_degerlendirme.md` | sec |
| 6 | `python scripts/06_build_features.py` | 194 hourly features → `data/processed/features.parquet` | 1 min |
| 7 | `python scripts/07_feature_signal.py` | Single-feature signal → `reports/03_ozellikler.md` | 2 min |
| 8 | `python scripts/08_train_models.py` | Logistic regression and LightGBM in three setups | 7 min |
| 9 | `python scripts/09_report_models.py` | → `reports/04_modeller.md` | sec |
| 10 | `python scripts/10_train_deep.py` | GRU and causal Transformer | 35 min |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_derin_ogrenme.md` | sec |
| 12 | `python scripts/12_explain_shap.py` | SHAP → `reports/06_aciklanabilirlik.md` | 3 min |
| 13 | `python scripts/13_alarm_policy.py` | Alarm rules → `reports/06_alarm_dengesi.md` | 3 min |
| 14 | `python scripts/14_robustness.py` | Seeds and bootstrap confidence intervals | 30 min |
| 15 | `python scripts/15_final_report.py` | Final report → `reports/08_sonuclar.md` | sec |
| 16 | `python scripts/16_readme_figures.py` | README figures (EN/TR) → `reports/figures/readme/` | 2 min |
| 17 | `python scripts/17_truncation_robust.py` | Shortcut impact: horizons, time-stratified AUROC, bootstrap | 3 min |
| 18 | `python scripts/18_report_truncation.py` | → `reports/09_kisayol_etkisi.md` | sec |
| 19 | `python scripts/19_shortcut_free_training.py` | Shortcut-free LightGBM variants, 3 seeds, 2 setups | 18 min |
| 20 | `python scripts/20_report_shortcut_free.py` | → `reports/10_kisayolsuz_egitim.md` | sec |
| 21 | `python scripts/21_hospital_adaptation.py` | Hospital adaptation: 4 strategies × 6 sample sizes × 5 repeats | 6 min |
| 22 | `python scripts/22_report_adaptation.py` | → `reports/11_hastaneye_uyarlama.md` | sec |

Step 16 uses the results of steps 13, 14, 17, 19 and 21.

</details>

### Tests

```bash
pytest tests
```

The 29 tests check that:
- the vectorized utility metric matches the official PhysioNet reference code exactly
- features and sequence models (GRU, Transformer) never use future data or other patients' data
- bootstrap confidence intervals are consistent
- the dashboard starts without errors (skipped when the data is not present)

---

## Project structure

```
SepsisAI/
├── app/panel.py              Streamlit ICU dashboard
├── scripts/                  pipeline steps, run in order (01–22)
├── src/sepsisai/
│   ├── config.py             paths, variable lists, seed
│   ├── features.py           194 causal features + readable labels (TR/EN)
│   ├── sequences.py          patient sequences for deep models
│   ├── deep.py               GRU and causal Transformer
│   ├── deep_training.py      training loop for sequence models
│   ├── modeling.py           LightGBM training/loading, SHAP
│   ├── metrics.py            utility metric, alarm-burden metrics
│   └── stats.py              bootstrap confidence intervals
├── tests/                    29 tests
├── reports/                  11 reports (Turkish), figures, result files
├── splits/                   patient-level splits (same patients in every experiment)
├── paper/                    research paper draft (English)
├── PROJE_DURUMU.md           project log, decisions and roadmap (Turkish)
└── data/, models/            data and trained models (not in Git; rebuilt by the scripts)
```

### Tech stack

| Area | Tools |
|---|---|
| Data | pandas, NumPy, PyArrow (Parquet) |
| Machine learning | scikit-learn, LightGBM |
| Deep learning | PyTorch (GRU, Transformer) |
| Explainability | TreeSHAP (LightGBM) |
| Visualization & UI | Matplotlib, Seaborn, Plotly, Streamlit |
| Testing | pytest, Streamlit AppTest |

---

## Reports

Detailed reports are written in Turkish.

| | Report | Content |
|:---:|---|---|
| 1 | [Exploratory analysis](reports/01_kesif_analizi.md) | Size, missing data, sepsis onset |
| 2 | [Evaluation design](reports/02_degerlendirme.md) | Utility metric, splits, clinical rules |
| 3 | [Feature engineering](reports/03_ozellikler.md) | 194 features and their signal |
| 4 | [LightGBM & logistic regression](reports/04_modeller.md) | First models, hospital shift |
| 5 | [GRU & Transformer](reports/05_derin_ogrenme.md) | Models learning from raw sequences |
| 6 | [Explainability](reports/06_aciklanabilirlik.md) · [Alarm burden](reports/06_alarm_dengesi.md) | SHAP, the shortcut, alarm rules |
| 8 | [**Results**](reports/08_sonuclar.md) | Confidence intervals, comparisons, limitations |
| 9 | [**Shortcut impact**](reports/09_kisayol_etkisi.md) | Time horizons, time-stratified AUROC, honest scores |
| 10 | [**Shortcut-free training**](reports/10_kisayolsuz_egitim.md) | Four LightGBM variants, 3 seeds, transfer to hospital B |
| 11 | [**Hospital adaptation**](reports/11_hastaneye_uyarlama.md) | Threshold, fine-tuning, B-only model; how much local data is needed |
| 📝 | [**Paper draft (English)**](paper/SepsisAI_paper.md) | All findings written up as a short research paper |
| | [**Project log & roadmap**](PROJE_DURUMU.md) | What was done, decisions, next steps |

---

## Limitations

- **Two hospitals only:** external validation uses a single unseen hospital (B).
- **Record truncation:** full-record scores are optimistic. On the first 48 hours LightGBM scores 0.234 instead of 0.451, and on the unseen hospital it is not distinguishable from SIRS ([stage 9](#9-measuring-the-shortcuts-impact)).
- **A new hospital needs local data:** without adaptation, no model is clearly better than SIRS on hospital B's first 48 hours ([stage 10](#10-training-without-the-shortcut)); fine-tuning needs about 5,000 local patients to be reliable ([stage 11](#11-hospital-adaptation)), and only one new hospital was tested.
- **Label definition:** `SepsisLabel` comes from a retrospective application of Sepsis-3 criteria, not from the bedside diagnosis time.
- **Early first alarms:** 57% of septic patients get their first alarm more than 12 hours before onset.
- **Limited tuning:** no systematic hyperparameter search.
- **Not prospective:** never evaluated in a live ICU with clinicians.

---

## Roadmap

- [x] **Truncation-robust evaluation:** time horizons and time-stratified AUROC ([stage 9](#9-measuring-the-shortcuts-impact))
- [x] **Train without the shortcut:** four variants, three seeds; it does not fix transfer ([stage 10](#10-training-without-the-shortcut))
- [x] **Hospital adaptation:** fine-tuning with ~5,000 local patients works; threshold re-tuning alone does not ([stage 11](#11-hospital-adaptation))
- [ ] ⭐ **Adaptation with less data:** steadier threshold selection (e.g. cross-validation), more conservative fine-tuning, and continual updating as local data accumulates
- [ ] **Better alarm timing:** a timing-aware loss or a time-to-event (survival) model to reduce very early alarms
- [ ] **Subgroup analysis:** performance by age, sex and ICU unit (fairness)
- [ ] **Calibration:** turn risk scores into reliable probabilities; add calibration curves and decision-curve analysis
- [ ] **Hyperparameter search** (Optuna) and seed ensembles
- [ ] **External validation on MIMIC-IV / eICU**
- [ ] **Dashboard:** live streaming simulation and plain-language explanations; a public demo with a small sample
- [ ] **CI:** run the test suite on every push with GitHub Actions

---

## Data and citation

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): 40,336 de-identified ICU patients from two hospitals, 40 hourly variables (8 vital signs, 26 laboratory values, 6 demographic/admission fields). The data is licensed under the **Open Data Commons Open Database License (ODbL)** and is not included in this repository; step 1 downloads it from PhysioNet.

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217.

---

## Developer

**Betül ALTUNYUVA**
