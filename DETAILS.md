<div align="center">

# 🩺 SepsisAI: the full details

Everything behind the short [README](README.md): all findings, result tables, the 17 analysis stages,
the dashboard, the full pipeline, the project structure, the reports and the roadmap.

**[✨ Highlights](#-highlights)** · **[📊 Results](#-results)** · **[🔍 The story](#-the-story-in-four-figures)** · **[🧠 How it works](#-how-it-works)** · **[🧪 What was built](#-what-was-built)** · **[🩺 Dashboard](#-icu-dashboard)** · **[🚀 Getting started](#-getting-started)** · **[🗂️ Structure](#️-project-structure)** · **[📄 Reports](#-reports)** · **[🗺️ Roadmap](#️-roadmap)**

</div>

> [!WARNING]
> This is an educational and research project. It must not be used for clinical decision-making.

---

## ✨ Highlights

| | Finding | Evidence |
|:---:|---|---|
| 🏆 | **ML clearly beats the clinical screening rule** | Complete records, same hospitals: LightGBM 0.451 vs. SIRS 0.083 utility; AUROC 0.852 vs. 0.642 (qSOFA, from the 2 components in the data: 0.018) |
| 🏥 | **A new hospital costs a lot** | Same A-trained model: 0.422 on hospital A, **0.262** on unseen hospital B |
| 🔍 | **SHAP revealed a dataset shortcut** | 83% of patients still recorded at hour 72 are septic; "hours in ICU" is the top reason for **40%** of alarms |
| 📉 | **Full-record scores are optimistic** | First 48 h: 0.451 → **0.234**; on hospital B 0.012, no better than SIRS (0.023); over ten seeds 0.215 ± 0.012 and 0.036 ± 0.030 |
| 🌍 | **The shortcut comes from how the dataset was prepared** | The same check finds nothing on PhysioNet 2012; in real eICU stays, even with a sepsis label, only a much weaker pattern (enrichment 3.3× vs. **11.5×**; septic records continue 64 h after the first label, not 9 h) |
| 🔎 | **A reusable check finds the shortcut without a model** | From labels and record lengths alone: time-only AUROC 0.70, verdict *likely*; suggests the first **49 h**, close to the 48 h chosen by hand |
| 🏆 | **The challenge winner uses the same shortcut** | Its submitted model ranks "hours in ICU" first (30% of gain); retrained on our splits: 0.443 → **0.224** in the first 48 h |
| 💓 | **...but the physiological signal is real** | With ICU time held constant, AUROC stays at **0.79–0.84**; "hour only" scores 0.48–0.56 |
| 🧪 | **Removing the shortcut does not fix transfer** | Four shortcut-free variants, 3 seeds: 0.009–0.036 on hospital B vs. 0.023 for SIRS |
| 🔧 | **Fine-tuning with local data does** | B's first 48 h: 0.023 → **0.134** (5,000 B patients) → **0.173** (10,000), above the model's home score (0.149) |
| 🎯 | **Calibrated at home, not in a new hospital** | Internal E/O 0.98; on hospital B 0.72 with slope 0.66. Local recalibration fixes the numbers but not the alarms (utility 0.023 → 0.021) |
| ⚖️ | **No age or sex gap; ICU type matters** | On hospital B: medical ICU 0.178 vs. 0.312 (unit not recorded) at equal AUROC; 46% vs. 20% of non-septic patients get an alarm |
| 🚦 | **Equal alarm burden per ICU unit, at no cost** | Per-unit thresholds from ~1,000 local patients: false-alarm spread 24 → **3** points on hospital B, utility 0.277 → 0.286 |
| 🔔 | **Fewer alarms at almost no cost** | 3-hour average: **−29%** new alarms, utility 0.451 → 0.450 |
| 📏 | **Claims are tested, not eyeballed** | Patient-level bootstrap + 3 seeds showed "Transformer beats LightGBM on B" was noise |
| 🎛️ | **Tuning does not change the conclusions** | 16 LightGBM settings: the fixed one ranked 11th of 16, but retraining the same setting moved utility as much as tuning did (up to ±0.04); the halving at 48 h and the hospital gap hold for every setting |
| 🧮 | **The main findings survive a strict correction** | Holm over all 128 comparisons: 40 of 71 "significant" differences hold (46 within their own report), including every main finding; three small gains do not |
| 🎲 | **On the new hospital, "seed luck" was training length** | Ten training seeds: 0.036 ± 0.030 on B's first 48 h (main model: 0.012; ensemble of ten: 0.054). The same ten models cut at 50 trees: **0.086 ± 0.005**, with nothing lost on hospital A (explored after the fact) |
| ✂️ | **A promising fix failed its confirmation test** | Shorter models, chosen by a rule on the training hospital, transferred better from A to B (0.036 → 0.073) but worse from B to A (0.043 → **0.006**, 8 of 10 seeds). The recommendation was withdrawn |

<details>
<summary><b>📋 All 30 findings with their evidence</b></summary>

<br>

| # | Finding | Evidence |
|:---:|---|---|
| 1 | Machine learning clearly beats the clinical rule | LightGBM 0.451 vs. SIRS 0.083 (internal); AUROC 0.852 vs. 0.642 |
| 2 | Hand-crafted features still win on this dataset | LightGBM − Transformer = −0.086 [−0.113, −0.060] (internal) |
| 3 | Moving to a new hospital costs 0.11–0.16 utility | Same A model: 0.422 on A vs. 0.262 on B; EtCO2 is never measured in hospital A |
| 4 | Transformer and LightGBM are **tied** on the unseen hospital | Difference +0.010 [−0.007, +0.026]; mean over 3 seeds 0.268 for both |
| 5 | On full records, the Transformer loses less when changing hospitals and is more stable | Drop 0.107 vs. 0.159 (difference +0.052 [+0.012, +0.091]); seed std 0.005 vs. 0.013 |
| 6 | The dataset contains a length-of-stay shortcut | 83% of patients recorded at hour 72 are septic; "hours in ICU" drives 40% of alarms |
| 7 | Smoothing the risk score reduces alarm fatigue | 3-hour average: −29% new alarms, utility 0.451 → 0.450 |
| 8 | Many first alarms come too early | 57% of septic patients get their first alarm more than 12 h before onset (what these alarms are: 29) |
| 9 | **Full-record scores are optimistic** | First 48 h: LightGBM 0.451 → 0.234 (internal); on hospital B 0.012, not distinguishable from SIRS (−0.012 [−0.041, +0.018]) |
| 10 | **The signal itself is real** | With time held constant, LightGBM's AUROC is 0.79–0.84 in every 12 h band of the first 48 h; "hour only" scores 0.48–0.56 |
| 11 | **Training without the shortcut does not fix transfer** | First 48 h on hospital B, mean of 3 seeds: 0.009–0.036 for four LightGBM variants vs. SIRS 0.023 |
| 12 | **Single-seed confidence intervals can mislead** | A seed-42 "significant" difference on hospital B (+0.037 [+0.022, +0.053]) did not hold across 3 seeds |
| 13 | **Fine-tuning with local data fixes transfer** | B's first 48 h: 0.023 → 0.134 ± 0.007 (5,000 B patients) → 0.173 ± 0.020 (10,000); re-tuning only the threshold: 0.011–0.022 |
| 14 | **About 5,000 patients (~190 septic) are needed** | Below 2,500 B patients the fine-tuned score varies by ±0.04–0.06 between repeats |
| 15 | **Well calibrated at home, miscalibrated elsewhere** | First 48 h E/O: 0.98 internal, 0.83 A → A, 0.72 [0.67, 0.79] A → B (slope 0.66); on B's full records E/O flips to 1.25 (shortcut) |
| 16 | **Recalibration fixes probabilities, not alarms** | Platt with 5,000 B patients: E/O 1.04 ± 0.06, slope 1.02; utility 0.021 ± 0.002 vs. 0.023 without adaptation |
| 17 | **No significant age or sex gap; ICU type matters on B** | Medical ICU 0.178 vs. 0.312 for unit not recorded (difference 0.134 [0.069, 0.199]) at equal AUROC, driven by false alarms (46% vs. 20%) |
| 18 | **The ICU unit fields are not the main cause** | Without them: overall utility unchanged (A → B 0.268 → 0.255, within seed noise), false alarms shift from medical to surgical ICU, unit gap 0.115 → 0.093; a seed-42 "significant" gain did not replicate |
| 19 | **Equalizing false alarms per unit balances the burden** | Thresholds that give each ICU type the same false-alarm rate, chosen on B data: spread 24 → 3 points, utility not lower (+0.013 [0.003, 0.022], not significant after correction); utility-maximizing per-unit thresholds do not help, and thresholds from hospital A backfire |
| 20 | **The challenge-winning method relies on the same shortcut** | Re-implemented (258/258 alarms match the team's own output) and retrained: ICULOS drives 57% of its alarms, 0.443 → 0.224 in the first 48 h; on B's first 48 h it keeps more signal than our models (0.085 vs. 0.012, +0.070 [0.050, 0.091]) |
| 21 | **The shortcut can be found without a model** | A model-free check (time-only AUROC 0.70, enrichment 11.5×, 90% of septic records stop ≤ 9 h after the first positive label) flags both hospitals; median stay (38 vs. 39 h) would miss it; suggested horizon 49 h. On the first 48 h: AUROC 0.57, verdict *possible* |
| 22 | **The shortcut is specific to how PhysioNet 2019 was prepared** | The same check on PhysioNet 2012 (records cut at 48 h): nothing (enrichment 1.0×); on real eICU stays (2,507, 126 deaths): out-of-sample time-only AUROC 0.45–0.57 vs. 0.70, enrichment 2.4× vs. 11.5×; with a Sepsis-3-style eICU label: enrichment 3.3×, septic records continue 64 h after the first label (PhysioNet 2019: 9 h) |
| 23 | **Net benefit is higher than the default strategies at home, less clearly on a new hospital** | Decision curves, first 48 h: net benefit above alarm-on-every-hour and no-alarms for thresholds 0.5–7.5% internally, only 0.75–4% on hospital B; SIRS ≥ 2 is useful only below ~2% |
| 24 | **Hyperparameter tuning does not change the conclusions** | 16 LightGBM settings: the fixed one ranked 11th on validation; under equal training the tuned one scored +0.024 internally (first 48 h), but retraining the fixed setting alone moved utility by −0.044 internally and +0.038 on hospital B; tuned − retrained on B +0.001 |
| 25 | **The main findings survive a correction for multiple comparisons** | Holm: 46 of 71 significant differences hold within their report, 40 over all 128 comparisons; not the utility gain from equal-false-alarm thresholds (adjusted p 0.087), the age gap in AUROC on B (1.0) or the gain from tuning (0.256). Two that hold did not replicate across seeds |
| 26 | **Much of the seed variation on hospital B is training length** | Ten seeds: internal 0.439 ± 0.008 (main model 0.451, the highest of ten); B's first 48 h 0.036 ± 0.030. Ensemble − average single model: +0.019 internally, +0.018 on B (both hold after Holm); ensemble − SIRS on B +0.030 [0.008, 0.051]. Cut at 50 trees the same models score 0.086 ± 0.005 on B and 0.173 ± 0.013 on A; at 200 trees 0.017 ± 0.007 and 0.162 ± 0.002 |
| 27 | **From A to B, shorter models transfer better, and hospital A's data can choose them** | One-standard-error rule on validation AUPRC, committed before testing: 10–30 trees instead of 69–284. B's first 48 h 0.036 ± 0.030 → 0.073 ± 0.009 (+0.037 [0.024, 0.050], holds after Holm); internal 0.215 → 0.169 (−0.047 [−0.063, −0.031]). Fine-tuning with 5,000 local patients is still better (0.134). Does not hold from B to A (28) |
| 28 | **The shorter-model rule fails in the other direction; weak transfer holds in both** | Same rule, main comparison fixed before training: on A's first 48 h, models trained on B go from 0.043 ± 0.015 to 0.006 ± 0.032 (−0.037 [−0.045, −0.028], holds after Holm). At home (B) the same models score 0.272 ± 0.013 |
| 29 | **Early alarms mark sicker patients, not approaching sepsis** | More than 12 h before onset, first 48 ICU hours, same ICU hour: in alarm 3.47 [3.01, 3.99] times as often as never-septic patients at home, 2.35 [2.11, 2.64] in a new hospital, but no more often 12–24 h before onset than over 48 h before. After hour 60 almost everyone is in alarm (shortcut). Waiting for a rise in risk did not help; no rule did much better than a higher threshold |
| 30 | **The records hold only a weak signal of when sepsis starts** | Model trained only on patients who become septic, within 12 h of onset vs. earlier, same ICU hour: AUROC 0.60 [0.56, 0.64] at home, 0.57 [0.54, 0.60] in a new hospital; admission data alone 0.56. Adding it to the alarm did not reduce too-early alarms, so no full time-to-onset model was trained |

</details>

---

## 📊 Results

<p align="center">
  <img src="reports/figures/readme/results.png" alt="Normalized utility of all models with 95% confidence intervals" width="760">
</p>

The metric is the official **normalized utility** of the [PhysioNet/CinC Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/). It rewards alarms raised 12 to 6 hours before sepsis onset, gives less credit to late alarms, penalizes missed sepsis heavily and false alarms lightly. **1** is perfect timing; **0** is what you get by never raising an alarm.

| Model | Internal test | A → A | A → B (unseen hospital) |
|---|:---:|:---:|:---:|
| 🌳 **LightGBM** (194 features) | **0.451** <sub>[0.414–0.489]</sub> | **0.422** <sub>[0.374–0.468]</sub> | 0.262 <sub>[0.237–0.290]</sub> |
| 🌳 LightGBM (no time features) | 0.419 <sub>[0.378–0.458]</sub> | 0.364 <sub>[0.319–0.414]</sub> | 0.240 <sub>[0.215–0.264]</sub> |
| 🧠 Causal Transformer | 0.365 <sub>[0.324–0.401]</sub> | 0.380 <sub>[0.329–0.426]</sub> | **0.272** <sub>[0.245–0.299]</sub> |
| 🧠 GRU | 0.369 <sub>[0.328–0.408]</sub> | 0.325 <sub>[0.269–0.373]</sub> | 0.164 <sub>[0.137–0.191]</sub> |
| 📈 Logistic regression | 0.322 | 0.357 | 0.238 |
| 🩺 SIRS (clinical rule) | 0.083 | 0.053 | −0.014 |

<sub>Brackets: 95% patient-level bootstrap confidence interval (1,000 resamples). <b>Internal:</b> both hospitals mixed, patient-level 70/15/15 split. <b>A → A / A → B:</b> trained on hospital A only, evaluated on A's held-out patients and on all of hospital B. The challenge's winning score (~0.36) came from a hidden test set with a third hospital, so it is not directly comparable.</sub>

> [!IMPORTANT]
> These are **full-record** scores, the standard way this dataset is evaluated. Because of the record-length shortcut they are optimistic: on each patient's first 48 hours LightGBM scores **0.234** internally and **0.012** on hospital B. The next section shows why.

---

## 🔍 The story in four figures

<table>
  <tr>
    <td width="50%"><img src="reports/figures/readme/story_1_shortcut.png" width="410" alt="Share of septic patients among those still recorded, by ICU hour"></td>
    <td width="50%"><img src="reports/figures/readme/story_2_impact.png" width="410" alt="Utility by evaluated time horizon"></td>
  </tr>
  <tr>
    <td align="center"><b>① The shortcut</b><br><sub>Septic records end ~3 h after onset, non-septic stays are short:<br>by hour 72, <b>83%</b> of the remaining patients are septic.</sub></td>
    <td align="center"><b>② Its impact</b><br><sub>Scoring only the first 48 h, where the shortcut cannot act,<br>halves the score (<b>0.451 → 0.234</b>).</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="reports/figures/readme/story_3_negative.png" width="410" alt="Four shortcut-free LightGBM variants on the first 48 hours"></td>
    <td width="50%"><img src="reports/figures/readme/story_4_adaptation.png" width="410" alt="Hospital adaptation: utility by number of hospital B patients used"></td>
  </tr>
  <tr>
    <td align="center"><b>③ A fix that failed</b><br><sub>Models that cannot learn the shortcut still stay at the<br>clinical-rule level on the unseen hospital.</sub></td>
    <td align="center"><b>④ What works</b><br><sub>Fine-tuning on ~5,000 local patients lifts B's score<br>from <b>0.023 to 0.134</b>; threshold tuning alone does nothing.</sub></td>
  </tr>
</table>

<p align="center"><sub>Click any figure to open it at full size. Detailed versions are in <a href="#-what-was-built">What was built</a>; cards are made by <code>scripts/24_readme_story.py</code>.</sub></p>

---

## 🧠 How it works

```mermaid
flowchart LR
    subgraph D [" 📥 Data "]
        direction TB
        A["PhysioNet 2019<br/>40,336 patients"] --> B["One table<br/>1.55 M hours"]
        B --> C["Patient-level splits<br/>internal · A→A · A→B"]
    end
    subgraph M [" 🤖 Models "]
        direction TB
        F["🧮 194 causal features"] --> G["🌳 LightGBM"]
        E["📈 109 raw hourly inputs"] --> H["🧠 GRU · Transformer"]
    end
    subgraph V [" 📏 Evaluation "]
        direction TB
        I["Utility · bootstrap · 3 seeds"] --> J["🔍 SHAP → shortcut"]
        J --> K["First-48 h scores"]
        K --> L["🏥 Hospital adaptation"]
        L --> N["🎯 Calibration · subgroups"]
        N --> O["🏷️ ICU-unit test"]
        O --> P["🚦 Per-unit thresholds"]
    end
    D --> M --> V
    V --> Q(["🩺 ICU dashboard"])

    style D fill:#eef5fd,stroke:#2a78d6
    style M fill:#fdf1ea,stroke:#eb6834
    style V fill:#ebf8f2,stroke:#1baf7a
```

---

## 🧪 What was built

The project was developed in **fourteen stages**. Each stage has its own script(s), a written report and, where relevant, tests. Open a stage to read the details.

<details>
<summary><b>1 · 🗄️ Data pipeline</b>: resumable download of ~40,000 patient files, one 1.55 M-row table</summary>

<br>

- **Resumable downloader** (`scripts/01`): each patient file is cached on disk, so an interrupted download continues where it stopped; requests use short timeouts and several retry rounds.
- **One analysis table** (`scripts/02`): all patients merged into a single Parquet file (1,552,210 rows × 44 columns, 16.5 MB).
- **Exploratory analysis** (`scripts/03`) of size, missingness, label balance and onset timing.

| | Hospital A | Hospital B | Total |
|---|:---:|:---:|:---:|
| Patients | 20,336 | 20,000 | **40,336** |
| Hourly records | 790,215 | 761,995 | **1,552,210** |
| Septic patients | 8.8% | 5.7% | **7.3%** |

Only **1.8%** of hours carry a positive label, the median onset is at ICU hour 34, and 14.5% of septic patients develop sepsis within their first 6 hours, leaving almost no history to learn from. Most lab values are missing in more than 90% of hours:

<p align="center"><img src="reports/figures/readme/missingness.png" alt="Missing data by variable" width="520"></p>

</details>

<details>
<summary><b>2 · 📏 Evaluation design</b>: official metric, patient-level splits and clinical baselines, before any model</summary>

<br>

- **Official utility metric**, re-implemented as vectorized NumPy and verified against a line-by-line port of the challenge's reference code on thousands of random patients. **31× faster** (191 s → 6 s), which made threshold search practical.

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
- **Clinical baselines** (SIRS, a two-component qSOFA, shock index) set the bar. Thresholds tuned on hospital A made SIRS alarm in 26% of hospital B's hours, pushing its utility below zero: thresholds do not transfer across hospitals.

</details>

<details>
<summary><b>3 · 🧮 Feature engineering</b>: 194 hourly features, each computed only from the past</summary>

<br>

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

</details>

<details>
<summary><b>4 · 🌳 Gradient boosting</b>: LightGBM, and the cost of a new hospital</summary>

<br>

- **Logistic regression** (median imputation, standardization, L2) as a linear reference.
- **LightGBM** (learning rate 0.05, 63 leaves, feature and row subsampling, early stopping on validation AUPRC). Trains in about 40 seconds on a laptop CPU.
- **LightGBM without time features** (hours in ICU and measurement counts removed) to measure reliance on length of stay.

Three setups (internal, A → A, A → B) separate two effects: the **hospital** change and the **smaller training set**. The same A-trained model loses 0.16 utility between A and B, while halving the data costs only about 0.03.

<p align="center"><img src="reports/figures/readme/hospital_shift.png" alt="Same model, same hospital vs. unseen hospital" width="620"></p>

</details>

<details>
<summary><b>5 · 🧠 Deep sequence models</b>: GRU and a causal Transformer on raw hourly data</summary>

<br>

Instead of hand-crafted features, each hour is represented by **109 raw inputs**: last value, an "observed this hour" mask, and log time since last measurement for 34 variables (in the spirit of GRU-D), plus 7 static inputs.

| Model | Architecture |
|---|---|
| **GRU** | linear embedding (128) → 2-layer unidirectional GRU (128) → per-hour logit |
| **Causal Transformer** | linear embedding (64) + learned positions → 2 encoder layers, 4 heads, causal attention mask → per-hour logit |

Training: per-hour weighted binary cross-entropy, AdamW, length-bucketed batches, gradient clipping, early stopping on validation AUPRC; about 10 minutes per model on CPU. Tests check that both models are causal: changing future hours, or padding, never changes earlier outputs.

**Result:** neither beats LightGBM on the same hospitals (0.365–0.369 vs. 0.451), and a LightGBM + GRU blend did not help (0.422). Feature engineering still matters at this data size.

</details>

<details>
<summary><b>6 · 🔍 Explainability</b>: SHAP on every alarm, and the shortcut it revealed</summary>

<br>

Exact **TreeSHAP** values (LightGBM's native implementation) for 60,000 random test hours and every alarm hour.

<p align="center"><img src="reports/figures/readme/shap.png" alt="SHAP feature importance" width="560"></p>

The strongest genuine signal is **when** a test was last ordered: a recent FiO2 or lactate measurement raises the risk. In effect the model reads the clinicians' suspicion. But "hours in ICU" was the single largest reason for **40% of the full model's alarms**, which led to a closer look at the data:

<p align="center"><img src="reports/figures/readme/shortcut.png" alt="Share of septic patients among those still recorded" width="620"></p>

- Septic patients' records **end at most ~3 hours after sepsis onset** (exactly 3 h for 64% of them, 2 h for 27%), which is exactly where the utility window ends.
- **99.4% of non-septic stays are shorter than 60 hours.**
- So **83% of patients still recorded at hour 72 are septic**, and "being in the ICU for a long time" becomes a strong signal.

This is not leakage (the model cannot see when a record will end), but it is a property of how the dataset was built and would not hold in a real ICU. The model without time features alarms for clinically meaningful reasons instead (FiO2 and lactate measurement, temperature, SIRS) at a cost of 0.03 utility. The ablation's small score drop hid this; only looking at individual alarms revealed it.

</details>

<details>
<summary><b>7 · 🔔 Alarm burden</b>: what nurses actually hear</summary>

<br>

Utility counts hours, but nurses hear **alarms**. Clinically oriented metrics were added: share of septic patients alarmed in the ideal window, share of non-septic patients who get any false alarm, and new alarms per patient-day.

<table>
<tr>
<td width="45%"><img src="reports/figures/readme/alarms.png" alt="Alarm trade-off"></td>
<td width="55%">

| Rule (internal) | Utility | Caught | False-alarmed | Alarms / day |
|---|:---:|:---:|:---:|:---:|
| Raw score | 0.451 | 82% | 30% | 0.47 |
| **3 h average** | **0.450** | 80% | 28% | **0.33** |
| 3 h in a row | 0.438 | 80% | 28% | 0.32 |
| False alarms ≤ 20% | 0.407 | 72% | 19% | 0.32 |
| False alarms ≤ 10% | 0.321 | 56% | 9% | 0.19 |

</td>
</tr>
</table>

Smoothing the score over 3 hours merges flickering alarms: **29% fewer alarms at the same utility**. Capping false alarms has a real cost in missed patients, and that choice belongs to clinicians. 57% of septic patients get their first alarm more than 12 hours before onset.

</details>

<details>
<summary><b>8 · 📐 Robustness</b>: bootstrap confidence intervals and multiple seeds</summary>

<br>

- **Patient-level, paired bootstrap** (1,000 resamples): every score gets a 95% CI, and model differences are tested on the same resampled patients.
- **Multiple seeds:** A-trained LightGBM models and the Transformer were retrained with three seeds (42, 7, 123).

| On unseen hospital B | Mean of 3 seeds | Seed range | Std |
|---|:---:|:---:|:---:|
| LightGBM | 0.268 | 0.258–0.283 | 0.013 |
| Causal Transformer | 0.268 | 0.263–0.272 | 0.005 |
| LightGBM (no time features) | 0.227 | 0.209–0.240 | 0.016 |

A single run had suggested that the Transformer generalizes better (0.272 vs. 0.262). With CIs and seeds the difference is **not distinguishable** (+0.010 [−0.007, +0.026]). The Transformer does lose significantly less when changing hospitals, but only because it starts lower on hospital A.

</details>

<details>
<summary><b>9 · 📉 Measuring the shortcut's impact</b>: first-48-hour scores and time-stratified AUROC</summary>

<br>

The trained models are left unchanged; only the evaluation changes (`scripts/17`, report: [`09_shortcut_impact.md`](reports/09_shortcut_impact.md)):

1. **Time horizon:** only each patient's first *H* hours are evaluated (24, 36, 48, 60 h and the full record), with the threshold re-tuned on the validation set's same horizon. Within the first 48 hours non-septic patients are still recorded, so the shortcut cannot act.
2. **Time-stratified AUROC:** discrimination is measured among hours of the same ICU-time band, which neutralizes "how long has this patient been here". A score that only knows the hour serves as reference.
3. **Paired bootstrap** (1,000 resamples) at the 48 h horizon.

<p align="center"><img src="reports/figures/readme/truncation_horizon.png" alt="Utility by evaluated horizon" width="680"></p>

| First 48 h | Internal test | A → B |
|---|:---:|:---:|
| LightGBM | 0.234 <sub>[0.174–0.288]</sub> | 0.012 <sub>[−0.017–0.042]</sub> |
| LightGBM (no time features) | 0.212 <sub>[0.141–0.269]</sub> | **0.049** <sub>[0.020–0.076]</sub> |
| Causal Transformer | 0.102 <sub>[0.049–0.147]</sub> | 0.024 <sub>[−0.006–0.051]</sub> |
| GRU | 0.162 <sub>[0.105–0.215]</sub> | −0.027 <sub>[−0.056–0.002]</sub> |
| SIRS (clinical rule) | 0.008 <sub>[−0.005–0.023]</sub> | 0.023 <sub>[0.014–0.035]</sub> |

<p align="center"><img src="reports/figures/readme/truncation_stratified.png" alt="AUROC within ICU-hour bands" width="680"></p>

- **About half of the internal score comes from the evaluation setup.** LightGBM drops from 0.451 to 0.234. Not all of it is the model's shortcut: SIRS, which knows nothing about time, also jumps from 0.008 to 0.083 on full records, because after hour 60 almost only septic patients remain and nearly any late alarm counts as correct.
- **The physiological signal is real.** With time held constant, LightGBM's AUROC is 0.79–0.84 in every band of the first 48 hours, while "hour only" sits at 0.48–0.56. What is hard is the *timing* that utility rewards, especially for patients who become septic soon after admission.
- **On an unseen hospital, the honest score is close to the clinical rule.** In hospital B's first 48 hours, LightGBM is not distinguishable from SIRS (−0.012 [−0.041, +0.018]); almost all of its 0.262 full-record score comes after hour 60. This is the main model; an ensemble of ten training seeds is slightly better than SIRS there (0.054 vs. 0.023, [report 21](reports/21_seed_ensemble.md)).
- **A single-seed result that did not survive.** The seed-42 model *without* time features looked significantly better on B (+0.037 [+0.022, +0.053]). Stage 10 retrained both with three seeds and the difference was not consistent: bootstrap intervals capture test-patient randomness, not training randomness.

</details>

<details>
<summary><b>10 · 🧪 Training without the shortcut</b>: four variants, three seeds, a negative result</summary>

<br>

If the shortcut were the reason models fail on hospital B, models that *cannot* learn it should transfer better. Four LightGBM variants were trained with three seeds each (`scripts/19`, report: [`10_shortcut_free_training.md`](reports/10_shortcut_free_training.md)). Models trained on the first 48 hours never see the late hours where almost only septic patients remain.

| First 48 h, mean ± std of 3 seeds | Features | Internal test | A → A | A → B |
|---|:---:|:---:|:---:|:---:|
| Full records, all features (current) | 194 | 0.220 ± 0.012 | 0.172 ± 0.009 | 0.027 ± 0.024 |
| Full records, no time features | 168 | 0.202 ± 0.014 | 0.149 ± 0.012 | 0.036 ± 0.016 |
| **Trained on first 48 h** | 194 | 0.216 ± 0.016 | 0.149 ± 0.004 | 0.020 ± 0.010 |
| **Trained on first 48 h, no time features** | 168 | 0.201 ± 0.005 | 0.149 ± 0.015 | 0.009 ± 0.010 |
| SIRS (clinical rule) | | 0.008 | 0.001 | 0.023 |

<p align="center"><img src="reports/figures/readme/shortcut_free.png" alt="Shortcut-free training" width="680"></p>

- **Removing the shortcut does not fix transfer.** On hospital B every variant stays at the level of the clinical rule, and the differences between them are no larger than the seed-to-seed variation. The difficulty on B is most likely the difference between the hospitals themselves (patient mix, measurement habits; EtCO2 is never measured in A).
- **On the same hospital, it is almost free.** The first-48-hour model matches the current model internally (0.216 vs. 0.220) while relying less on time: the share of time features in SHAP drops from 9.1% to 6.7% and "hours in ICU" leaves the top five, replaced by BUN, creatinine and the shock index. That makes it the more defensible candidate for real use.
- **Single-seed results can mislead.** A seed-42 bootstrap said "trained on first 48 h" was significantly better on B (+0.020 [+0.003, +0.036]); averaged over seeds the order reverses (0.020 vs. 0.027).

</details>

<details>
<summary><b>11 · 🏥 Hospital adaptation</b>: how much local data fixes a model in a new hospital?</summary>

<br>

(`scripts/21`, report: [`11_hospital_adaptation.md`](reports/11_hospital_adaptation.md))

- Hospital B's 20,000 patients were split in half, stratified by sepsis: an **adaptation pool** and a **B test set** of 10,000 patients that no adaptation step ever touches.
- Samples of **250 to 10,000** patients were drawn from the pool; each size was repeated **5 times** with different patients.
- Starting point: the A-trained "first 48 h" LightGBM from stage 10. All training, threshold selection and evaluation use each patient's first 48 hours.

| Strategy | What it does |
|---|---|
| No adaptation | A model with the threshold chosen on A's validation set (today's situation) |
| Threshold only | Same A model; the threshold is re-tuned on the B sample |
| **Fine-tuning** | 100 extra trees added to the A model using 70% of the B sample (learning rate 0.02); threshold tuned on the other 30% |
| B-only model | A is ignored; a new model is trained on 70% of the B sample |
| SIRS | Clinical rule with its threshold tuned on the B sample |

<p align="center"><img src="reports/figures/readme/adaptation.png" alt="Hospital adaptation" width="680"></p>

| B test, first 48 h (mean ± std, 5 repeats) | 250 | 1,000 | 2,500 | 5,000 | 10,000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Septic patients in the sample | 10 | 37 | 94 | 190 | 375 |
| No adaptation | 0.023 | 0.023 | 0.023 | 0.023 | 0.023 |
| Threshold only | 0.011 ± 0.015 | 0.014 ± 0.009 | 0.018 ± 0.011 | 0.022 ± 0.001 | 0.021 ± 0.000 |
| **Fine-tuning** | 0.025 ± 0.062 | 0.075 ± 0.041 | 0.068 ± 0.047 | **0.134 ± 0.007** | **0.173 ± 0.020** |
| B-only model | −0.017 ± 0.045 | 0.019 ± 0.053 | 0.053 ± 0.029 | 0.112 ± 0.018 | 0.139 ± 0.021 |
| SIRS (threshold tuned on B) | 0.008 ± 0.009 | 0.008 ± 0.009 | 0.011 ± 0.008 | 0.015 ± 0.000 | 0.015 ± 0.000 |

- **Re-tuning the threshold alone does nothing.** The problem is not where the alarm line is drawn but how the model *ranks* patients: the A model's AUROC on B is 0.709.
- **Fine-tuning works, given enough data.** From 5,000 B patients (about 190 septic) it is consistent at **0.134 ± 0.007**, and with 10,000 it reaches **0.173**, above the same model's score on its own hospital (0.149).
- **Below ~2,500 patients the result depends on luck.** The score varies by ±0.04–0.06 between repeats, even though AUROC already rises from 0.709 to 0.742 with 250 patients. The likely bottleneck is choosing a threshold from a handful of septic patients.
- **Keeping A's knowledge helps.** Fine-tuning beats a B-only model at every size (0.173 vs. 0.139 at 10,000; difference −0.047 [−0.077, −0.015]).

**Practical takeaway:** do not deploy this model in a new hospital as is, and do not expect a new alarm threshold to be enough. Fine-tuning on roughly **5,000 local ICU patients (~190 with sepsis)** recovers performance at the level of its original hospital.

</details>

<details>
<summary><b>12 · 🎯 Calibration and subgroups</b>: does "5% risk" mean 5%, and does the model work equally well for everyone?</summary>

<br>

(`scripts/26`, report: [`12_calibration_subgroups.md`](reports/12_calibration_subgroups.md))

- **Calibration** of the main LightGBM and the "first 48 h" LightGBM on the internal test, A → A and A → B: E/O (mean prediction ÷ observed rate), calibration slope, Brier score, ECE and reliability curves, with patient-level bootstrap CIs. Main results use each patient's first 48 hours, because the shortcut distorts full-record calibration.
- **Local recalibration on hospital B:** the A model is recalibrated (Platt or isotonic) with 250–5,000 B patients (the same samples as stage 11), keeping hospital A's probability threshold.
- **Subgroups:** age, sex, ICU type (medical / surgical / not recorded) and hospital; utility and first-48 h AUROC with 95% CIs, plus false alarms and timely detection for each group.

<p align="center"><img src="reports/figures/readme/calibration.png" alt="Calibration curves on three test sets" width="680"></p>

| Main LightGBM, first 48 h | E/O [95% CI] | Slope [95% CI] |
|---|:---:|:---:|
| Internal test | 0.98 [0.88, 1.12] | 1.05 [0.98, 1.13] |
| A → A (same hospital) | 0.83 [0.72, 1.00] | 0.83 [0.73, 0.93] |
| A → B (unseen hospital) | **0.72** [0.67, 0.79] | **0.66** [0.60, 0.73] |

<p align="center"><img src="reports/figures/readme/recalibration.png" alt="Recalibration on hospital B" width="680"></p>

<p align="center"><img src="reports/figures/readme/subgroups.png" alt="Utility and AUROC by subgroup" width="620"></p>

- **Well calibrated at home, not elsewhere.** On the internal test a predicted 5% means about 5%. On hospital B the model underestimates risk by ~28% and its predictions are too extreme (slope 0.66).
- **The shortcut distorts calibration too.** On B's full records the same model *over*estimates risk (E/O 1.25); on the first 48 hours it underestimates it (0.72).
- **Recalibration fixes the numbers, not the alarms.** With 5,000 B patients, Platt scaling brings E/O to 1.04 ± 0.06 and the slope to 1.02, but utility stays at 0.021 (0.023 without adaptation). The threshold does not transfer because the model ranks B's patients poorly (AUROC 0.70), not because of calibration. This supports stage 11: fine-tune, don't just move the threshold.
- **No significant gap by age or sex.** On the internal test the lowest group is 80+ (0.371 vs. 0.485; difference 0.114 [−0.002, 0.230], borderline).
- **Alarm burden depends on ICU type.** On hospital B, medical-ICU patients score 0.178 vs. 0.312 for patients with no recorded unit (difference 0.134 [0.069, 0.199]) at the same AUROC (0.69 vs. 0.68): 46% of their non-septic patients get an alarm, vs. 20%. The unit fields are model inputs and are missing for about half of hospital A's patients, so the model seems to treat "unit not recorded" as low risk (stage 13 tests this: removing the fields does not close the gap).

**Practical takeaway:** the risk *percentage* shown in the dashboard needs local recalibration before it is used in a new hospital (~1,000–5,000 patients, two fitted numbers). Good *alarms* still need fine-tuning.

</details>

<details>
<summary><b>13 · 🏷️ Training without the ICU unit fields</b>: is "unit not recorded" a record-keeping shortcut?</summary>

<br>

(`scripts/28`, report: [`13_icu_unit_fields.md`](reports/13_icu_unit_fields.md))

Stage 12 found that, on hospital B, medical-ICU patients got far more false alarms at the same AUROC, and that the unit fields (missing for ~47% of hospital A's patients) are model inputs. Here the main LightGBM was retrained **without `Unit1` and `Unit2`** (192 features), with three seeds in both setups.

<p align="center"><img src="reports/figures/readme/no_unit.png" alt="Utility and false alarms by ICU unit, with and without the unit fields" width="680"></p>

| Mean of 3 seeds | Internal test | A → B | B, medical ICU | B, unit not recorded |
|---|:---:|:---:|:---:|:---:|
| With unit fields | 0.440 | 0.268 | 0.193 | 0.308 |
| Without unit fields | 0.439 | 0.255 | 0.202 | 0.294 |

- **The unit fields add almost nothing overall.** Differences stay within seed-to-seed variation.
- **A "significant" improvement that did not replicate.** With seed 42, medical-ICU utility on B rose by +0.037 [0.018, 0.057]; across the three seeds it went 0.178 → 0.174, 0.178 → 0.215 and 0.224 → 0.216.
- **False alarms move between units.** Medical ICU 42% → 32% of non-septic patients alarmed, surgical ICU 36% → 48%. Ranking within each unit is unchanged (medical-ICU AUROC 0.705 vs. 0.701).
- **The unit gap narrows but does not close:** 0.115 → 0.093 on average, still significant with seed 42 (0.089 [0.024, 0.152]).

**Takeaway:** the unit fields are not the main cause of the medical-ICU gap. Removing them is free and makes the model more defensible, but a single alarm threshold for all ICU types is the bigger issue; per-unit thresholds or recalibration are the more promising fix.

</details>

<details>
<summary><b>14 · 🚦 Per-unit alarm thresholds</b>: can a threshold per ICU type balance the alarm burden?</summary>

<br>

(`scripts/30`, report: [`14_unit_thresholds.md`](reports/14_unit_thresholds.md))

Stage 13 pointed to one alarm threshold for every ICU type as the likely cause of the medical-ICU gap. Here the model stays the same and **only the threshold changes**. Three rules were compared: one threshold (today), per-unit thresholds that maximize utility, and per-unit thresholds that give every unit **the same false-alarm rate** as the single threshold has overall. Thresholds were chosen on hospital A, or on 1,000–10,000 hospital-B patients (stage 11's adaptation pool), and tested on the held-out half of hospital B, with 3 seeds.

<p align="center"><img src="reports/figures/readme/unit_thresholds.png" alt="False alarms and utility by ICU unit under three threshold rules" width="760"></p>

| Hospital B, mean of 3 seeds | Utility | Non-septic patients alarmed: medical / surgical / unit not recorded |
|---|:---:|:---:|
| One threshold, from A | 0.274 | 43% / 35% / 18% |
| One threshold, from 10,000 B patients | 0.277 | 38% / 30% / 14% |
| Per-unit, max utility, from B | 0.274 | 43% / 26% / 13% |
| **Per-unit, equal false alarms, from B** | **0.286** | **30% / 27% / 28%** |
| Per-unit, equal false alarms, from A | 0.244 | 27% / 69% / 14% |

- **Maximizing utility per unit does not help.** The seed-42 difference is −0.001 [−0.004, 0.002], and with 1,000 local patients the rule is harmful (0.257 vs. 0.270). Utility barely penalizes false alarms, so this rule does not try to equalize them, and each unit has less data to choose from.
- **Equalizing false alarms works, with local data.** The spread between units drops from 24 to 3 points, while the overall false-alarm rate and timely detection stay the same. Utility does not fall: it is higher in all three seeds, but the seed-42 difference (+0.013 [0.003, 0.022]) is not significant after correction for multiple comparisons ([report 20](reports/20_multiple_comparisons.md)). 1,000 local patients are enough.
- **It has to be local.** The same rule tuned on hospital A doubles surgical-ICU false alarms on B (69%).
- **The utility gap between units remains** (0.197 → 0.201 with seed 42). At the same false-alarm rate, medical-ICU sepsis is caught in time less often (58% vs. 64% and 72%). That is a model problem, not a threshold problem.
- **At home, one threshold is best.** On the internal test, equalizing costs −0.018 [−0.031, −0.006].

**Takeaway:** the unequal alarm burden really does come from a single threshold, and a fairness-style rule fixes it in a new hospital at no cost: choose, on ~1,000 local patients, per-unit thresholds that give every ICU type the same false-alarm rate. The threshold that is best on the selection data is not the best on new patients.

</details>

<details>
<summary><b>15 · 🏆 The challenge winner</b>: does the method that won PhysioNet 2019 use the same shortcut?</summary>

<br>

(`scripts/33`, report: [`15_challenge_winner.md`](reports/15_challenge_winner.md))

A fair objection to the shortcut finding is that it might be a weakness of our model. The winning entry, "Can I get your signature?" (Morrill et al., 0.433 / 0.434 on the hidden test sets of hospitals A and B), has public code on PhysioNet. Its pipeline (276 features including ICULOS, signatures and moments; a LightGBM regressor on the per-hour utility gain) was re-implemented in [`src/sepsisai/challenge_winner.py`](src/sepsisai/challenge_winner.py). With the team's own submitted model, these features reproduce their saved alarms for an example patient in **258 of 258 hours**. The pipeline was then retrained on our splits (3 seeds) and evaluated exactly like our models.

| Utility | Internal: full record | Internal: first 48 h | A → B: full record | A → B: first 48 h |
|---|:---:|:---:|:---:|:---:|
| Challenge winner (3 seeds) | 0.443 ± 0.002 | 0.224 ± 0.003 | **0.312** ± 0.002 | **0.085** ± 0.003 |
| Our LightGBM (seed 42) | 0.451 | 0.234 | 0.262 | 0.012 |
| SIRS | 0.083 | 0.008 | −0.014 | 0.023 |

<p align="center"><img src="reports/figures/challenge_winner.png" alt="The challenge winner by evaluated horizon" width="720"></p>

- **The winner leans on the clock too, even more than our model.** In the model the team submitted, ICULOS carries **30%** of the split gain, nine times the next feature. Retrained, ICULOS is the largest reason for **57%** of its alarms (ours: 40%).
- **Its score halves in the first 48 hours** (0.443 → 0.224), just like ours; at home the two are not distinguishable (−0.010 [−0.042, 0.021]). The shortcut belongs to the benchmark, not to one model.
- **On the new hospital it keeps more early signal than our models:** 0.085 on B's first 48 hours, +0.070 [0.050, 0.091] over our LightGBM and stable across seeds. That is still far below its home score (0.197) and below fine-tuning with local data (0.134). Which part of its design helps (utility regression, sampling-rate features, signatures) is an open question.

</details>

<details>
<summary><b>16 · 🔎 A reusable shortcut check</b>: can the shortcut be found automatically, in any hourly dataset?</summary>

<br>

(`scripts/36`, module: [`shortcut_check.py`](src/sepsisai/shortcut_check.py), report: [`16_shortcut_check.md`](reports/16_shortcut_check.md))

The shortcut was found here by explaining a trained model. `sepsisai.shortcut_check` finds the same shortcut **before any model is trained**, from the labels and record lengths alone, so it can be run on other ICU datasets. It measures three things and flags each one:

| Measure | Question | Flag when |
|---|---|---|
| Time-only AUROC | Does the time step alone separate positive from negative rows? | ≥ 0.65 |
| Enrichment | Among patients still recorded at step *t*, how much more common are positives than overall? | ≥ 3× |
| Tail | How long do positive records continue after the first positive label? | 90% stop within 12 steps |

| PhysioNet 2019 | Both hospitals | Hospital A | Hospital B | Both, first 48 h only |
|---|:---:|:---:|:---:|:---:|
| Verdict (flags) | **likely** (3/3) | **likely** (3/3) | **likely** (3/3) | possible (1/3) |
| Time-only AUROC | 0.70 | 0.70 | 0.71 | 0.57 |
| Largest enrichment | 11.5× | 11.2× | 12.0× | 1.0× |
| Suggested horizon | first 49 h | first 49 h | first 49 h | none needed |

<p align="center"><img src="reports/figures/shortcut_check.png" alt="Shortcut check on PhysioNet 2019" width="760"></p>

- **The usual sanity check would miss it:** median stay is almost the same for septic and non-septic patients (38 vs. 39 hours). The shortcut is in *when records stop* relative to the event: 90% of septic records stop within 9 hours of the first positive label.
- **It recovers the horizon chosen by hand:** it suggests evaluating the first 49 hours; stage 9 chose 48.
- **Tested both ways:** a synthetic dataset with the pattern is flagged on all three measures, a synthetic clean one on none.

```bash
python -m sepsisai.shortcut_check records.parquet --id patient_id --time hour --label SepsisLabel --out out/
```

</details>

<details>
<summary><b>17 · 🌍 The check on other ICU data</b>: is the shortcut a property of ICU records, or of this dataset?</summary>

<br>

(`scripts/37`, report: [`17_shortcut_check_external.md`](reports/17_shortcut_check_external.md))

The check was run on two more open PhysioNet datasets (only stay lengths and outcomes are needed, about 7 MB):

| | PhysioNet 2019 (sepsis) | PhysioNet 2012 (death, records cut at 48 h) | eICU demo (24-h decompensation) | eICU demo (ICU mortality) |
|---|:---:|:---:|:---:|:---:|
| Patients or stays | 40,336 | 4,000 | 2,507 | 2,507 |
| Verdict | **likely** (3/3) | not detected | not detected | not detected |
| Time-only AUROC, out of sample (95% CI) | **0.70** (0.69–0.71) | 0.47 (0.44–0.48) | 0.45 (0.37–0.53) | 0.57 (0.40–0.64) |
| Largest enrichment | **11.5×** | 1.0× | 2.4× | 2.4× |

<p align="center"><img src="reports/figures/shortcut_check_external.png" alt="The shortcut check on three ICU datasets" width="900"></p>

- **A clean negative control:** on PhysioNet 2012, where every record covers the same 48 hours, the check finds nothing.
- **Real ICU stays show only a faint version:** in eICU, stays that end in death are a little longer (40 vs. 36 h), but time does not separate the labels out of sample and enrichment reaches only 2.4× after ~200 hours.
- **Same disease, natural records:** with a Sepsis-3-style label built like PhysioNet 2019's (first antibiotic order + a partial SOFA rise of ≥ 2; 109 septic stays), septic eICU stays are clearly longer (66 vs. 35 h), so the check says *possible* (enrichment 3.3×, out-of-sample AUROC 0.63). But septic records continue a median of 64 h after the first label, not 9 h.
- **So the shortcut comes from how PhysioNet 2019 was prepared.** Death ends an ICU stay; sepsis onset does not. Yet septic records in PhysioNet 2019 stop ~3 hours after onset, which ties record length to the label about five times more strongly than anything in natural ICU records.

</details>

<details>
<summary><b>🛠️ Engineering challenges and design decisions</b></summary>

<br>

| Problem | Solution | Lesson |
|---|---|---|
| Download of 40,000 files silently froze at 68% (no timeouts) | Per-file cache, short timeouts, retry rounds, cached file listing | Long jobs must be resumable |
| LightGBM's C++ core could not write to a path containing "Masaüstü" | Serialize models to strings and write them from Python | Non-ASCII paths break some native libraries on Windows |
| Measurement counts looked like the best features | Normalized by elapsed time; most of the signal vanished | Ask what a strong feature actually encodes |
| Removing time features barely lowered the score | SHAP on individual alarms showed 40% still relied on ICU time | Aggregate scores and per-prediction explanations can tell different stories |
| One run suggested "Transformer generalizes better" | Bootstrap CIs and three seeds: not distinguishable | Never conclude from a single run |
| A seed was silently ignored when LightGBM read data in batches, and the test on small data could not see it | Pass the derived seed by name; make the test sample rows as the real data does | A test must reproduce the condition under which the code can fail |
| Dashboard and report gave different "caught on time" rates (25% vs. 80%) | One shared definition across all code | One metric, one definition |

| Decision | Why |
|---|---|
| Patient-level splits | Hours of the same patient in both train and test would let the model memorize patients |
| Official utility instead of accuracy | "Never alarm" scores 98% accuracy; utility rewards timely alarms |
| Train on A, test on B | Real deployment means a different hospital; this is the honest test |
| Causal features only, verified by tests | A real ICU model cannot see the future |
| Clinical rules first | A model is only "good" relative to what clinicians already use |
| SHAP on every alarm | Scores alone don't say why a model works |
| Bootstrap + multiple seeds | Separates real 0.01-level differences from noise |
| Raw data and models kept out of Git, splits kept in | Data license (ODbL) and size; every experiment uses the same patients |

</details>

---

## 🩺 ICU dashboard

<p align="center">
  <img src="reports/figures/dashboard.png" alt="SepsisAI ICU dashboard" width="720">
  <br><sub>The Streamlit dashboard replaying a held-out patient.</sub>
</p>

| Tab | Content |
|---|---|
| 🩺 **Follow a patient** | Replays a held-out patient hour by hour: a two-sentence summary, vital signs, the risk relative to the alarm line, alarms, when sepsis began and the reasons (SHAP) in plain words, with a note when the main reason is only the time in the ICU. Pick patients by outcome (warned in time, missed, false alarm...). "Change how the model works" switches the hospital, the model, the alarm rule and the alarm line (one for all, or one per ICU type). |
| 📊 **Compare methods** | Scores of all methods, alarm rules and summary charts |
| 📉 **The hidden shortcut** | The finding, interactive: slide through ICU hours to see the share of septic patients among those still recorded, then choose how many hours of each patient to score and watch every model's score (including the challenge winner) shrink |
| ℹ️ **About** | Sepsis, the data, the findings and the limits as short questions and answers, with a glossary |

The dashboard is written for readers without a medical or technical background; the reports keep the technical terms.

### ⚡ Try it

**Live demo: [sepsisai-demo.streamlit.app](https://sepsisai-demo.streamlit.app)**. It runs in the browser, nothing to install. If the app has been idle, Streamlit wakes it up first, which takes about a minute.

To run the same demo locally: the full dashboard needs the dataset and trained models (about an hour of downloading and training). The repository also ships a **small demo bundle** ([`demo/`](demo/), 0.5 MB): 57 test patients from every outcome category, with their predictions and SHAP reasons precomputed. When the full data is not there, the dashboard opens in demo mode automatically, without LightGBM or PyTorch:

```bash
git clone https://github.com/betulaltunyuva/sepsis-ai.git
cd sepsis-ai
pip install -r app/requirements.txt
streamlit run app/panel.py        # opens at http://localhost:8501
```

The summary metrics at the top are computed on the **full** test sets, so they match the reports. The bundle is rebuilt with `python scripts/25_demo_bundle.py`.

<details>
<summary><b>☁️ Deploy the demo on Streamlit Community Cloud</b></summary>

<br>

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app** → choose this repository, branch `main`, main file `app/panel.py`.
3. **Deploy.** Streamlit Cloud installs `app/requirements.txt` (next to the entrypoint), so the build stays small.

</details>

---

## 🚀 Getting started

Python 3.11+ is enough; no GPU is needed and everything runs on a regular laptop.

```bash
git clone https://github.com/betulaltunyuva/sepsis-ai.git
cd sepsis-ai
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

> [!TIP]
> If the project lives in a synced folder (OneDrive, Dropbox), create the virtual environment outside it; otherwise thousands of library files will be synced.

<details>
<summary><b>▶️ Run the pipeline (45 steps, fixed seeds, same results every time)</b></summary>

<br>

| Step | Command | What it does | Time |
|:---:|---|---|:---:|
| 1 | `python scripts/01_download_data.py` | Downloads ~40,000 patient files (resumable) | ~1 h |
| 2 | `python scripts/02_build_parquet.py` | Merges them into `data/processed/sepsis.parquet` | 1 min |
| 3 | `python scripts/03_eda.py` | Exploratory analysis → `reports/01_exploratory_analysis.md` | 1 min |
| 4 | `python scripts/04_make_splits.py` | Patient-level splits → `splits/` | sec |
| 5 | `python scripts/05_baselines.py` | Clinical-rule baselines → `reports/02_evaluation.md` | sec |
| 6 | `python scripts/06_build_features.py` | 194 hourly features → `data/processed/features.parquet` | 1 min |
| 7 | `python scripts/07_feature_signal.py` | Single-feature signal → `reports/03_features.md` | 2 min |
| 8 | `python scripts/08_train_models.py` | Logistic regression and LightGBM in three setups | 7 min |
| 9 | `python scripts/09_report_models.py` | → `reports/04_models.md` | sec |
| 10 | `python scripts/10_train_deep.py` | GRU and causal Transformer | 35 min |
| 11 | `python scripts/11_report_deep.py` | → `reports/05_deep_learning.md` | sec |
| 12 | `python scripts/12_explain_shap.py` | SHAP → `reports/06_explainability.md` | 3 min |
| 13 | `python scripts/13_alarm_policy.py` | Alarm rules → `reports/07_alarm_burden.md` | 3 min |
| 14 | `python scripts/14_robustness.py` | Seeds and bootstrap confidence intervals | 30 min |
| 15 | `python scripts/15_final_report.py` | Final report → `reports/08_results.md` | sec |
| 16 | `python scripts/16_readme_figures.py` | README figures → `reports/figures/readme/` (Turkish versions for the Turkish paper → `readme/tr/`) | 2 min |
| 17 | `python scripts/17_truncation_robust.py` | Shortcut impact: horizons, time-stratified AUROC, bootstrap | 3 min |
| 18 | `python scripts/18_report_truncation.py` | → `reports/09_shortcut_impact.md` and its figures | sec |
| 19 | `python scripts/19_shortcut_free_training.py` | Shortcut-free LightGBM variants, 3 seeds, 2 setups | 18 min |
| 20 | `python scripts/20_report_shortcut_free.py` | → `reports/10_shortcut_free_training.md` | sec |
| 21 | `python scripts/21_hospital_adaptation.py` | Hospital adaptation: 4 strategies × 6 sample sizes × 5 repeats | 6 min |
| 22 | `python scripts/22_report_adaptation.py` | → `reports/11_hospital_adaptation.md` | sec |
| 23 | `python scripts/23_readme_demo.py` | Animated patient replay → `assets/demo.gif` | 10 sec |
| 24 | `python scripts/24_readme_story.py` | Story cards for the README → `reports/figures/readme/story_*.png` | 10 sec |
| 25 | `python scripts/25_demo_bundle.py` | Demo bundle for the dashboard (57 patients) → `demo/` | 1 min |
| 26 | `python scripts/26_calibration_subgroups.py` | Calibration, recalibration on hospital B, subgroups with bootstrap CIs | 6 min |
| 27 | `python scripts/27_report_calibration.py` | → `reports/12_calibration_subgroups.md` and its figures | 10 sec |
| 28 | `python scripts/28_no_unit_features.py` | LightGBM without the ICU unit fields, 3 seeds, 2 setups | 15 min |
| 29 | `python scripts/29_report_no_unit.py` | → `reports/13_icu_unit_fields.md` and its figure | sec |
| 30 | `python scripts/30_unit_thresholds.py` | Three alarm-threshold rules per ICU unit, 3 seeds, 1,000–10,000 local B patients | 47 min |
| 31 | `python scripts/31_report_unit_thresholds.py` | → `reports/14_unit_thresholds.md` and its figure | sec |
| 32 | `python scripts/32_panel_unit_thresholds.py` | Per-unit alarm thresholds for the dashboard (both models and alarm rules); then re-run step 25 to add them to the demo | 1 min |
| 33 | `python scripts/33_challenge_winner.py` | The challenge-winning method: fidelity check against the team's model, retraining on our splits (3 seeds, 2 setups), horizons, SHAP; downloads 13 MB once and checks its SHA-256 | 20 min |
| 34 | `python scripts/34_report_challenge_winner.py` | → `reports/15_challenge_winner.md` and its figure | sec |
| 35 | `python scripts/35_shortcut_tab_data.py` | Data for the dashboard's shortcut tab → `demo/shortcut.json` (17 kB) | 10 sec |
| 36 | `python scripts/36_shortcut_check.py` | The record-length shortcut check on both hospitals → `reports/16_shortcut_check.md` and its figure | 15 sec |
| 37 | `python scripts/37_shortcut_check_external.py` | The shortcut check on PhysioNet 2012 and the eICU demo (downloads ~7 MB) → `reports/17_shortcut_check_external.md` and its figure | 1 min |
| 38 | `python scripts/38_decision_curve.py` | Decision-curve analysis on the first 48 hours → `reports/18_decision_curve.md` and its figure | 1 min |
| 39 | `python scripts/39_tune_lgbm.py` | A bounded LightGBM hyperparameter search (16 settings, resumable) and a test comparison → `reports/19_model_tuning.md` | 20 min |
| 40 | `python scripts/40_multiple_comparisons.py` | Holm's correction over every comparison in the reports, from saved results → `reports/20_multiple_comparisons.md` | sec |
| 41 | `python scripts/41_seed_ensemble.py` | Ten training seeds, their ensemble, and the same models cut at fixed lengths (resumable) → `reports/21_seed_ensemble.md` and its figure | 30 min |
| 42 | `python scripts/42_shorter_models.py` | Cuts the step-41 models by a rule that uses only the training hospitals → `reports/22_shorter_models.md` and its figure | 3 min |
| 43 | `python scripts/43_reverse_direction.py` | Trains ten seeds on hospital B and tests the step-42 rule on hospital A → `reports/23_reverse_direction.md` and its figure | 12 min |
| 44 | `python scripts/44_early_alarms.py` | Compares early alarms with never-septic patients at the same ICU hour and tests five alarm rules → `reports/24_early_alarms.md` and its figure | 3 min |
| 45 | `python scripts/45_timing_signal.py` | Small trial: can a model tell hours near onset from earlier ones? → `reports/25_timing_signal.md` and its figure | 3 min |

The steps are numbered in the order they were written, not always the order they can run in: steps 16, 23 and 24 use the results of steps 13, 14, 17, 19 and 21, and step 25 packs the demo bundle from the outputs of steps 06, 08, 13 and 32. The runner keeps that order for you:

```bash
python -m sepsisai.pipeline --list            # all steps in run order, with typical times
python -m sepsisai.pipeline                   # everything (about 4 hours, mostly training)
python -m sepsisai.pipeline --from 26 --to 31 # a range of steps, still in run order
python -m sepsisai.pipeline --reports-only    # only rebuild reports and figures from saved results
```

</details>

### 🔎 Check your own dataset for the shortcut

The record-length shortcut found here can be checked in any hourly clinical dataset (one row per patient per time step, with a 0/1 label), without training a model:

```bash
python -m sepsisai.shortcut_check records.parquet --id patient_id --time hour --label SepsisLabel --out out/
```

```python
from sepsisai.shortcut_check import check
result = check(df, id_col="patient_id", label_col="SepsisLabel", time_col="hour")
print(result.verdict, result.suggested_horizon)   # PhysioNet 2019: likely 49
```

It reports the time-only AUROC, how much more common positives are among patients still recorded, how long positive records continue after the first positive label, a verdict and a suggested evaluation horizon (details: [report 16](reports/16_shortcut_check.md)).

### ✅ Tests

```bash
ruff check .                 # code checks (style, imports, likely bugs)
pytest tests --cov           # tests, with the share of package code they exercise (about 95%)
```

The 120 tests check that the vectorized utility metric matches the official PhysioNet reference code exactly, that features and sequence models never use future data or other patients' data, that bootstrap intervals and calibration measures are consistent, that training LightGBM from rows on disk gives the same model as training in memory, that the sequence models' training loop learns a simple signal and is reproducible, that the shortcut check flags a synthetic dataset with the pattern and passes a clean one, that the pipeline runner keeps every step in dependency order, and that the dashboard starts without errors. They run automatically on every push with GitHub Actions; there the full-data dashboard tests are skipped, and the dashboard is tested in demo mode instead.

---

## 🗂️ Project structure

<table>
<tr>
<td width="55%" valign="top">

```
SepsisAI/
├── app/panel.py        Streamlit ICU dashboard
├── scripts/            pipeline steps 01–45
├── src/sepsisai/
│   ├── features.py     194 causal features
│   ├── metrics.py      utility, alarm burden
│   ├── modeling.py     LightGBM, SHAP
│   ├── deep.py         GRU, Transformer
│   ├── sequences.py    hourly sequences
│   ├── calibration.py  E/O, slope, recalibration
│   ├── subgroups.py    patient groups, bootstrap AUROC, per-unit thresholds
│   ├── challenge_winner.py  the 2019 winning method, re-implemented
│   ├── shortcut_check.py    record-length shortcut check for any hourly dataset
│   ├── pipeline.py     runs the steps in dependency order
│   └── stats.py        bootstrap CIs
├── tests/              120 tests
├── reports/            25 reports + figures
├── splits/             fixed patient splits
├── paper/              paper (EN + TR), PDFs, TRIPOD+AI checklist
├── demo/               demo bundle (57 patients)
├── assets/             banner, demo GIF
├── README.md           overview
├── DETAILS.md          this file
├── MODEL_CARD.md       intended use and limits
└── PROJECT_LOG.md      every decision, in order
```

</td>
<td width="45%" valign="top">

| Area | Tools |
|---|---|
| 🧱 Data | pandas, NumPy, PyArrow |
| 🌳 ML | scikit-learn, LightGBM |
| 🧠 Deep learning | PyTorch |
| 🔍 Explainability | TreeSHAP |
| 📊 Visualization | Matplotlib, Plotly |
| 🩺 Interface | Streamlit |
| ✅ Testing | pytest, AppTest |

</td>
</tr>
</table>

---

## 📄 Reports

Each report is generated by its script from the saved results, so the numbers always match the code. The paper draft is available in English and Turkish.

| | Report | Content |
|:---:|---|---|
| 1 | [Exploratory analysis](reports/01_exploratory_analysis.md) | Size, missing data, sepsis onset |
| 2 | [Evaluation design](reports/02_evaluation.md) | Utility metric, splits, clinical rules |
| 3 | [Feature engineering](reports/03_features.md) | 194 features and their signal |
| 4 | [LightGBM & logistic regression](reports/04_models.md) | First models, hospital shift |
| 5 | [GRU & Transformer](reports/05_deep_learning.md) | Models learning from raw sequences |
| 6 | [Explainability](reports/06_explainability.md) · [Alarm burden](reports/07_alarm_burden.md) | SHAP, the shortcut, alarm rules |
| 8 | [**Results**](reports/08_results.md) | Confidence intervals, comparisons, limitations |
| 9 | [**Shortcut impact**](reports/09_shortcut_impact.md) | Time horizons, time-stratified AUROC, honest scores |
| 10 | [**Shortcut-free training**](reports/10_shortcut_free_training.md) | Four LightGBM variants, 3 seeds, transfer to hospital B |
| 11 | [**Hospital adaptation**](reports/11_hospital_adaptation.md) | Threshold, fine-tuning, B-only model; how much local data is needed |
| 12 | [**Calibration and subgroups**](reports/12_calibration_subgroups.md) | Calibration curves, recalibration on hospital B, performance by age, sex and ICU type |
| 13 | [**ICU unit fields**](reports/13_icu_unit_fields.md) | Retraining without the unit fields: overall cost, effect on the ICU-type gap |
| 14 | [**Per-unit alarm thresholds**](reports/14_unit_thresholds.md) | One threshold vs. one per ICU type: utility, alarm balance and how much local data it takes |
| 15 | [**The challenge winner**](reports/15_challenge_winner.md) | The method that won PhysioNet 2019, re-implemented and retrained: its reliance on record length and its transfer to hospital B |
| 16 | [**Shortcut check**](reports/16_shortcut_check.md) | A model-free check for the record-length shortcut, run on both hospitals; usage on other datasets |
| 17 | [**Shortcut check on other data**](reports/17_shortcut_check_external.md) | The check on PhysioNet 2012 and the eICU demo: a negative control and natural ICU stays |
| 18 | [**Decision curves**](reports/18_decision_curve.md) | Net benefit of acting on the model vs. every hour, no hour and SIRS, internally and on hospital B |
| 19 | [**Model tuning**](reports/19_model_tuning.md) | A bounded LightGBM hyperparameter search: does tuning change the conclusions, and how much does a single retraining vary? |
| 20 | [**Multiple comparisons**](reports/20_multiple_comparisons.md) | Which "significant" differences survive Holm's correction, within each report and over all comparisons |
| 21 | [**Training seeds**](reports/21_seed_ensemble.md) | Ten seeds and their ensemble: how much is luck, and why longer training hurts on the other hospital |
| 22 | [**Shorter models**](reports/22_shorter_models.md) | Choosing the model length without the new hospital: better transfer from A to B, at a cost at home |
| 23 | [**The reverse direction**](reports/23_reverse_direction.md) | The same rule from B to A: it fails, while weak transfer holds in both directions |
| 24 | [**Early alarms**](reports/24_early_alarms.md) | What the alarms more than 12 hours before onset are, and whether a rule can remove them |
| 25 | [**Timing signal**](reports/25_timing_signal.md) | A small trial: do the records say how close sepsis is? |
| 📝 | [**Paper draft**](paper/SepsisAI_paper.md) · [Türkçe](paper/SepsisAI_paper.tr.md) · [PDF](paper/build/SepsisAI_paper.pdf) · [TRIPOD+AI checklist](paper/TRIPOD_AI_checklist.md) · [submission kit](paper/SUBMISSION.md) | All findings written up as a short research paper, with a [literature check](paper/literature_notes.md) |
| ✍️ | [**Blog post**](docs/blog/record-length-shortcut.md) | The main finding for a general audience: the record-length shortcut, its cost, and what helps in a new hospital |
| 🪪 | [**Model card**](MODEL_CARD.md) | One page: intended use, performance, calibration, subgroups, known failure modes |
| 🗒️ | [**Project log & roadmap**](PROJECT_LOG.md) | What was done, decisions, next steps |

---

## 🗺️ Roadmap

<p align="center">
✅ Data → ✅ Evaluation → ✅ Features → ✅ LightGBM → ✅ Deep models → ✅ SHAP → ✅ Alarms → ✅ Robustness → ✅ Shortcut impact → ✅ Shortcut-free training → ✅ Hospital adaptation → ✅ Calibration & subgroups → ✅ ICU-unit test → ✅ Per-unit thresholds → ✅ Challenge winner → ✅ Shortcut check → ✅ Other ICU data → ⏳ Next
</p>

- [ ] ⭐ **Adaptation with less data:** steadier threshold selection (e.g. cross-validation), more conservative fine-tuning, continual updating as local data accumulates
- [ ] **Better alarm timing:** neither rules on top of the model ([report 24](reports/24_early_alarms.md)) nor a timing model on the same data ([report 25](reports/25_timing_signal.md)) helped; probably needs other data, such as treatments, cultures or notes
- [ ] **Earlier detection in the medical ICU:** equal per-unit thresholds balance the alarms (stage 14), but medical-ICU sepsis is still caught later; this needs model-side work
- [x] **Per-unit thresholds in the dashboard:** one threshold or equal false alarms per ICU unit, with false alarms by unit
- [x] **Decision-curve analysis:** net benefit on the first 48 hours, internal and on hospital B ([report 18](reports/18_decision_curve.md))
- [x] **Hyperparameter search:** a bounded search of 16 LightGBM settings ([report 19](reports/19_model_tuning.md)); the conclusions hold
- [x] **Correction for multiple comparisons:** Holm's method over all comparisons ([report 20](reports/20_multiple_comparisons.md)); the main findings hold
- [x] **Seed ensemble:** ten seeds and their average ([report 21](reports/21_seed_ensemble.md)); about +0.02 over the average single model on the first 48 hours
- [x] **Shorter models for transfer:** helped from A to B ([report 22](reports/22_shorter_models.md)) but hurt from B to A ([report 23](reports/23_reverse_direction.md)); not recommended
- [x] **Reusable shortcut check:** `python -m sepsisai.shortcut_check` flags record-length shortcuts in any hourly dataset; tested on PhysioNet 2012 and the eICU demo
- [ ] **External validation on MIMIC-IV / eICU** (the shortcut check already ran on the eICU demo; a model needs the full, credentialed databases)
- [x] **Calibration:** calibration curves, E/O and slope, local recalibration for a new hospital
- [x] **Subgroup analysis:** age, sex, ICU type and hospital, with bootstrap CIs
- [x] **Live demo:** the dashboard runs from a 0.5 MB sample on [Streamlit Community Cloud](https://sepsisai-demo.streamlit.app)
- [ ] **Dashboard:** live streaming simulation, plain-language explanations
- [x] **CI:** the test suite runs on every push with GitHub Actions
