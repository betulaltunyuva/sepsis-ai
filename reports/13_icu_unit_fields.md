# 13. Training Without the ICU Unit Fields

## Question

In stage 12 the model trained on A was clearly worse for medical-ICU (Unit1) patients on hospital B: with the same AUROC it gave many more false alarms. The unit fields are model inputs and are not recorded at all for ~47% of the patients in hospital A; the model seemed to have learned "unit not recorded" as a sign of low risk. The question of this stage: **if the unit fields are removed from the model, does the gap between the unit groups close, and what does it cost overall?**

## Method

- Two LightGBMs: the current model (194 features) and a model trained with the same settings without Unit1 and Unit2 (192 features).
- Each with 3 seeds (42, 7, 123), in two setups: internal test, and train on A → test on A and B. Thresholds were chosen on the validation set (separately for the full record and the first 48 hours).
- The seed-42 models were compared with a patient-level paired bootstrap (1000 draws); the confidence interval of the gap between unit groups comes from the difference of independent bootstraps.

## Results

![](figures/readme/no_unit.png)

### Overall performance (mean ± std over 3 seeds)

| test          | model                               | utility (full record)   | utility (first 48 h)   | AUROC (full record)   | AUROC (first 48 h)   |
|:--------------|:------------------------------------|:------------------------|:-----------------------|:----------------------|:---------------------|
| Internal test | With ICU unit fields (194 features) | 0.440 ± 0.010           | 0.220 ± 0.012          | 0.850 ± 0.002         | 0.812 ± 0.003        |
| Internal test | Without ICU unit fields (192)       | 0.439 ± 0.002           | 0.214 ± 0.003          | 0.847 ± 0.003         | 0.807 ± 0.005        |
| A → A         | With ICU unit fields (194 features) | 0.425 ± 0.005           | 0.172 ± 0.009          | 0.820 ± 0.002         | 0.770 ± 0.003        |
| A → A         | Without ICU unit fields (192)       | 0.420 ± 0.009           | 0.165 ± 0.012          | 0.818 ± 0.003         | 0.765 ± 0.004        |
| A → B         | With ICU unit fields (194 features) | 0.268 ± 0.013           | 0.027 ± 0.024          | 0.768 ± 0.009         | 0.693 ± 0.013        |
| A → B         | Without ICU unit fields (192)       | 0.255 ± 0.023           | 0.020 ± 0.012          | 0.759 ± 0.011         | 0.680 ± 0.016        |

### Seed 42: confidence intervals and paired difference (full record)

| test          | with unit fields     | without unit fields   | difference (without − with)   | result              |
|:--------------|:---------------------|:----------------------|:------------------------------|:--------------------|
| Internal test | 0.451 [0.414, 0.489] | 0.438 [0.399, 0.475]  | −0.013 [−0.026, −0.000]       | significantly worse |
| A → A         | 0.422 [0.374, 0.468] | 0.427 [0.381, 0.474]  | +0.005 [−0.016, 0.026]        | not distinguishable |
| A → B         | 0.262 [0.237, 0.290] | 0.265 [0.241, 0.292]  | +0.003 [−0.006, 0.012]        | not distinguishable |

### By unit group (mean of 3 seeds, full record)

**A → B**

| unit              | model                               | utility   | patients with a false alarm   | caught on time   | AUROC (first 48 h)   | E/O (first 48 h)   |
|:------------------|:------------------------------------|:----------|:------------------------------|:-----------------|:---------------------|:-------------------|
| Medical ICU       | With ICU unit fields (194 features) | 0.193     | 42%                           | 69%              | 0.705                | 0.82               |
| Medical ICU       | Without ICU unit fields (192)       | 0.202     | 32%                           | 62%              | 0.701                | 0.66               |
| Surgical ICU      | With ICU unit fields (194 features) | 0.302     | 36%                           | 70%              | 0.677                | 0.82               |
| Surgical ICU      | Without ICU unit fields (192)       | 0.271     | 48%                           | 72%              | 0.668                | 0.89               |
| Unit not recorded | With ICU unit fields (194 features) | 0.308     | 18%                           | 61%              | 0.686                | 0.58               |
| Unit not recorded | Without ICU unit fields (192)       | 0.294     | 21%                           | 59%              | 0.664                | 0.58               |

**Internal test**

| unit              | model                               | utility   | patients with a false alarm   | caught on time   | AUROC (first 48 h)   | E/O (first 48 h)   |
|:------------------|:------------------------------------|:----------|:------------------------------|:-----------------|:---------------------|:-------------------|
| Medical ICU       | With ICU unit fields (194 features) | 0.432     | 38%                           | 83%              | 0.800                | 0.89               |
| Medical ICU       | Without ICU unit fields (192)       | 0.436     | 36%                           | 82%              | 0.800                | 0.85               |
| Surgical ICU      | With ICU unit fields (194 features) | 0.380     | 21%                           | 75%              | 0.803                | 1.31               |
| Surgical ICU      | Without ICU unit fields (192)       | 0.395     | 27%                           | 82%              | 0.797                | 1.49               |
| Unit not recorded | With ICU unit fields (194 features) | 0.473     | 32%                           | 85%              | 0.811                | 0.99               |
| Unit not recorded | Without ICU unit fields (192)       | 0.461     | 33%                           | 85%              | 0.806                | 0.98               |

### Confidence intervals by unit group (seed 42, full record)

**A → B**

| unit              | with unit fields     | without unit fields   | difference (without − with)   | result               |
|:------------------|:---------------------|:----------------------|:------------------------------|:---------------------|
| Medical ICU       | 0.178 [0.130, 0.225] | 0.215 [0.173, 0.259]  | +0.037 [0.018, 0.057]         | significantly better |
| Surgical ICU      | 0.299 [0.253, 0.339] | 0.280 [0.235, 0.323]  | −0.019 [−0.033, −0.005]       | significantly worse  |
| Unit not recorded | 0.312 [0.268, 0.358] | 0.304 [0.262, 0.350]  | −0.008 [−0.020, 0.004]        | not distinguishable  |

**Internal test**

| unit              | with unit fields     | without unit fields   | difference (without − with)   | result              |
|:------------------|:---------------------|:----------------------|:------------------------------|:--------------------|
| Medical ICU       | 0.450 [0.386, 0.507] | 0.433 [0.368, 0.490]  | −0.017 [−0.039, 0.005]        | not distinguishable |
| Surgical ICU      | 0.391 [0.295, 0.466] | 0.389 [0.291, 0.469]  | −0.001 [−0.030, 0.030]        | not distinguishable |
| Unit not recorded | 0.479 [0.420, 0.534] | 0.464 [0.407, 0.516]  | −0.015 [−0.036, 0.005]        | not distinguishable |

### Gap between the best and the worst unit (seed 42)

| test          | model                               | best − worst unit                | difference [95% CI]   | result              |
|:--------------|:------------------------------------|:---------------------------------|:----------------------|:--------------------|
| Internal test | With ICU unit fields (194 features) | Unit not recorded − Surgical ICU | 0.088 [−0.010, 0.199] | not distinguishable |
| Internal test | Without ICU unit fields (192)       | Unit not recorded − Surgical ICU | 0.074 [−0.025, 0.183] | not distinguishable |
| A → A         | With ICU unit fields (194 features) | Unit not recorded − Surgical ICU | 0.207 [0.018, 0.434]  | significant         |
| A → A         | Without ICU unit fields (192)       | Medical ICU − Surgical ICU       | 0.225 [0.037, 0.466]  | significant         |
| A → B         | With ICU unit fields (194 features) | Unit not recorded − Medical ICU  | 0.134 [0.069, 0.199]  | significant         |
| A → B         | Without ICU unit fields (192)       | Unit not recorded − Medical ICU  | 0.089 [0.024, 0.152]  | significant         |
## Findings

1. **The unit fields add very little to overall performance.** Mean over 3 seeds: internal test 0.440 → 0.439, A → B 0.268 ± 0.013 → 0.255 ± 0.023; the differences are within the variation between seeds. The seed-42 paired difference is −0.013 [−0.026, −0.000] on the internal test (borderline) and +0.003 [−0.006, 0.012] on B (not distinguishable).
2. **With seed 42 the medical ICU improves clearly, but this is not consistent.** With seed 42, utility for B's medical-ICU patients rises by +0.037 [0.018, 0.057] (significant). Over three seeds the result is 0.178 → 0.174, 0.178 → 0.215, 0.224 → 0.216; only 1 seed(s) improve. A single-seed bootstrap can mislead: the same lesson as stage 10.
3. **The alarms move between units.** Without the unit fields, the share of patients with a false alarm on B falls in the medical ICU from 42% to 32% and rises in the surgical ICU from 36% to 48% (mean of 3 seeds). With seed 42 the surgical ICU's utility falls by −0.019 [−0.033, −0.005]. The model ranks patients within a unit equally well (medical-ICU AUROC 0.705 vs. 0.701); what changes is how many alarms a single threshold produces in each unit.
4. **The unit gap narrows a little but does not close.** On B, the utility gap between patients with no unit recorded and the medical ICU is, over 3 seeds, 0.115 ± 0.023 → 0.093 ± 0.013. With seed 42 the gap goes from 0.134 [0.069, 0.199] to 0.089 [0.024, 0.152]; still significant.

## What does it mean?

- **The guess of stage 12 is partly right, but it is not the main cause.** The unit fields affect which unit the alarms fall in, but the medical ICU's low score on B largely remains without them. The gap most likely comes from the units' patient mix and from applying a single threshold to all patients.
- **Removing the feature is cheap but not a solution.** It costs almost nothing overall, and because it removes a signal based on record-keeping habits it makes the model more defensible. But it does not close the unit gap; it shifts the alarm burden to the surgical ICU.
- **A more promising route: per-unit thresholds or calibration.** The same AUROC with a different alarm burden can be balanced by choosing a separate threshold for each unit (or by per-unit recalibration as in stage 12). This needs local data per unit in the new hospital (stage 14 tests this).
- **The method lesson repeated:** the "significant" improvement with seed 42 was not consistent over three seeds. Subgroup results, too, should be reported with several seeds, not one.

**Limitations:** only LightGBM and only the unit fields were tried; other record-keeping signals such as the measurement counts (stage 10's "no time features" model removed some of them) were not studied separately. The unit is not recorded for ~30% of the patients in B; which unit these patients were really in is unknown.
