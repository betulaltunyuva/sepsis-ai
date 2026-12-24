# 14. Per-Unit Alarm Thresholds

## Question

In stage 12 the model trained on A gave medical-ICU patients on hospital B many more false alarms at the same AUROC. Stage 13 showed that removing the unit fields from the model does not close this gap; it moves the alarms between units. The remaining explanation is that **a single alarm threshold** is applied to all units. The question of this stage: **with the model unchanged, does choosing a separate threshold for each ICU type balance the alarm burden, does it raise utility, and how much local data does it need?**

## Method

- The model does not change (the main LightGBM, 194 features); only the alarm threshold does. Three threshold rules:
  - **One threshold:** today's situation; the single threshold that maximizes utility.
  - **Per-unit thresholds:** separate thresholds that maximize utility for the medical ICU, the surgical ICU and patients with no unit recorded. Because raw utility is summed over patients, this also maximizes total utility. A unit with fewer than 10 septic patients in the selection data gets the single threshold.
  - **Equal false alarms:** thresholds that set the false-alarm rate of non-septic patients in every unit to the overall rate of the single threshold. It targets equal alarm burden, not utility.
- Data the threshold is chosen on:
  - **Internal test:** the internal validation set (both hospitals) → the internal test set.
  - **A → B, (A):** A's validation set; no data from B is used.
  - **A → B, (B):** N patients from B's adaptation pool (stage 11's split and the same samples: 5 repeats for N = 1,000, 2,500 and 5,000; 10,000 = the whole pool).
- Evaluation: the internal test (6,051 patients) and the held-out test half of B (10,000 patients; medical ICU 3,463, surgical ICU 3,468, unit not recorded 3,069). All on full records.
- Everything was repeated with 3 seeds (42, 7, 123). With seed 42 the strategies were compared with a patient-level paired bootstrap (1000 draws); the confidence interval of the gap between the best and the worst unit comes from the difference of independent bootstraps.

## Results

![](figures/readme/unit_thresholds.png)

### A → B (mean ± std over 3 seeds; thresholds chosen on B with N = 10,000)

| threshold rule          | utility       | caught on time   | false alarms: Medical ICU   | false alarms: Surgical ICU   | false alarms: Unit not recorded   | false-alarm spread (max − min)   | utility: Medical ICU   | utility: Surgical ICU   | utility: Unit not recorded   |
|:------------------------|:--------------|:-----------------|:----------------------------|:-----------------------------|:----------------------------------|:---------------------------------|:-----------------------|:------------------------|:-----------------------------|
| One threshold (A)       | 0.274 ± 0.014 | 67%              | 43%                         | 35%                          | 18%                               | 25 pts                           | 0.154                  | 0.312                   | 0.360                        |
| Per-unit thresholds (A) | 0.270 ± 0.012 | 62%              | 44%                         | 12%                          | 17%                               | 32 pts                           | 0.151                  | 0.304                   | 0.358                        |
| Equal false alarms (A)  | 0.244 ± 0.004 | 69%              | 27%                         | 69%                          | 14%                               | 55 pts                           | 0.175                  | 0.219                   | 0.353                        |
| One threshold (B)       | 0.277 ± 0.014 | 64%              | 38%                         | 30%                          | 14%                               | 24 pts                           | 0.163                  | 0.316                   | 0.354                        |
| Per-unit thresholds (B) | 0.274 ± 0.012 | 65%              | 43%                         | 26%                          | 13%                               | 30 pts                           | 0.156                  | 0.317                   | 0.351                        |
| Equal false alarms (B)  | 0.286 ± 0.014 | 65%              | 30%                         | 27%                          | 28%                               | 3 pts                            | 0.173                  | 0.317                   | 0.374                        |

### Internal test (mean ± std over 3 seeds)

| threshold rule      | utility       | caught on time   | false alarms: Medical ICU   | false alarms: Surgical ICU   | false alarms: Unit not recorded   | false-alarm spread (max − min)   | utility: Medical ICU   | utility: Surgical ICU   | utility: Unit not recorded   |
|:--------------------|:--------------|:-----------------|:----------------------------|:-----------------------------|:----------------------------------|:---------------------------------|:-----------------------|:------------------------|:-----------------------------|
| One threshold       | 0.440 ± 0.010 | 82%              | 38%                         | 21%                          | 32%                               | 17 pts                           | 0.432                  | 0.380                   | 0.473                        |
| Per-unit thresholds | 0.442 ± 0.009 | 82%              | 40%                         | 16%                          | 34%                               | 24 pts                           | 0.435                  | 0.380                   | 0.477                        |
| Equal false alarms  | 0.431 ± 0.003 | 81%              | 30%                         | 30%                          | 29%                               | 1 pts                            | 0.416                  | 0.366                   | 0.472                        |

### By local sample size on B (mean ± std over 3 seeds × repeats)

FA spread: the gap between the units with the most and the fewest false alarms (percentage points).

| B patients (N)   | utility: One threshold (B)   | utility: Per-unit thresholds (B)   | utility: Equal false alarms (B)   | FA spread: One threshold (B)   | FA spread: Per-unit thresholds (B)   | FA spread: Equal false alarms (B)   |
|:-----------------|:-----------------------------|:-----------------------------------|:----------------------------------|:-------------------------------|:-------------------------------------|:------------------------------------|
| 1,000            | 0.270 ± 0.014                | 0.257 ± 0.028                      | 0.281 ± 0.015                     | 21 pts                         | 32 pts                               | 5 pts                               |
| 2,500            | 0.276 ± 0.011                | 0.268 ± 0.014                      | 0.286 ± 0.011                     | 21 pts                         | 28 pts                               | 3 pts                               |
| 5,000            | 0.277 ± 0.011                | 0.274 ± 0.015                      | 0.286 ± 0.012                     | 23 pts                         | 27 pts                               | 4 pts                               |
| 10,000           | 0.277 ± 0.014                | 0.274 ± 0.012                      | 0.286 ± 0.014                     | 24 pts                         | 30 pts                               | 3 pts                               |

### Chosen thresholds (seed 42)

| setup         | threshold rule          | Medical ICU   | Surgical ICU   | Unit not recorded   |
|:--------------|:------------------------|:--------------|:---------------|:--------------------|
| internal test | One threshold           | 0.028         | 0.028          | 0.028               |
| internal test | Per-unit thresholds     | 0.026         | 0.029          | 0.027               |
| internal test | Equal false alarms      | 0.035         | 0.019          | 0.030               |
| A → B         | One threshold (A)       | 0.018         | 0.018          | 0.018               |
| A → B         | Per-unit thresholds (A) | 0.017         | 0.035          | 0.023               |
| A → B         | Equal false alarms (A)  | 0.026         | 0.010          | 0.021               |
| A → B         | One threshold (B)       | 0.020         | 0.020          | 0.020               |
| A → B         | Per-unit thresholds (B) | 0.020         | 0.022          | 0.022               |
| A → B         | Equal false alarms (B)  | 0.025         | 0.022          | 0.014               |

### Seed 42: confidence intervals and paired differences

**A → B**

| threshold rule          | utility [95% CI]     |
|:------------------------|:---------------------|
| One threshold (A)       | 0.270 [0.233, 0.307] |
| Per-unit thresholds (A) | 0.266 [0.229, 0.302] |
| Equal false alarms (A)  | 0.241 [0.201, 0.278] |
| One threshold (B)       | 0.274 [0.239, 0.311] |
| Per-unit thresholds (B) | 0.273 [0.237, 0.311] |
| Equal false alarms (B)  | 0.286 [0.250, 0.324] |

| comparison                                  | difference [95% CI]    | result               |
|:--------------------------------------------|:-----------------------|:---------------------|
| Per-unit thresholds (A) − One threshold (A) | −0.004 [−0.015, 0.007] | not distinguishable  |
| One threshold (B) − One threshold (A)       | +0.005 [−0.001, 0.010] | not distinguishable  |
| Per-unit thresholds (B) − One threshold (B) | −0.001 [−0.004, 0.002] | not distinguishable  |
| Equal false alarms (B) − One threshold (B)  | +0.013 [0.003, 0.022]  | significantly better |
| Per-unit thresholds (B) − One threshold (A) | +0.004 [−0.002, 0.010] | not distinguishable  |

**Internal test**

| threshold rule      | utility [95% CI]     |
|:--------------------|:---------------------|
| One threshold       | 0.451 [0.414, 0.489] |
| Per-unit thresholds | 0.453 [0.415, 0.492] |
| Equal false alarms  | 0.432 [0.395, 0.470] |

| comparison                          | difference [95% CI]     | result              |
|:------------------------------------|:------------------------|:--------------------|
| Per-unit thresholds − One threshold | +0.002 [−0.002, 0.007]  | not distinguishable |
| Equal false alarms − One threshold  | −0.018 [−0.031, −0.006] | significantly worse |

### Utility gap between the best and the worst unit (seed 42)

| setup         | threshold rule          | best − worst unit                | difference [95% CI]   | result              |
|:--------------|:------------------------|:---------------------------------|:----------------------|:--------------------|
| internal test | One threshold           | Unit not recorded − Surgical ICU | 0.088 [−0.010, 0.199] | not distinguishable |
| internal test | Per-unit thresholds     | Unit not recorded − Surgical ICU | 0.091 [−0.008, 0.201] | not distinguishable |
| internal test | Equal false alarms      | Unit not recorded − Surgical ICU | 0.097 [0.001, 0.215]  | significant         |
| A → B         | One threshold (A)       | Unit not recorded − Medical ICU  | 0.224 [0.131, 0.325]  | significant         |
| A → B         | Per-unit thresholds (A) | Unit not recorded − Medical ICU  | 0.219 [0.125, 0.323]  | significant         |
| A → B         | Equal false alarms (A)  | Unit not recorded − Medical ICU  | 0.177 [0.085, 0.269]  | significant         |
| A → B         | One threshold (B)       | Unit not recorded − Medical ICU  | 0.197 [0.105, 0.295]  | significant         |
| A → B         | Per-unit thresholds (B) | Unit not recorded − Medical ICU  | 0.196 [0.105, 0.293]  | significant         |
| A → B         | Equal false alarms (B)  | Unit not recorded − Medical ICU  | 0.201 [0.112, 0.288]  | significant         |
## Findings

False-alarm rates are given in the order medical ICU / surgical ICU / unit not recorded.

1. **Per-unit thresholds that maximize utility do not help in any setup.** Internal test +0.002 [−0.002, 0.007], B with A's thresholds −0.004 [−0.015, 0.007], B with its own data −0.001 [−0.004, 0.002] (seed 42; none distinguishable). With a small sample they hurt: with N = 1,000 B patients utility is 0.257, with one threshold 0.270. They do not balance the alarm burden either: the false-alarm spread between units goes from 24 to 30 points. Because the utility score barely penalizes false alarms, the threshold that maximizes it does not try to equalize the burden; and because it is chosen with less data per unit, it is noisy.
2. **The "equal false alarms" rule, with local data, balances the burden without lowering utility.** Chosen with B's data, false alarms go from 38% / 30% / 14% to 30% / 27% / 28%; the spread falls from 24 to 3 points. While the overall false-alarm rate (28% → 28%) and on-time detection (64% → 65%) stay almost the same, utility goes from 0.277 to 0.286 (mean of 3 seeds). With seed 42 the difference is +0.013 [0.003, 0.022] (significant on its own, not after the correction for multiple comparisons in report 20); all three seeds improve (+0.009, +0.012, +0.008). Even N = 1,000 B patients is enough: false-alarm spread 5 points, utility 0.281 (one threshold 0.270).
3. **The same rule backfires when chosen with A's data.** Thresholds equalized on A give false alarms of 27% / 69% / 14% on B; the alarm burden in the surgical ICU doubles, and utility goes from 0.274 to 0.244. The units' score distributions change from hospital to hospital; equalizing must be done with local data.
4. **The utility gap between units does not close.** With equal false alarms the medical ICU's utility rises from 0.163 to 0.173, but so does that of patients with no unit recorded (0.354 → 0.374). With seed 42 the gap between the best and the worst unit goes from 0.197 [0.105, 0.295] to 0.201 [0.112, 0.288]. Sepsis is harder to catch in the medical ICU (at the same false-alarm rate, on-time detection is 58% there, 64% and 72% in the others); this gap can only be closed by a better model, not by the threshold.
5. **In its own hospital one threshold is enough.** On the internal test the equal-false-alarm rule changes utility by −0.018 [−0.031, −0.006] (significant); the false-alarm spread falls from 17 to 1 points. So equality comes at a small cost in the training hospital and at no cost in the new one.

## What does it mean?

- **Stage 13's guess was confirmed, but not in the expected way.** The uneven spread of the alarm burden across units really comes from the single threshold and can be fixed with per-unit thresholds. But the threshold that tries to maximize utility does not do it; what works is the rule that directly targets "the same false-alarm rate in every unit".
- **Best on the selection data is not best on the test.** The per-unit utility-maximizing thresholds are by definition the best on the sample they were chosen on, but on new patients they are worse than the equal-false-alarm rule. Utility is a flat and noisy curve over the threshold; a rule tied to the score distribution of non-septic patients is more stable. It works like a form of regularization.
- **Practical advice:** in a new hospital, thresholds that equalize the false-alarm rate in each ICU type can be chosen with ~1,000 local patients. This is a cheap step that can be combined with stage 11's fine-tuning (~5,000 patients) and stage 12's recalibration. A patient with no unit recorded gets the threshold of the "unit not recorded" group. (The dashboard offers this rule as an option.)
- **Limit:** the threshold does not fix the units' different difficulty. Catching sepsis earlier in the medical ICU needs an improvement on the model side.

**Limitations:** only LightGBM and only full records were studied; since the model is not better than SIRS on B in the first 48 hours (stage 9), threshold tuning is not meaningful there. The equalized target is the overall false-alarm rate of the single threshold; other targets were not tried. The utility differences are small (~0.01) and several comparisons were made; the result looks reliable because it is consistent across three seeds and four sample sizes. "Unit not recorded" is not an ICU type but a recording state; in real use the make-up of this group differs between hospitals.
