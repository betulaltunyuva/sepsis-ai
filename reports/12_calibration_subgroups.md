# 12. Calibration and Subgroups

## Question

The earlier stages measured how well the model **ranks** patients (AUROC) and the timing of its alarms (utility). This stage asks two questions:

1. **Calibration:** when the model says "10% risk", is it really 10%? This matters if a clinician is going to read the number, and if the alarm threshold is to be moved to another hospital. Stage 2 showed that thresholds do not transfer between hospitals, and stage 11 that re-choosing the threshold on B does not help; is calibration the reason?
2. **Subgroups:** does the model work worse for older patients, for women, or in the surgical ICU?

## Method

**Calibration.** The main model (LightGBM, trained on full records) and the model that cannot rely on the shortcut (stage 10's "trained on first 48 h" LightGBM); internal test, A → A and A → B. Hourly measures:

| Measure | Meaning | Ideal |
|---|---|---|
| E/O | Mean prediction ÷ observed rate | 1 (>1: overestimates the risk) |
| CITL | Log-odds shift with the slope fixed at 1 (calibration-in-the-large) | 0 (<0: overestimates) |
| Slope | b in the fit y ~ a + b·logit(p) | 1 (<1: predictions too extreme) |
| Brier | Mean (prediction − truth)² | low |
| ECE | Mean \|mean prediction − observed rate\| over 20 equal bins sorted by prediction | 0 |

For E/O, CITL and the slope, 95% confidence intervals come from a patient-level bootstrap (200 draws). Because of the shortcut, the main results use the **first 48 hours** of each patient; the full record is reported as well.

**Recalibration on B.** Stage 11's starting model (the LightGBM trained on A with the first 48 hours) was recalibrated with 250, 1,000, 5,000 patients from B's adaptation pool (the same samples as stage 11, 5 repeats). The alarm threshold was kept as **the probability threshold chosen on A** (0.0241); the idea: if the predictions become correct probabilities on B too, the same probability threshold should transfer to B. The evaluation used the B test set, which no step touched (10,000 patients), in the first 48 hours.

| Strategy | What is done |
|---|---|
| No adaptation | The A model and the A threshold (today's situation) |
| Re-pick threshold on B sample | Stage 11's "threshold only" strategy |
| Platt | A two-parameter logistic mapping on logit(p); the A threshold is kept |
| Isotonic | A monotone, step-wise mapping; the A threshold is kept |

Neither method changes the order of the scores, so AUROC stays the same; what changes is only the meaning of the number and where the threshold falls.

**Subgroups.** The main model, with the threshold chosen on the validation set, on the internal test and on B. Groups: age (<45, 45–64, 65–79, 80+), sex, ICU type (Unit1 = medical, Unit2 = surgical in the dataset; not recorded for some patients) and, on the internal test, hospital. In each group utility (full record, 1000 draws) and AUROC (first 48 h, unaffected by the shortcut; 200 draws) with patient-level 95% confidence intervals. For each attribute, the confidence interval of the difference between the best and the worst group comes from the difference of the two groups' independent bootstrap draws. The median length of stay is given too: in groups that stay longer, full-record utility can be inflated by the shortcut.

## Results

### Calibration

![](figures/readme/calibration.png)

**First 48 hours**

| test                    | model                      | observed rate   | mean prediction   | E/O [95% CI]      | CITL [95% CI]      | slope [95% CI]    | Brier   | ECE    | AUROC   |
|:------------------------|:---------------------------|:----------------|:------------------|:------------------|:-------------------|:------------------|:--------|:-------|:--------|
| Internal test           | LightGBM (full records)    | 1.19%           | 1.17%             | 0.98 [0.88, 1.12] | 0.02 [−0.11, 0.14] | 1.05 [0.98, 1.13] | 0.0115  | 0.0017 | 0.815   |
| Internal test           | LightGBM (first 48 h only) | 1.19%           | 1.11%             | 0.93 [0.83, 1.05] | 0.08 [−0.05, 0.19] | 1.00 [0.93, 1.08] | 0.0115  | 0.0017 | 0.810   |
| A → A (same hospital)   | LightGBM (full records)    | 1.42%           | 1.18%             | 0.83 [0.72, 1.00] | 0.19 [0.00, 0.35]  | 0.83 [0.73, 0.93] | 0.0138  | 0.0040 | 0.773   |
| A → A (same hospital)   | LightGBM (first 48 h only) | 1.42%           | 1.15%             | 0.81 [0.69, 0.97] | 0.22 [0.04, 0.38]  | 0.81 [0.72, 0.91] | 0.0139  | 0.0046 | 0.769   |
| A → B (unseen hospital) | LightGBM (full records)    | 0.95%           | 0.68%             | 0.72 [0.67, 0.79] | 0.34 [0.25, 0.41]  | 0.66 [0.60, 0.73] | 0.0094  | 0.0031 | 0.683   |
| A → B (unseen hospital) | LightGBM (first 48 h only) | 0.95%           | 0.71%             | 0.74 [0.69, 0.81] | 0.30 [0.22, 0.38]  | 0.73 [0.67, 0.79] | 0.0094  | 0.0029 | 0.701   |

**Full record**

| test                    | model                      | observed rate   | mean prediction   | E/O [95% CI]      | CITL [95% CI]        | slope [95% CI]    | Brier   | ECE    | AUROC   |
|:------------------------|:---------------------------|:----------------|:------------------|:------------------|:---------------------|:------------------|:--------|:-------|:--------|
| Internal test           | LightGBM (full records)    | 1.81%           | 1.89%             | 1.04 [0.93, 1.16] | −0.05 [−0.17, 0.08]  | 0.93 [0.87, 1.01] | 0.0169  | 0.0035 | 0.852   |
| Internal test           | LightGBM (first 48 h only) | 1.81%           | 1.32%             | 0.73 [0.67, 0.80] | 0.34 [0.24, 0.43]    | 1.01 [0.94, 1.08] | 0.0170  | 0.0054 | 0.827   |
| A → A (same hospital)   | LightGBM (full records)    | 2.17%           | 2.08%             | 0.96 [0.82, 1.12] | 0.05 [−0.13, 0.23]   | 0.75 [0.67, 0.86] | 0.0209  | 0.0078 | 0.822   |
| A → A (same hospital)   | LightGBM (first 48 h only) | 2.17%           | 1.43%             | 0.66 [0.59, 0.74] | 0.45 [0.33, 0.58]    | 0.86 [0.78, 0.94] | 0.0206  | 0.0075 | 0.793   |
| A → B (unseen hospital) | LightGBM (full records)    | 1.41%           | 1.76%             | 1.25 [1.13, 1.39] | −0.28 [−0.43, −0.15] | 0.57 [0.53, 0.60] | 0.0157  | 0.0097 | 0.762   |
| A → B (unseen hospital) | LightGBM (first 48 h only) | 1.41%           | 0.77%             | 0.55 [0.52, 0.58] | 0.62 [0.56, 0.68]    | 0.83 [0.79, 0.88] | 0.0138  | 0.0064 | 0.733   |

### Recalibration on B

![](figures/readme/recalibration.png)

Values are the mean ± std of 5 repeats (B test set, first 48 hours):

| strategy                      | patients from B   | E/O         | slope       | ECE             | utility        | caught on time   | patients with a false alarm   |
|:------------------------------|:------------------|:------------|:------------|:----------------|:---------------|:-----------------|:------------------------------|
| No adaptation                 | 0                 | 0.76        | 0.75        | 0.0029          | 0.023          | 40%              | 23%                           |
| Re-pick threshold on B sample | 250               | 0.76 ± 0.00 | 0.75 ± 0.00 | 0.0029 ± 0.0000 | 0.011 ± 0.015  | 38%              | 24%                           |
| Re-pick threshold on B sample | 1,000             | 0.76 ± 0.00 | 0.75 ± 0.00 | 0.0029 ± 0.0000 | 0.014 ± 0.009  | 31%              | 18%                           |
| Re-pick threshold on B sample | 5,000             | 0.76 ± 0.00 | 0.75 ± 0.00 | 0.0029 ± 0.0000 | 0.022 ± 0.001  | 44%              | 26%                           |
| Platt recalibration           | 250               | 1.06 ± 0.40 | 1.04 ± 0.20 | 0.0033 ± 0.0014 | −0.000 ± 0.042 | 42%              | 29%                           |
| Platt recalibration           | 1,000             | 0.99 ± 0.27 | 1.24 ± 0.08 | 0.0023 ± 0.0011 | 0.019 ± 0.006  | 33%              | 19%                           |
| Platt recalibration           | 5,000             | 1.04 ± 0.06 | 1.02 ± 0.06 | 0.0010 ± 0.0002 | 0.021 ± 0.002  | 45%              | 28%                           |
| Isotonic recalibration        | 250               | 1.06 ± 0.39 | 0.58 ± 0.27 | 0.0036 ± 0.0017 | 0.014 ± 0.014  | 49%              | 32%                           |
| Isotonic recalibration        | 1,000             | 0.99 ± 0.27 | 0.97 ± 0.07 | 0.0025 ± 0.0011 | 0.010 ± 0.012  | 35%              | 23%                           |
| Isotonic recalibration        | 5,000             | 1.04 ± 0.06 | 0.96 ± 0.06 | 0.0013 ± 0.0003 | 0.012 ± 0.012  | 51%              | 34%                           |

### Subgroups

![](figures/readme/subgroups.png)

**Internal test**

| attribute   | group        | patients   | sepsis   | median stay (h)   | utility [95% CI]     | AUROC first 48 h [95% CI]   | caught on time   | patients with a false alarm   | E/O (first 48 h)   |
|:------------|:-------------|:-----------|:---------|:------------------|:---------------------|:----------------------------|:-----------------|:------------------------------|:-------------------|
| Age         | < 45         | 926        | 7.2%     | 37                | 0.428 [0.336, 0.506] | 0.800 [0.751, 0.848]        | 85%              | 31%                           | 0.85               |
| Age         | 45–64        | 2,238      | 6.8%     | 38                | 0.454 [0.389, 0.514] | 0.843 [0.815, 0.867]        | 84%              | 30%                           | 1.06               |
| Age         | 65–79        | 2,079      | 7.8%     | 39                | 0.485 [0.426, 0.539] | 0.804 [0.766, 0.840]        | 81%              | 30%                           | 1.02               |
| Age         | 80 +         | 808        | 7.2%     | 40                | 0.371 [0.257, 0.472] | 0.791 [0.719, 0.853]        | 78%              | 31%                           | 0.85               |
| Sex         | Female       | 2,605      | 6.2%     | 39                | 0.427 [0.364, 0.485] | 0.804 [0.765, 0.839]        | 83%              | 31%                           | 1.15               |
| Sex         | Male         | 3,446      | 8.1%     | 38                | 0.464 [0.415, 0.512] | 0.820 [0.795, 0.840]        | 82%              | 30%                           | 0.89               |
| ICU type    | Medical ICU  | 1,877      | 8.4%     | 38                | 0.450 [0.386, 0.507] | 0.800 [0.762, 0.831]        | 84%              | 38%                           | 0.89               |
| ICU type    | Surgical ICU | 1,897      | 4.7%     | 38                | 0.391 [0.295, 0.466] | 0.814 [0.765, 0.851]        | 75%              | 21%                           | 1.22               |
| ICU type    | Not recorded | 2,277      | 8.5%     | 38                | 0.479 [0.420, 0.534] | 0.814 [0.787, 0.844]        | 84%              | 32%                           | 0.96               |
| Hospital    | A            | 3,051      | 8.8%     | 39                | 0.446 [0.399, 0.492] | 0.773 [0.740, 0.800]        | 82%              | 37%                           | 0.97               |
| Hospital    | B            | 3,000      | 5.7%     | 38                | 0.458 [0.399, 0.512] | 0.855 [0.824, 0.882]        | 82%              | 24%                           | 0.99               |

**A → B**

| attribute   | group        | patients   | sepsis   | median stay (h)   | utility [95% CI]     | AUROC first 48 h [95% CI]   | caught on time   | patients with a false alarm   | E/O (first 48 h)   |
|:------------|:-------------|:-----------|:---------|:------------------|:---------------------|:----------------------------|:-----------------|:------------------------------|:-------------------|
| Age         | < 45         | 3,387      | 5.9%     | 37                | 0.254 [0.195, 0.315] | 0.648 [0.599, 0.691]        | 67%              | 32%                           | 0.68               |
| Age         | 45–64        | 7,709      | 5.5%     | 38                | 0.252 [0.205, 0.295] | 0.690 [0.663, 0.716]        | 67%              | 35%                           | 0.72               |
| Age         | 65–79        | 6,582      | 5.9%     | 39                | 0.282 [0.237, 0.326] | 0.679 [0.646, 0.718]        | 71%              | 39%                           | 0.79               |
| Age         | 80 +         | 2,322      | 5.6%     | 39                | 0.250 [0.174, 0.320] | 0.723 [0.684, 0.758]        | 71%              | 35%                           | 0.63               |
| Sex         | Female       | 9,268      | 5.3%     | 38                | 0.272 [0.233, 0.311] | 0.688 [0.665, 0.713]        | 70%              | 34%                           | 0.76               |
| Sex         | Male         | 10,732     | 6.0%     | 39                | 0.255 [0.217, 0.288] | 0.678 [0.655, 0.702]        | 68%              | 37%                           | 0.69               |
| ICU type    | Medical ICU  | 6,923      | 5.6%     | 38                | 0.178 [0.130, 0.225] | 0.688 [0.663, 0.714]        | 71%              | 46%                           | 0.80               |
| ICU type    | Surgical ICU | 6,982      | 6.1%     | 39                | 0.299 [0.253, 0.339] | 0.676 [0.648, 0.707]        | 71%              | 39%                           | 0.75               |
| ICU type    | Not recorded | 6,095      | 5.3%     | 38                | 0.312 [0.268, 0.358] | 0.675 [0.636, 0.711]        | 64%              | 20%                           | 0.56               |

**Difference between the best and the worst group**

| test          | attribute   | metric             | best − worst                | difference [95% CI]   | result              |
|:--------------|:------------|:-------------------|:----------------------------|:----------------------|:--------------------|
| Internal test | Age         | utility            | 65–79 − 80 +                | 0.114 [−0.002, 0.230] | not distinguishable |
| Internal test | Age         | AUROC (first 48 h) | 45–64 − 80 +                | 0.052 [−0.006, 0.122] | not distinguishable |
| Internal test | Sex         | utility            | Male − Female               | 0.037 [−0.040, 0.114] | not distinguishable |
| Internal test | Sex         | AUROC (first 48 h) | Male − Female               | 0.016 [−0.030, 0.062] | not distinguishable |
| Internal test | ICU type    | utility            | Not recorded − Surgical ICU | 0.088 [−0.010, 0.199] | not distinguishable |
| Internal test | ICU type    | AUROC (first 48 h) | Surgical ICU − Medical ICU  | 0.014 [−0.042, 0.073] | not distinguishable |
| Internal test | Hospital    | utility            | B − A                       | 0.012 [−0.064, 0.083] | not distinguishable |
| Internal test | Hospital    | AUROC (first 48 h) | B − A                       | 0.083 [0.037, 0.118]  | significant         |
| A → B         | Age         | utility            | 65–79 − 80 +                | 0.032 [−0.053, 0.122] | not distinguishable |
| A → B         | Age         | AUROC (first 48 h) | 80 + − < 45                 | 0.074 [0.010, 0.143]  | significant         |
| A → B         | Sex         | utility            | Female − Male               | 0.017 [−0.031, 0.071] | not distinguishable |
| A → B         | Sex         | AUROC (first 48 h) | Female − Male               | 0.010 [−0.024, 0.046] | not distinguishable |
| A → B         | ICU type    | utility            | Not recorded − Medical ICU  | 0.134 [0.069, 0.199]  | significant         |
| A → B         | ICU type    | AUROC (first 48 h) | Medical ICU − Not recorded  | 0.013 [−0.024, 0.060] | not distinguishable |
## Findings

1. **On its own patient mix the model is well calibrated.** On the internal test, in the first 48 hours, E/O 0.98 [0.88, 1.12], slope 1.05 [0.98, 1.13]. When the model says "5% risk", about 5% of those hours really carry the sepsis label.
2. **In another hospital calibration breaks down.** The model trained on A underestimates the risk in the first 48 hours of B (E/O 0.72 [0.67, 0.79]; the mean prediction is ~28% below the true rate), and its predictions are too extreme (slope 0.66 [0.60, 0.73]). The same model is slightly off on A's own test patients too (E/O 0.83, slope 0.83); on B the shift grows.
3. **The shortcut distorts calibration too.** The main model's E/O on B is 1.25 on the full record (overestimating the risk) and 0.72 in the first 48 hours (underestimating): the direction of the error depends on which hours are looked at. Because "still being recorded" raises the sepsis rate at late hours, the model trained on the first 48 hours (which never saw those hours) clearly underestimates the risk on the full record (E/O 0.55–0.73). A calibration assessment on the full record would therefore be misleading.
4. **Local data fixes calibration, not the alarms.** With 5,000 patients from B, Platt scaling makes the calibration almost perfect (E/O 1.04 ± 0.06, slope 1.02). With 250 patients the result depends on luck (std of E/O across repeats 0.40). But when A's probability threshold is applied to the calibrated predictions, utility does not change: without adaptation 0.023, with Platt 0.021 ± 0.002, with the threshold re-chosen 0.022 ± 0.001, with isotonic 0.012 ± 0.012. So **calibration is not the reason the threshold does not transfer between hospitals**: the model cannot rank patients well enough on B (AUROC 0.701). This confirms, by another route, stage 11's finding that "changing only the threshold is not enough; fine-tuning is needed".
5. **On the internal test there is no significant utility difference between subgroups.** The lowest group is age 80+ (0.371; difference from the best group 0.114 [−0.002, 0.230], borderline). The only significant difference is by hospital: AUROC is higher for B's patients (0.083 [0.037, 0.118]). This is a hospital difference, not a demographic one (see stages 2 and 9).
6. **On B, medical-ICU patients fare worse, but the reason is the alarm burden, not the ranking.** Utility is 0.178 in the medical ICU and 0.312 for patients with no unit recorded (difference 0.134 [0.069, 0.199], significant). The AUROCs are almost the same (0.688 vs. 0.675). The difference comes from false alarms: in the medical ICU 46% of non-septic patients get at least one alarm, among patients with no unit recorded 20%. The unit fields (Unit1/Unit2) are model inputs and are missing for almost half of A's patients; the model seems to have linked "unit unknown" with low risk (E/O 0.56 in this group).
7. **On B the discrimination is lower in young patients.** AUROC is 0.648 under 45 and 0.723 over 80 (difference 0.074 [0.010, 0.143]). The interval is close to zero and 14 differences were tested in total; at the 5% level about 0.7 of them are expected to come out "significant" by chance. So this finding is weak; the hospital and unit differences are clearly away from zero.

## What does it mean?

- **The risk percentage is trustworthy in its own hospital, not in a new one.** If the risk number shown in the dashboard is to be used in a new hospital, it should be recalibrated with at least ~1,000 (preferably ~5,000) local patients. This is a cheap step: the model is not retrained, only two numbers are fitted.
- **Calibration does not solve the alarm problem.** Good alarms in a new hospital need fine-tuning as in stage 11. Calibration and fine-tuning answer different questions: one asks "is the number right?", the other "are we catching the right patients?".
- **No clear unfairness by sex or age was seen**, but the alarm burden varies strongly with the ICU type. In real use the threshold should be monitored per unit, and removing "record-keeping habit" signals such as a missing unit field from the model should be considered (stages 13 and 14 follow this up).

**Limitations:**

- The dataset has no ethnicity, insurance or socioeconomic information; the fairness analysis is limited to age, sex and ICU type. Sex is coded as binary in the dataset.
- Calibration was measured against the hourly sepsis label, which by the challenge definition starts 6 hours before sepsis. So "5% risk" means something close to "the probability that sepsis starts within the next ~6 hours".
- No confidence interval was computed for E/O in the subgroups (point estimate); in small groups (e.g. age 80+ on the internal test, 58 septic patients) it may be unstable.
- No correction for multiple comparisons was made; borderline findings (items 5 and 7) should be read with care.
