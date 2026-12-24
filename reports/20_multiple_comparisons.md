# 20. Correction for Multiple Comparisons

## Question

The reports call a difference significant when its 95% interval excludes zero, one comparison at a time. With many comparisons some will pass by chance. Which findings survive a correction?

## Method

- **Tests:** every paired or between-group difference with a saved interval in reports 8–15 and 19: 135 entries, 128 of them different (some comparisons appear in more than one report).
- **p-values:** two-sided, from the estimate and the width of its bootstrap interval (normal approximation). Counting bootstrap draws below zero cannot give a p-value under about 0.002 with 1,000 draws, too coarse for this many tests.
- **Best-minus-worst gaps:** reports 12–14 compare the best and the worst subgroup, chosen after seeing the scores. Their p-values are first multiplied by the number of possible group pairs (3 for ICU units, 6 for age).
- **Correction:** Holm's method, which keeps the chance of any false positive at or below 5% and stays valid when tests share patients. It is applied within each report and, as the strictest reading, over all different tests at once.
- **Defined afterwards:** the families (one per report) were set after the results were known. The all-tests column does not depend on that choice.

## Results

Of 71 different comparisons called significant, **46 hold within their report and 40 hold over all tests**.

| Family                                    |   Tests |   Significant in the report |   After Holm within the report |   After Holm over all tests |
|:------------------------------------------|--------:|----------------------------:|-------------------------------:|----------------------------:|
| Models, complete records (report 8)       |      15 |                          11 |                              5 |                           2 |
| Models, first 48 h (report 9)             |       8 |                           5 |                              4 |                           4 |
| Training without the shortcut (report 10) |      18 |                           8 |                              4 |                           4 |
| Hospital adaptation (report 11)           |      14 |                           7 |                              5 |                           4 |
| Subgroups (report 12)                     |      14 |                           3 |                              2 |                           2 |
| ICU-unit fields (report 13)               |      18 |                           7 |                              2 |                           2 |
| Per-unit thresholds (report 14)           |      16 |                           9 |                              7 |                           6 |
| Challenge winner (report 15)              |      12 |                           8 |                              8 |                           8 |
| Tuning (report 19)                        |      20 |                          16 |                             12 |                          11 |

### Significant before, but not after at least one correction

| Report   | Test set              | Comparison                                           | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                 |
|:---------|:----------------------|:-----------------------------------------------------|:------------------------|:-------|:----------------------|:------------------|:------------------------|
| 8        | internal              | LightGBM − LightGBM without time                     | +0.033 [+0.009, +0.057] | 0.007  | 0.068                 | 0.567             | no longer significant   |
| 8        | internal              | LightGBM without time − Transformer                  | +0.054 [+0.021, +0.088] | 0.002  | 0.021                 | 0.150             | holds within its report |
| 8        | A → A                 | LightGBM − LightGBM without time                     | +0.057 [+0.024, +0.090] | <0.001 | 0.009                 | 0.064             | holds within its report |
| 8        | A → A                 | LightGBM − Transformer                               | +0.042 [+0.005, +0.077] | 0.022  | 0.130                 | 1.000             | no longer significant   |
| 8        | A → A                 | Transformer − GRU                                    | +0.055 [+0.015, +0.095] | 0.007  | 0.068                 | 0.561             | no longer significant   |
| 8        | A → B                 | LightGBM − LightGBM without time                     | +0.022 [+0.005, +0.039] | 0.009  | 0.073                 | 0.724             | no longer significant   |
| 8        | A → B                 | LightGBM without time − Transformer                  | −0.032 [−0.052, −0.012] | 0.002  | 0.025                 | 0.193             | holds within its report |
| 8        | A → A minus A → B     | loss of LightGBM − Transformer                       | +0.052 [+0.012, +0.091] | 0.010  | 0.073                 | 0.796             | no longer significant   |
| 8        | A → A minus A → B     | loss of GRU − Transformer                            | +0.052 [+0.006, +0.097] | 0.024  | 0.130                 | 1.000             | no longer significant   |
| 9        | A → B                 | Transformer − LightGBM without time                  | −0.026 [−0.050, −0.002] | 0.037  | 0.146                 | 1.000             | no longer significant   |
| 10       | internal              | trained on 48 h without time − LightGBM              | −0.028 [−0.058, −0.000] | 0.052  | 0.577                 | 1.000             | no longer significant   |
| 10       | internal              | trained on 48 h without time − trained on 48 h       | −0.024 [−0.047, −0.002] | 0.034  | 0.403                 | 1.000             | no longer significant   |
| 10       | A → B                 | trained on 48 h − LightGBM                           | +0.020 [+0.003, +0.036] | 0.020  | 0.257                 | 1.000             | no longer significant   |
| 10       | A → B                 | trained on 48 h without time − trained on 48 h       | −0.020 [−0.034, −0.005] | 0.008  | 0.108                 | 0.614             | no longer significant   |
| 11       | B, 1,000 patients     | fine-tuning − threshold only                         | +0.012 [+0.003, +0.023] | 0.019  | 0.175                 | 1.000             | no longer significant   |
| 11       | B, 1,000 patients     | B-only model − fine-tuning                           | −0.008 [−0.017, −0.000] | 0.048  | 0.383                 | 1.000             | no longer significant   |
| 11       | B, 10,000 patients    | B-only model − fine-tuning                           | −0.047 [−0.077, −0.015] | 0.003  | 0.030                 | 0.253             | holds within its report |
| 12       | A → B                 | age, AUROC, first 48 h: 80+ − <45                    | +0.074 [+0.010, +0.143] | 0.174  | 1.000                 | 1.000             | no longer significant   |
| 13       | internal              | without unit fields − LightGBM                       | −0.013 [−0.026, −0.000] | 0.044  | 0.616                 | 1.000             | no longer significant   |
| 13       | A → B                 | surgical ICU: without unit fields − LightGBM         | −0.019 [−0.033, −0.005] | 0.010  | 0.165                 | 0.796             | no longer significant   |
| 13       | A → A                 | LightGBM: unit not recorded − surgical ICU           | +0.207 [+0.018, +0.434] | 0.150  | 1.000                 | 1.000             | no longer significant   |
| 13       | A → A                 | without unit fields: medical ICU − surgical ICU      | +0.225 [+0.037, +0.466] | 0.119  | 1.000                 | 1.000             | no longer significant   |
| 13       | A → B                 | without unit fields: unit not recorded − medical ICU | +0.089 [+0.024, +0.152] | 0.019  | 0.287                 | 1.000             | no longer significant   |
| 14       | internal              | equal false alarms − one threshold                   | −0.018 [−0.031, −0.006] | 0.004  | 0.042                 | 0.351             | holds within its report |
| 14       | A → B                 | equal false alarms (B) − one threshold (B)           | +0.013 [+0.003, +0.022] | 0.010  | 0.087                 | 0.756             | no longer significant   |
| 14       | internal              | equal false alarms: unit not recorded − surgical ICU | +0.097 [+0.001, +0.215] | 0.231  | 1.000                 | 1.000             | no longer significant   |
| 19       | internal, full record | tuned − main model                                   | −0.014 [−0.027, −0.001] | 0.041  | 0.256                 | 1.000             | no longer significant   |
| 19       | internal, full record | tuned − main settings retrained                      | +0.016 [+0.001, +0.032] | 0.037  | 0.256                 | 1.000             | no longer significant   |
| 19       | internal, first 48 h  | tuned − main settings retrained                      | +0.024 [+0.000, +0.048] | 0.045  | 0.256                 | 1.000             | no longer significant   |
| 19       | A → B, full record    | tuned − main model                                   | +0.018 [+0.007, +0.030] | 0.002  | 0.015                 | 0.146             | holds within its report |
| 19       | A → B, first 48 h     | tuned − SIRS                                         | +0.028 [+0.005, +0.049] | 0.014  | 0.112                 | 1.000             | no longer significant   |

## Findings

1. **The main conclusions hold under the strictest correction.** LightGBM beats SIRS on the internal first 48 hours (+0.224 [+0.169, +0.280], adjusted p <0.001 within its report, <0.001 over all tests). Fine-tuning with 10,000 local patients beats no adaptation (+0.132 [+0.094, +0.169], adjusted p <0.001 within its report, <0.001 over all tests). The challenge winner keeps more signal than LightGBM on hospital B's first 48 hours (+0.070 [+0.050, +0.091], adjusted p <0.001 within its report, <0.001 over all tests). On hospital B, medical-ICU patients score lower than patients with no recorded unit (+0.134 [+0.069, +0.199], adjusted p 0.002 within its report, 0.014 over all tests).
2. **The utility gain from equal-false-alarm thresholds is no longer significant** (+0.013 [+0.003, +0.022], adjusted p 0.087 within its report, 0.756 over all tests). The rule still balances false alarms across units; the supported claim is that it does so without a measurable loss of utility, not that it raises utility.
3. **The age difference in AUROC on hospital B is no longer significant** (+0.074 [+0.010, +0.143], adjusted p 1.000 within its report, 1.000 over all tests). Report 12 already called it weak.
4. **The small gains from tuning are no longer significant** (tuned − main settings retrained, internal first 48 h: +0.024 [+0.000, +0.048], adjusted p 0.256 within its report, 1.000 over all tests). The larger shift from retraining alone holds (−0.044 [−0.069, −0.020], adjusted p 0.004 within its report, 0.040 over all tests).
5. **The advantage of fine-tuning over a B-only model at 10,000 patients depends on the correction** (B-only − fine-tuning: −0.047 [−0.077, −0.015], adjusted p 0.030 within its report, 0.253 over all tests).
6. **A correction does not replace several seeds.** The advantage of the model without time features on hospital B survives even the strictest correction (+0.037 [+0.022, +0.053], adjusted p <0.001 within its report, <0.001 over all tests), and so does the medical-ICU gain without the unit fields (+0.037 [+0.018, +0.057], adjusted p 0.004 within its report, 0.019 over all tests); neither was consistent over three training seeds (reports 10 and 13). The intervals measure which patients were drawn, not how training happened to go, so a small p-value from a single seed is not enough.

## Limits

- "No longer significant" does not mean "no difference"; Holm's method is conservative, more so for tests that share patients.
- With p-values counted from the draws instead, 6 of the entries that hold within their report would not: LightGBM without time − Transformer (internal, report 8); LightGBM − LightGBM without time (A → A, report 8); LightGBM without time − Transformer (A → B, report 8); B-only model − fine-tuning (B, 10,000 patients, report 11); equal false alarms − one threshold (internal, report 14); tuned − main model (A → B, full record, report 19). Part of this is the 0.002 floor; these entries are the least certain of those that hold.
- Not covered: reports 21 and 22, written later and corrected within themselves; the decision curves (report 18), whose intervals are read threshold by threshold, and estimates that are not comparisons (calibration, the shortcut check).

## All comparisons

### Models, complete records (report 8)

| Test set          | Comparison                               | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                 |
|:------------------|:-----------------------------------------|:------------------------|:-------|:----------------------|:------------------|:------------------------|
| internal          | LightGBM − LightGBM without time         | +0.033 [+0.009, +0.057] | 0.007  | 0.068                 | 0.567             | no longer significant   |
| internal          | LightGBM − Transformer                   | +0.086 [+0.060, +0.113] | <0.001 | <0.001                | <0.001            | holds in both           |
| internal          | Transformer − GRU                        | −0.004 [−0.034, +0.026] | 0.799  | 0.999                 | 1.000             | not significant before  |
| internal          | LightGBM without time − Transformer      | +0.054 [+0.021, +0.088] | 0.002  | 0.021                 | 0.150             | holds within its report |
| A → A             | LightGBM − LightGBM without time         | +0.057 [+0.024, +0.090] | <0.001 | 0.009                 | 0.064             | holds within its report |
| A → A             | LightGBM − Transformer                   | +0.042 [+0.005, +0.077] | 0.022  | 0.130                 | 1.000             | no longer significant   |
| A → A             | Transformer − GRU                        | +0.055 [+0.015, +0.095] | 0.007  | 0.068                 | 0.561             | no longer significant   |
| A → A             | LightGBM without time − Transformer      | −0.015 [−0.059, +0.029] | 0.500  | 0.999                 | 1.000             | not significant before  |
| A → B             | LightGBM − LightGBM without time         | +0.022 [+0.005, +0.039] | 0.009  | 0.073                 | 0.724             | no longer significant   |
| A → B             | LightGBM − Transformer                   | −0.010 [−0.026, +0.007] | 0.260  | 0.780                 | 1.000             | not significant before  |
| A → B             | Transformer − GRU                        | +0.108 [+0.087, +0.129] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B             | LightGBM without time − Transformer      | −0.032 [−0.052, −0.012] | 0.002  | 0.025                 | 0.193             | holds within its report |
| A → A minus A → B | loss of LightGBM − Transformer           | +0.052 [+0.012, +0.091] | 0.010  | 0.073                 | 0.796             | no longer significant   |
| A → A minus A → B | loss of GRU − Transformer                | +0.052 [+0.006, +0.097] | 0.024  | 0.130                 | 1.000             | no longer significant   |
| A → A minus A → B | loss of LightGBM − LightGBM without time | +0.035 [−0.003, +0.072] | 0.066  | 0.265                 | 1.000             | not significant before  |

### Models, first 48 h (report 9)

| Test set   | Comparison                          | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                |
|:-----------|:------------------------------------|:------------------------|:-------|:----------------------|:------------------|:-----------------------|
| internal   | LightGBM − LightGBM without time    | +0.023 [−0.006, +0.054] | 0.140  | 0.420                 | 1.000             | not significant before |
| internal   | LightGBM − Transformer              | +0.132 [+0.088, +0.173] | <0.001 | <0.001                | <0.001            | holds in both          |
| internal   | Transformer − LightGBM without time | −0.110 [−0.158, −0.062] | <0.001 | <0.001                | <0.001            | holds in both          |
| internal   | LightGBM − SIRS                     | +0.224 [+0.169, +0.280] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → B      | LightGBM − LightGBM without time    | −0.037 [−0.053, −0.022] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → B      | LightGBM − Transformer              | −0.011 [−0.035, +0.014] | 0.380  | 0.759                 | 1.000             | not significant before |
| A → B      | Transformer − LightGBM without time | −0.026 [−0.050, −0.002] | 0.037  | 0.146                 | 1.000             | no longer significant  |
| A → B      | LightGBM − SIRS                     | −0.012 [−0.041, +0.018] | 0.437  | 0.759                 | 1.000             | not significant before |

### Training without the shortcut (report 10)

| Test set   | Comparison                                           | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                |
|:-----------|:-----------------------------------------------------|:------------------------|:-------|:----------------------|:------------------|:-----------------------|
| internal   | trained on 48 h − LightGBM                           | −0.004 [−0.032, +0.022] | 0.757  | 1.000                 | 1.000             | not significant before |
| internal   | trained on 48 h without time − LightGBM              | −0.028 [−0.058, −0.000] | 0.052  | 0.577                 | 1.000             | no longer significant  |
| internal   | LightGBM without time − LightGBM                     | −0.023 [−0.054, +0.006] | 0.140  | 1.000                 | 1.000             | not significant before |
| internal   | trained on 48 h without time − LightGBM without time | −0.006 [−0.042, +0.034] | 0.761  | 1.000                 | 1.000             | not significant before |
| internal   | trained on 48 h without time − trained on 48 h       | −0.024 [−0.047, −0.002] | 0.034  | 0.403                 | 1.000             | no longer significant  |
| internal   | trained on 48 h without time − SIRS                  | +0.196 [+0.145, +0.242] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → A      | trained on 48 h − LightGBM                           | −0.015 [−0.053, +0.030] | 0.492  | 1.000                 | 1.000             | not significant before |
| A → A      | trained on 48 h without time − LightGBM              | −0.010 [−0.047, +0.027] | 0.581  | 1.000                 | 1.000             | not significant before |
| A → A      | LightGBM without time − LightGBM                     | −0.008 [−0.048, +0.035] | 0.698  | 1.000                 | 1.000             | not significant before |
| A → A      | trained on 48 h without time − LightGBM without time | −0.002 [−0.044, +0.044] | 0.922  | 1.000                 | 1.000             | not significant before |
| A → A      | trained on 48 h without time − trained on 48 h       | +0.004 [−0.034, +0.044] | 0.836  | 1.000                 | 1.000             | not significant before |
| A → A      | trained on 48 h without time − SIRS                  | +0.153 [+0.085, +0.224] | <0.001 | <0.001                | 0.002             | holds in both          |
| A → B      | trained on 48 h − LightGBM                           | +0.020 [+0.003, +0.036] | 0.020  | 0.257                 | 1.000             | no longer significant  |
| A → B      | trained on 48 h without time − LightGBM              | +0.000 [−0.015, +0.015] | 0.970  | 1.000                 | 1.000             | not significant before |
| A → B      | LightGBM without time − LightGBM                     | +0.037 [+0.022, +0.053] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → B      | trained on 48 h without time − LightGBM without time | −0.037 [−0.053, −0.020] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → B      | trained on 48 h without time − trained on 48 h       | −0.020 [−0.034, −0.005] | 0.008  | 0.108                 | 0.614             | no longer significant  |
| A → B      | trained on 48 h without time − SIRS                  | −0.011 [−0.036, +0.012] | 0.359  | 1.000                 | 1.000             | not significant before |

### Hospital adaptation (report 11)

| Test set           | Comparison                     | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                 |
|:-------------------|:-------------------------------|:------------------------|:-------|:----------------------|:------------------|:------------------------|
| B, 1,000 patients  | threshold only − no adaptation | −0.018 [−0.046, +0.009] | 0.198  | 1.000                 | 1.000             | not significant before  |
| B, 1,000 patients  | fine-tuning − no adaptation    | −0.006 [−0.032, +0.021] | 0.639  | 1.000                 | 1.000             | not significant before  |
| B, 1,000 patients  | B-only model − no adaptation   | −0.015 [−0.043, +0.015] | 0.317  | 1.000                 | 1.000             | not significant before  |
| B, 1,000 patients  | fine-tuning − threshold only   | +0.012 [+0.003, +0.023] | 0.019  | 0.175                 | 1.000             | no longer significant   |
| B, 1,000 patients  | B-only model − fine-tuning     | −0.008 [−0.017, −0.000] | 0.048  | 0.383                 | 1.000             | no longer significant   |
| B, 1,000 patients  | fine-tuning − SIRS             | +0.001 [−0.014, +0.016] | 0.850  | 1.000                 | 1.000             | not significant before  |
| B, 1,000 patients  | threshold only − SIRS          | −0.011 [−0.024, +0.002] | 0.106  | 0.741                 | 1.000             | not significant before  |
| B, 10,000 patients | threshold only − no adaptation | −0.002 [−0.004, +0.002] | 0.290  | 1.000                 | 1.000             | not significant before  |
| B, 10,000 patients | fine-tuning − no adaptation    | +0.132 [+0.094, +0.169] | <0.001 | <0.001                | <0.001            | holds in both           |
| B, 10,000 patients | B-only model − no adaptation   | +0.085 [+0.040, +0.129] | <0.001 | 0.002                 | 0.017             | holds in both           |
| B, 10,000 patients | fine-tuning − threshold only   | +0.134 [+0.096, +0.170] | <0.001 | <0.001                | <0.001            | holds in both           |
| B, 10,000 patients | B-only model − fine-tuning     | −0.047 [−0.077, −0.015] | 0.003  | 0.030                 | 0.253             | holds within its report |
| B, 10,000 patients | fine-tuning − SIRS             | +0.140 [+0.091, +0.185] | <0.001 | <0.001                | <0.001            | holds in both           |
| B, 10,000 patients | threshold only − SIRS          | +0.006 [−0.024, +0.036] | 0.685  | 1.000                 | 1.000             | not significant before  |

### Subgroups (report 12)

| Test set   | Comparison                                                   | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                |
|:-----------|:-------------------------------------------------------------|:------------------------|:-------|:----------------------|:------------------|:-----------------------|
| internal   | age, utility: 65-79 − 80+                                    | +0.114 [−0.002, +0.230] | 0.317  | 1.000                 | 1.000             | not significant before |
| internal   | age, AUROC, first 48 h: 45-64 − 80+                          | +0.052 [−0.006, +0.122] | 0.653  | 1.000                 | 1.000             | not significant before |
| internal   | sex, utility: male − female                                  | +0.037 [−0.040, +0.114] | 0.345  | 1.000                 | 1.000             | not significant before |
| internal   | sex, AUROC, first 48 h: male − female                        | +0.016 [−0.030, +0.062] | 0.485  | 1.000                 | 1.000             | not significant before |
| internal   | ICU unit, utility: unit not recorded − surgical ICU          | +0.088 [−0.010, +0.199] | 0.291  | 1.000                 | 1.000             | not significant before |
| internal   | ICU unit, AUROC, first 48 h: surgical ICU − medical ICU      | +0.014 [−0.042, +0.073] | 1.000  | 1.000                 | 1.000             | not significant before |
| internal   | hospital, utility: B − A                                     | +0.012 [−0.064, +0.083] | 0.754  | 1.000                 | 1.000             | not significant before |
| internal   | hospital, AUROC, first 48 h: B − A                           | +0.083 [+0.037, +0.118] | <0.001 | <0.001                | 0.007             | holds in both          |
| A → B      | age, utility: 65-79 − 80+                                    | +0.032 [−0.053, +0.122] | 1.000  | 1.000                 | 1.000             | not significant before |
| A → B      | age, AUROC, first 48 h: 80+ − <45                            | +0.074 [+0.010, +0.143] | 0.174  | 1.000                 | 1.000             | no longer significant  |
| A → B      | sex, utility: female − male                                  | +0.017 [−0.031, +0.071] | 0.510  | 1.000                 | 1.000             | not significant before |
| A → B      | sex, AUROC, first 48 h: female − male                        | +0.010 [−0.024, +0.046] | 0.575  | 1.000                 | 1.000             | not significant before |
| A → B      | ICU unit, utility: unit not recorded − medical ICU           | +0.134 [+0.069, +0.199] | <0.001 | 0.002                 | 0.014             | holds in both          |
| A → B      | ICU unit, AUROC, first 48 h: medical ICU − unit not recorded | +0.013 [−0.024, +0.060] | 1.000  | 1.000                 | 1.000             | not significant before |

### ICU-unit fields (report 13)

| Test set   | Comparison                                            | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                |
|:-----------|:------------------------------------------------------|:------------------------|:-------|:----------------------|:------------------|:-----------------------|
| internal   | without unit fields − LightGBM                        | −0.013 [−0.026, −0.000] | 0.044  | 0.616                 | 1.000             | no longer significant  |
| A → A      | without unit fields − LightGBM                        | +0.005 [−0.016, +0.026] | 0.634  | 1.000                 | 1.000             | not significant before |
| A → B      | without unit fields − LightGBM                        | +0.003 [−0.006, +0.012] | 0.512  | 1.000                 | 1.000             | not significant before |
| internal   | medical ICU: without unit fields − LightGBM           | −0.017 [−0.039, +0.005] | 0.123  | 1.000                 | 1.000             | not significant before |
| internal   | surgical ICU: without unit fields − LightGBM          | −0.001 [−0.030, +0.030] | 0.923  | 1.000                 | 1.000             | not significant before |
| internal   | unit not recorded: without unit fields − LightGBM     | −0.015 [−0.036, +0.005] | 0.137  | 1.000                 | 1.000             | not significant before |
| A → A      | medical ICU: without unit fields − LightGBM           | +0.022 [−0.014, +0.063] | 0.276  | 1.000                 | 1.000             | not significant before |
| A → A      | surgical ICU: without unit fields − LightGBM          | +0.001 [−0.045, +0.046] | 0.963  | 1.000                 | 1.000             | not significant before |
| A → A      | unit not recorded: without unit fields − LightGBM     | −0.004 [−0.035, +0.023] | 0.773  | 1.000                 | 1.000             | not significant before |
| A → B      | medical ICU: without unit fields − LightGBM           | +0.037 [+0.018, +0.057] | <0.001 | 0.004                 | 0.019             | holds in both          |
| A → B      | surgical ICU: without unit fields − LightGBM          | −0.019 [−0.033, −0.005] | 0.010  | 0.165                 | 0.796             | no longer significant  |
| A → B      | unit not recorded: without unit fields − LightGBM     | −0.008 [−0.020, +0.004] | 0.188  | 1.000                 | 1.000             | not significant before |
| internal   | LightGBM: unit not recorded − surgical ICU            | +0.088 [−0.010, +0.199] | 0.291  | 1.000                 | 1.000             | not significant before |
| internal   | without unit fields: unit not recorded − surgical ICU | +0.074 [−0.025, +0.183] | 0.485  | 1.000                 | 1.000             | not significant before |
| A → A      | LightGBM: unit not recorded − surgical ICU            | +0.207 [+0.018, +0.434] | 0.150  | 1.000                 | 1.000             | no longer significant  |
| A → A      | without unit fields: medical ICU − surgical ICU       | +0.225 [+0.037, +0.466] | 0.119  | 1.000                 | 1.000             | no longer significant  |
| A → B      | LightGBM: unit not recorded − medical ICU             | +0.134 [+0.069, +0.199] | <0.001 | 0.003                 | 0.014             | holds in both          |
| A → B      | without unit fields: unit not recorded − medical ICU  | +0.089 [+0.024, +0.152] | 0.019  | 0.287                 | 1.000             | no longer significant  |

### Per-unit thresholds (report 14)

| Test set   | Comparison                                                | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                 |
|:-----------|:----------------------------------------------------------|:------------------------|:-------|:----------------------|:------------------|:------------------------|
| internal   | per-unit max utility − one threshold                      | +0.002 [−0.002, +0.007] | 0.357  | 1.000                 | 1.000             | not significant before  |
| internal   | equal false alarms − one threshold                        | −0.018 [−0.031, −0.006] | 0.004  | 0.042                 | 0.351             | holds within its report |
| A → B      | per-unit max utility (A) − one threshold (A)              | −0.004 [−0.015, +0.007] | 0.495  | 1.000                 | 1.000             | not significant before  |
| A → B      | one threshold (B) − one threshold (A)                     | +0.005 [−0.001, +0.010] | 0.092  | 0.739                 | 1.000             | not significant before  |
| A → B      | per-unit max utility (B) − one threshold (B)              | −0.001 [−0.004, +0.002] | 0.641  | 1.000                 | 1.000             | not significant before  |
| A → B      | equal false alarms (B) − one threshold (B)                | +0.013 [+0.003, +0.022] | 0.010  | 0.087                 | 0.756             | no longer significant   |
| A → B      | per-unit max utility (B) − one threshold (A)              | +0.004 [−0.002, +0.010] | 0.223  | 1.000                 | 1.000             | not significant before  |
| internal   | one threshold: unit not recorded − surgical ICU           | +0.088 [−0.010, +0.199] | 0.291  | 1.000                 | 1.000             | not significant before  |
| internal   | per-unit max utility: unit not recorded − surgical ICU    | +0.091 [−0.008, +0.201] | 0.267  | 1.000                 | 1.000             | not significant before  |
| internal   | equal false alarms: unit not recorded − surgical ICU      | +0.097 [+0.001, +0.215] | 0.231  | 1.000                 | 1.000             | no longer significant   |
| A → B      | one threshold (A): unit not recorded − medical ICU        | +0.224 [+0.131, +0.325] | <0.001 | <0.001                | 0.002             | holds in both           |
| A → B      | per-unit max utility (A): unit not recorded − medical ICU | +0.219 [+0.125, +0.323] | <0.001 | <0.001                | 0.004             | holds in both           |
| A → B      | equal false alarms (A): unit not recorded − medical ICU   | +0.177 [+0.085, +0.269] | <0.001 | 0.006                 | 0.045             | holds in both           |
| A → B      | one threshold (B): unit not recorded − medical ICU        | +0.197 [+0.105, +0.295] | <0.001 | 0.002                 | 0.014             | holds in both           |
| A → B      | per-unit max utility (B): unit not recorded − medical ICU | +0.196 [+0.105, +0.293] | <0.001 | 0.002                 | 0.012             | holds in both           |
| A → B      | equal false alarms (B): unit not recorded − medical ICU   | +0.201 [+0.112, +0.288] | <0.001 | <0.001                | 0.002             | holds in both           |

### Challenge winner (report 15)

| Test set              | Comparison                  | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                |
|:----------------------|:----------------------------|:------------------------|:-------|:----------------------|:------------------|:-----------------------|
| internal, first 48 h  | challenge winner − SIRS     | +0.214 [+0.160, +0.265] | <0.001 | <0.001                | <0.001            | holds in both          |
| internal, first 48 h  | challenge winner − LightGBM | −0.010 [−0.042, +0.021] | 0.515  | 1.000                 | 1.000             | not significant before |
| internal, full record | challenge winner − SIRS     | +0.359 [+0.319, +0.398] | <0.001 | <0.001                | <0.001            | holds in both          |
| internal, full record | challenge winner − LightGBM | −0.009 [−0.026, +0.010] | 0.343  | 1.000                 | 1.000             | not significant before |
| A → A, first 48 h     | challenge winner − SIRS     | +0.191 [+0.119, +0.260] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → A, first 48 h     | challenge winner − LightGBM | +0.028 [−0.020, +0.077] | 0.256  | 1.000                 | 1.000             | not significant before |
| A → B, first 48 h     | challenge winner − SIRS     | +0.059 [+0.031, +0.085] | <0.001 | <0.001                | 0.002             | holds in both          |
| A → B, first 48 h     | challenge winner − LightGBM | +0.070 [+0.050, +0.091] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → A, full record    | challenge winner − SIRS     | +0.383 [+0.316, +0.458] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → A, full record    | challenge winner − LightGBM | +0.013 [−0.020, +0.044] | 0.446  | 1.000                 | 1.000             | not significant before |
| A → B, full record    | challenge winner − SIRS     | +0.325 [+0.289, +0.362] | <0.001 | <0.001                | <0.001            | holds in both          |
| A → B, full record    | challenge winner − LightGBM | +0.049 [+0.036, +0.062] | <0.001 | <0.001                | <0.001            | holds in both          |

### Tuning (report 19)

| Test set              | Comparison                           | Difference [95% CI]     | p      | Holm, within report   | Holm, all tests   | Verdict                 |
|:----------------------|:-------------------------------------|:------------------------|:-------|:----------------------|:------------------|:------------------------|
| internal, full record | tuned − main model                   | −0.014 [−0.027, −0.001] | 0.041  | 0.256                 | 1.000             | no longer significant   |
| internal, full record | tuned − main settings retrained      | +0.016 [+0.001, +0.032] | 0.037  | 0.256                 | 1.000             | no longer significant   |
| internal, full record | main settings retrained − main model | −0.030 [−0.044, −0.017] | <0.001 | <0.001                | 0.001             | holds in both           |
| internal, full record | main model − SIRS                    | +0.368 [+0.327, +0.408] | <0.001 | <0.001                | <0.001            | holds in both           |
| internal, full record | tuned − SIRS                         | +0.354 [+0.314, +0.395] | <0.001 | <0.001                | <0.001            | holds in both           |
| internal, first 48 h  | tuned − main model                   | −0.020 [−0.040, +0.000] | 0.056  | 0.256                 | 1.000             | not significant before  |
| internal, first 48 h  | tuned − main settings retrained      | +0.024 [+0.000, +0.048] | 0.045  | 0.256                 | 1.000             | no longer significant   |
| internal, first 48 h  | main settings retrained − main model | −0.044 [−0.069, −0.020] | <0.001 | 0.004                 | 0.040             | holds in both           |
| internal, first 48 h  | main model − SIRS                    | +0.224 [+0.169, +0.280] | <0.001 | <0.001                | <0.001            | holds in both           |
| internal, first 48 h  | tuned − SIRS                         | +0.204 [+0.148, +0.259] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B, full record    | tuned − main model                   | +0.018 [+0.007, +0.030] | 0.002  | 0.015                 | 0.146             | holds within its report |
| A → B, full record    | tuned − main settings retrained      | −0.002 [−0.010, +0.007] | 0.637  | 1.000                 | 1.000             | not significant before  |
| A → B, full record    | main settings retrained − main model | +0.020 [+0.010, +0.030] | <0.001 | <0.001                | 0.006             | holds in both           |
| A → B, full record    | main model − SIRS                    | +0.276 [+0.242, +0.311] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B, full record    | tuned − SIRS                         | +0.294 [+0.257, +0.333] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B, first 48 h     | tuned − main model                   | +0.039 [+0.022, +0.056] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B, first 48 h     | tuned − main settings retrained      | +0.001 [−0.011, +0.013] | 0.873  | 1.000                 | 1.000             | not significant before  |
| A → B, first 48 h     | main settings retrained − main model | +0.038 [+0.023, +0.054] | <0.001 | <0.001                | <0.001            | holds in both           |
| A → B, first 48 h     | main model − SIRS                    | −0.012 [−0.041, +0.018] | 0.437  | 1.000                 | 1.000             | not significant before  |
| A → B, first 48 h     | tuned − SIRS                         | +0.028 [+0.005, +0.049] | 0.014  | 0.112                 | 1.000             | no longer significant   |
