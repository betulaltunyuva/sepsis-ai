# 22. Shorter Models, Chosen Without the New Hospital

> **Later result:** the same rule was then tested from hospital B to hospital A and made transfer worse ([report 23](23_reverse_direction.md)). Read the findings below as true for A → B only.

## Question

Report 21 found, after looking at hospital B, that hospital-A models transfer better when they are cut short. That is only useful if hospital A's own data can tell us to train shorter. Can they?

## Method

- **Rule:** the one-standard-error rule [Breiman et al. 1984]: the fewest trees (in steps of 10) whose validation AUPRC is within one standard error of the best. The standard error comes from 200 patient-level bootstrap resamples.
- **Data for the choice:** the same validation patients as early stopping. Hospital B is not used.
- **Fixed in advance:** the rule and the range it chose (10 to 30 trees) were committed before the test sets were scored (commit `52203de`). No other rule, metric or grid was tried.
- **Models:** the ten seeds of report 21, cut at the chosen length; nothing is retrained. Thresholds are chosen again on validation patients.
- **Statistics:** paired patient-level bootstrap (1,000 resamples), Holm's correction over all 18 differences here.

## Results

![The rule on hospital A's validation data; utility of ten seeds before and after](figures/shorter_models.png)

Trees kept by early stopping → by the rule:

| Models | seed 42 | seed 7 | seed 123 | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | seed 6 | seed 8 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Both hospitals | 120 → **20** | 70 → **20** | 70 → **20** | 100 → **10** | 67 → **20** | 82 → **20** | 57 → **20** | 47 → **20** | 89 → **10** | 37 → **10** |
| Hospital A | 210 → **20** | 216 → **20** | 156 → **10** | 92 → **20** | 69 → **10** | 95 → **10** | 284 → **10** | 244 → **30** | 82 → **30** | 240 → **10** |

| Test set | Records | Early stopping, mean ± SD | The rule, mean ± SD | Ensemble, early stopping | Ensemble, the rule | SIRS |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Internal test (A + B) | complete | 0.439 ± 0.008 | 0.408 ± 0.011 | 0.445 | 0.422 | 0.083 |
| Internal test (A + B) | first 48 h | 0.215 ± 0.012 | 0.169 ± 0.020 | 0.235 | 0.191 | 0.008 |
| Hospital A (trained on A) | complete | 0.423 ± 0.007 | 0.411 ± 0.010 | 0.429 | 0.421 | 0.053 |
| Hospital A (trained on A) | first 48 h | 0.171 ± 0.012 | 0.153 ± 0.015 | 0.178 | 0.162 | 0.001 |
| Hospital B (trained on A) | complete | 0.274 ± 0.023 | 0.298 ± 0.007 | 0.286 | 0.305 | −0.014 |
| Hospital B (trained on A) | first 48 h | 0.036 ± 0.030 | 0.073 ± 0.009 | 0.054 | 0.077 | 0.023 |

### Differences (95% interval, Holm-adjusted p)

| Test set | Records | The rule − early stopping, average model | The rule − early stopping, ensemble | Ensemble with the rule − SIRS |
|---|---|:---:|:---:|:---:|
| Internal test (A + B) | complete | −0.031 [−0.041, −0.021], adjusted p <0.001 | −0.023 [−0.035, −0.011], adjusted p 0.002 | +0.339 [+0.295, +0.379], adjusted p <0.001 |
| Internal test (A + B) | first 48 h | −0.047 [−0.063, −0.031], adjusted p <0.001 | −0.043 [−0.068, −0.018], adjusted p 0.005 | +0.182 [+0.134, +0.231], adjusted p <0.001 |
| Hospital A (trained on A) | complete | −0.012 [−0.030, +0.004], adjusted p 0.663 | −0.009 [−0.031, +0.011], adjusted p 0.663 | +0.369 [+0.301, +0.446], adjusted p <0.001 |
| Hospital A (trained on A) | first 48 h | −0.018 [−0.046, +0.009], adjusted p 0.663 | −0.017 [−0.050, +0.016], adjusted p 0.663 | +0.160 [+0.099, +0.215], adjusted p <0.001 |
| Hospital B (trained on A) | complete | +0.024 [+0.015, +0.034], adjusted p <0.001 | +0.018 [+0.008, +0.029], adjusted p 0.005 | +0.318 [+0.281, +0.356], adjusted p <0.001 |
| Hospital B (trained on A) | first 48 h | +0.037 [+0.024, +0.050], adjusted p <0.001 | +0.023 [+0.008, +0.037], adjusted p 0.011 | +0.053 [+0.032, +0.074], adjusted p <0.001 |

## Findings

1. **From A to B, yes: hospital A's data are enough to choose models that transfer better.** The rule keeps 10–30 trees. On hospital B's first 48 hours utility rises from 0.036 ± 0.030 to 0.073 ± 0.009 (+0.037 [+0.024, +0.050], adjusted p <0.001); 9 of 10 seeds improve. The ensemble improves too (+0.023 [+0.008, +0.037], adjusted p 0.011). Ranking improves with it: the ensemble's AUROC there goes from 0.720 to 0.743.
2. **The result depends much less on the seed.** The spread over seeds on B falls from 0.030 to 0.009, and every seed scores above SIRS (0.052–0.082 vs. 0.023).
3. **It costs performance at home.** Where the test patients come from the training hospitals, shorter models are worse: internal first 48 hours 0.215 ± 0.012 → 0.169 ± 0.020 (−0.047 [−0.063, −0.031], adjusted p <0.001), all ten seeds. On hospital A alone the loss is smaller and not significant (−0.018 [−0.046, +0.009], adjusted p 0.663), which does not show that there is none.
4. **It does not replace local data.** Fine-tuning with 5,000 hospital-B patients reached 0.134 (report 11, measured on half of B), well above 0.073.

**In practice:** this report first recommended the shorter model for a hospital it has not seen. That recommendation is withdrawn, because the rule failed in the other direction (report 23). The project's main model is unchanged.

## Limits

- The rule never used hospital B, but the idea did: it came from report 21, which had seen B's results. A confirmation needs a third hospital.
- One direction only (A → B). The other direction gave the opposite result (report 23).
- One standard error is a convention, and the lengths it gives (10–30 trees) depend on the size of the validation set.
