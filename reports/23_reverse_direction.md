# 23. The Shorter-Model Rule in the Other Direction

## Question

Report 22 found that shorter models, chosen on hospital A alone, transfer better to hospital B. The idea had come from hospital B's results, and only one direction was tested. Does the same rule help from hospital B to hospital A?

## Method

- **Models:** ten LightGBM models with the main settings and the seeds of report 21, trained on hospital B's training patients with early stopping on its validation patients.
- **Rule:** the one-standard-error rule of report 22, unchanged. It kept 10–20 trees; early stopping had kept 35–108.
- **New hospital:** all of hospital A. No model trained on hospital B had been scored there before.
- **Decided in advance:** the main comparison is the rule minus early stopping, average of the ten seeds, utility on hospital A's first 48 hours. This was committed before the models were trained (commit `104c1f7`).
- **Statistics:** paired patient-level bootstrap (1,000 resamples), Holm's correction over all 12 differences here.

## Results

![The rule in both directions, ten seeds each](figures/reverse_direction.png)

| Test set | Records | Early stopping, mean ± SD | The rule, mean ± SD | Ensemble, early stopping | Ensemble, the rule | SIRS |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Hospital B (home) | complete | 0.454 ± 0.011 | 0.433 ± 0.012 | 0.460 | 0.443 | 0.107 |
| Hospital B (home) | first 48 h | 0.272 ± 0.013 | 0.243 ± 0.016 | 0.293 | 0.257 | 0.020 |
| Hospital A (new) | complete | 0.321 ± 0.011 | 0.308 ± 0.012 | 0.332 | 0.338 | 0.081 |
| Hospital A (new) | first 48 h | 0.043 ± 0.015 | 0.006 ± 0.032 | 0.050 | 0.019 | 0.012 |

### Differences (95% interval, Holm-adjusted p)

| Test set | Records | The rule − early stopping, average model | The rule − early stopping, ensemble | Ensemble with the rule − SIRS |
|---|---|:---:|:---:|:---:|
| Hospital B (home) | complete | −0.021 [−0.035, −0.008], adjusted p 0.014 | −0.018 [−0.042, +0.007], adjusted p 0.476 | +0.333 [+0.259, +0.405], adjusted p <0.001 |
| Hospital B (home) | first 48 h | −0.029 [−0.050, −0.009], adjusted p 0.023 | −0.036 [−0.063, −0.010], adjusted p 0.032 | +0.231 [+0.137, +0.314], adjusted p <0.001 |
| Hospital A (new) | complete | −0.012 [−0.018, −0.007], adjusted p <0.001 | +0.006 [−0.006, +0.018], adjusted p 0.709 | +0.257 [+0.236, +0.278], adjusted p <0.001 |
| Hospital A (new) | first 48 h | −0.037 [−0.045, −0.028], adjusted p <0.001 | −0.031 [−0.043, −0.019], adjusted p <0.001 | +0.007 [−0.036, +0.045], adjusted p 0.752 |

### Both directions, new hospital, first 48 h

| Direction | Early stopping | The rule | Seeds that improve |
|---|:---:|:---:|:---:|
| A → B (report 22) | 0.036 ± 0.030 | 0.073 ± 0.009 | 9 of 10 |
| B → A | 0.043 ± 0.015 | 0.006 ± 0.032 | 2 of 10 |

## Findings

1. **The rule does not hold in the other direction; it hurts.** On hospital A's first 48 hours utility falls from 0.043 ± 0.015 to 0.006 ± 0.032 (−0.037 [−0.045, −0.028], adjusted p <0.001); 8 of 10 seeds get worse. The ensemble falls too (−0.031 [−0.043, −0.019], adjusted p <0.001). The change is as large as the gain from A to B, with the opposite sign.
2. **So shorter training is not a general way to improve transfer.** The recommendation in report 22, to prefer the shorter model for an unseen hospital, is withdrawn. From one hospital's data alone we cannot tell which way it goes.
3. **Models trained on B were already short.** Early stopping kept 35–108 trees there, against 69–284 on hospital A, so the rule may cut models that had nothing to spare. The strong link between length and transfer seen from A to B (rank correlation −0.94) is absent here (0.02). This is a possible reason, not a tested one.
4. **Weak transfer itself holds in both directions.** On the first 48 hours, models trained on B score 0.272 ± 0.013 at home and 0.043 ± 0.015 on A; models trained on A score 0.171 ± 0.012 at home and 0.036 ± 0.030 on B. (Fine-tuning, the remedy, was tested on hospital B only.)
5. **At home the rule costs performance here too** (−0.029 [−0.050, −0.009], adjusted p 0.023).

## Limits

- Two hospitals give two directions, and they disagree. A third hospital could show which one is the exception.
- Report 22's intervals and p-values were correct for hospital B's patients. They could not show whether the effect carries over to another pair of hospitals; only this test could.
