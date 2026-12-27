# 25. Do the Records Say How Close Sepsis Is?

## Question

Report 24 showed that the alarms mark sicker patients, not approaching sepsis. Would a model that predicts the time to onset do better? Before training one, a small trial: is there any timing signal in the records?

## Method

- **Only patients who will develop sepsis.** A small LightGBM model learned to tell the hours within 12 hours of onset from earlier ones. Being sicker in general does not help it, because everyone here becomes septic. It does not see the hours in the ICU or the measurement counts.
- **Same-hour AUROC:** a near and a far hour are only compared if they are the same hour of the ICU stay, so counting hours cannot help. 0.5 is chance.
- **Control:** the same model with only age, sex, type of ICU and time in hospital before the ICU. These do not change, so whatever it finds is about the kind of patient, not about time.
- **Range:** first 48 ICU hours, before onset. Patients whose label is on from the first hour are left out. 1,754 training patients (hospital A only: 1,110), 5 seeds averaged.
- **Decided in advance** (commit `611e7b5`): the two main comparisons, and that a full time-to-onset model is worth training only if the AUROC on the internal test set is at least 0.60 and its interval lies above the values of the current risk score and the control.
- **Statistics:** patient-level bootstrap; Holm's correction over all 12 comparisons here.

![Same-hour AUROC of the timing model, the control and the current risk score](figures/timing_signal.png)

## Results

| Test set | Patients | Timing model | Control: admission data only | Current risk score | Timing − control | Timing − current risk |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Internal test | 377 | 0.60 [0.56, 0.64] | 0.56 [0.52, 0.60] | 0.55 [0.51, 0.58] | +0.039 [−0.007, +0.084] | +0.055 [+0.010, +0.098] |
| A → B | 919 | 0.57 [0.54, 0.60] | 0.54 [0.52, 0.57] | 0.55 [0.52, 0.57] | +0.030 [−0.002, +0.060] | +0.025 [−0.007, +0.055] |

### By distance to onset

| Test set | Hours compared with "more than 12 h before" | Timing model | Current risk score |
|---|---|:---:|:---:|
| Internal test | 0–6 h before | 0.62 [0.58, 0.66] | 0.58 [0.54, 0.62] |
| Internal test | 6–12 h before | 0.58 [0.54, 0.62] | 0.51 [0.47, 0.55] |
| A → B | 0–6 h before | 0.58 [0.55, 0.61] | 0.57 [0.55, 0.60] |
| A → B | 6–12 h before | 0.56 [0.53, 0.58] | 0.52 [0.49, 0.55] |

### An alarm that also needs a high timing score

Both alarms were allowed to lose the same 5 points of "caught on time" on the validation patients, as in report 24.

| Test set | Alarm | Caught on time | First alarm too early | False alarm | Utility |
|---|---|:---:|:---:|:---:|:---:|
| Internal test | Higher threshold | 76.4% | 54.3% | 24.7% | 0.435 |
| Internal test | Risk and timing score | 77.5% | 55.5% | 25.7% | 0.421 |
| Internal test | Difference (points) | +1.1 [+0.0, +2.3] | +1.1 [+0.2, +2.2] | +0.9 [+0.6, +1.2] | |
| A → B | Higher threshold | 63.0% | 45.3% | 27.6% | 0.268 |
| A → B | Risk and timing score | 63.7% | 46.0% | 28.4% | 0.264 |
| A → B | Difference (points) | +0.6 [+0.0, +1.2] | +0.7 [+0.2, +1.3] | +0.8 [+0.7, +1.0] | |

## Findings

1. **There is a timing signal, but it is weak.** At the same ICU hour the timing model tells near from far with an AUROC of 0.60 [0.56, 0.64] (adjusted p <0.001). In a new hospital it is 0.57 [0.54, 0.60].
2. **Part of it is not about time.** The control, which sees nothing that changes, reaches 0.56 [0.52, 0.60]. The timing model's lead over it is +0.039 [−0.007, +0.084] (adjusted p 0.26), so it may be chance.
3. **It does not improve the alarms.** Requiring a high timing score gave slightly more too-early first alarms than simply raising the threshold (+1.1 [+0.2, +2.2] points, adjusted p 0.16), not fewer. The new hospital shows the same.
4. **The criterion for a full model was met, but only just:** 0.601 against the required 0.60, and a lower limit of 0.563 against 0.562 for the control. We still do not recommend training it. The criterion turned out to be too lenient: it did not ask for a clear lead over the control, for the same level in a new hospital, or for better alarms, and none of these is the case.
5. **Validation looked better than the test** (0.64 against 0.60). The training was stopped at the best validation score, which flatters it.

**In practice:** with hourly vital signs and lab values from these two hospitals, "this patient is at higher risk" can be said much better than "sepsis starts within 12 hours". Better timing probably needs other information, such as treatments, cultures or nursing notes, rather than another model on the same columns.

## Limits

- One kind of model with one setting, on few patients. A sequence model or more patients might find more; the trial gives a lower limit of the signal, not its ceiling.
- Onset times come from Sepsis-3 criteria applied afterwards. They depend on when a culture or antibiotic was ordered, so part of what looks like unpredictable timing may be noise in the label.
- Only the first 48 ICU hours were judged. The alarm comparison uses complete records, where the timing score is applied outside the hours it was trained on.
- The test patients have been used in earlier reports, though never for this question.
