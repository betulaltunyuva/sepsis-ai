# 24. Alarms That Come Too Early

## Question

For 57% of septic patients the first alarm comes more than 12 hours before onset (report 7). What are these alarms, and can a rule remove them better than simply raising the alarm threshold?

## Method

- **Models:** the main model and the model without time features, as they are. Nothing was trained.
- **What they are:** among patients who will develop sepsis, the share of hours with an alarm more than 12 hours before onset, compared with patients who never develop sepsis **at the same hour in the ICU**. A ratio of 1 means ordinary false alarms.
- **Rules:** every rule was allowed to lose up to 5 points of "caught on time" on the validation patients, and the setting with the fewest too-early first alarms was kept. The reference is the current alarm with a higher threshold, which got the same allowance.
- **Decided in advance:** the plan and the two main comparisons were committed before the test patients were scored (commit `a7d946a`): the ratio, and the "rise" rule against the higher threshold, both for the main model on the internal test set.
- **Added after the results:** the same ratio on the first 48 ICU hours. The planned ratio over all hours was diluted by the record-length shortcut (see below), which we had not foreseen.
- **Statistics:** patient-level bootstrap; Holm's correction over all 56 comparisons here.

![Early alarms compared with never-septic patients, and the rules](figures/early_alarms.png)

## What are the early alarms?

How many times as often patients who will develop sepsis are in alarm, more than 12 hours before onset, as never-septic patients at the same ICU hour (95% interval). The last three columns split the first 48 ICU hours by time to onset.

| Test set | Model | All hours (planned) | First 48 ICU hours (added later) | 12-24 h before | 24-48 h before | over 48 h before |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Internal test | Main model | 1.56 [1.38, 1.78] | **3.47 [3.01, 3.99]** | 3.63 | 3.69 | 3.33 |
| Internal test | Without time features | 1.87 [1.51, 2.42] | **3.13 [2.80, 3.57]** | 3.00 | 3.37 | 3.06 |
| A → B | Main model | 1.09 [1.07, 1.13] | **2.35 [2.11, 2.64]** | 2.22 | 2.01 | 2.54 |
| A → B | Without time features | 1.21 [1.11, 1.33] | **2.99 [2.63, 3.39]** | 2.61 | 2.57 | 3.30 |

Why the two columns differ: from hour 60 on the main model alarms on almost everyone who is still recorded.

| Test set | ICU hour | Will develop sepsis: hours with an alarm | Never septic: hours with an alarm | Never-septic patients still there | Too-early first alarms that begin here |
|---|---|:---:|:---:|:---:|:---:|
| Internal test | 0–23 | 27% | 8% | 5,611 | 80% |
| Internal test | 24–47 | 24% | 6% | 4,217 | 8% |
| Internal test | 48–59 | 63% | 24% | 1,059 | 10% |
| Internal test | 60 and later | 95% | 81% | 31 | 2% |
| A → B | 0–23 | 17% | 8% | 18,858 | 71% |
| A → B | 24–47 | 12% | 4% | 13,711 | 8% |
| A → B | 48–59 | 46% | 24% | 3,659 | 17% |
| A → B | 60 and later | 96% | 98% | 218 | 5% |

## Can a rule remove them?

| Test set | Model | Rule | Caught on time | First alarm too early | False alarm | New alarms per day | Utility |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| Internal test | Main model | Current alarm | 82% | 57% | 30% | 0.47 | 0.451 |
| Internal test | Main model | Higher threshold | 76% | 54% | 25% | 0.39 | 0.435 |
| Internal test | Main model | 3-hour average | 76% | 53% | 24% | 0.29 | 0.445 |
| Internal test | Main model | 6-hour average | 77% | 55% | 25% | 0.26 | 0.440 |
| Internal test | Main model | 3 hours in a row | 78% | 51% | 25% | 0.29 | 0.435 |
| Internal test | Main model | Rise over own average | 77% | 56% | 26% | 0.44 | 0.371 |
| Internal test | Without time features | Current alarm | 88% | 60% | 38% | 0.61 | 0.419 |
| Internal test | Without time features | Higher threshold | 82% | 55% | 30% | 0.51 | 0.399 |
| Internal test | Without time features | 3-hour average | 82% | 56% | 29% | 0.36 | 0.407 |
| Internal test | Without time features | 6-hour average | 83% | 56% | 30% | 0.31 | 0.408 |
| Internal test | Without time features | 3 hours in a row | 82% | 53% | 30% | 0.36 | 0.396 |
| Internal test | Without time features | Rise over own average | 82% | 58% | 34% | 0.58 | 0.322 |
| A → B | Main model | Current alarm | 69% | 49% | 36% | 0.48 | 0.262 |
| A → B | Main model | Higher threshold | 63% | 45% | 28% | 0.37 | 0.268 |
| A → B | Main model | 3-hour average | 62% | 44% | 26% | 0.27 | 0.264 |
| A → B | Main model | 6-hour average | 61% | 44% | 27% | 0.24 | 0.242 |
| A → B | Main model | 3 hours in a row | 60% | 43% | 25% | 0.25 | 0.257 |
| A → B | Main model | Rise over own average | 64% | 47% | 29% | 0.39 | 0.261 |
| A → B | Without time features | Current alarm | 63% | 44% | 25% | 0.39 | 0.240 |
| A → B | Without time features | Higher threshold | 57% | 39% | 19% | 0.29 | 0.234 |
| A → B | Without time features | 3-hour average | 56% | 38% | 18% | 0.21 | 0.239 |
| A → B | Without time features | 6-hour average | 55% | 38% | 18% | 0.19 | 0.228 |
| A → B | Without time features | 3 hours in a row | 55% | 37% | 18% | 0.21 | 0.218 |
| A → B | Without time features | Rise over own average | 59% | 41% | 22% | 0.34 | 0.219 |

### Difference from the higher threshold (points, 95% interval; \* holds after correction)

| Test set | Model | Rule | Caught on time | First alarm too early | False alarm |
|---|---|---|:---:|:---:|:---:|
| Internal test | Main model | 3-hour average | +0.0 [−1.2, +1.3] | −1.4 [−2.6, −0.2] | −1.1 [−1.6, −0.7]\* |
| Internal test | Main model | 6-hour average | +0.9 [−0.8, +2.7] | +0.5 [−1.1, +2.3] | −0.1 [−0.6, +0.4] |
| Internal test | Main model | 3 hours in a row | +1.6 [−0.5, +3.8] | −3.0 [−5.1, −1.1] | +0.7 [+0.1, +1.3] |
| Internal test | Main model | Rise over own average | +0.7 [−0.5, +2.1] | +1.8 [+0.7, +3.2] | +1.7 [+1.3, +2.0]\* |
| Internal test | Without time features | 3-hour average | −0.5 [−2.0, +1.1] | +0.5 [−0.9, +1.8] | −1.0 [−1.4, −0.6]\* |
| Internal test | Without time features | 6-hour average | +0.9 [−0.7, +2.8] | +0.7 [−0.7, +2.2] | −0.7 [−1.2, −0.2] |
| Internal test | Without time features | 3 hours in a row | +0.2 [−1.7, +2.2] | −2.3 [−4.3, −0.2] | −0.7 [−1.3, −0.1] |
| Internal test | Without time features | Rise over own average | −0.5 [−2.8, +1.9] | +3.0 [+1.5, +4.6]\* | +3.8 [+3.4, +4.4]\* |
| A → B | Main model | 3-hour average | −1.1 [−2.0, +0.0] | −1.1 [−1.9, −0.3] | −1.6 [−1.9, −1.4]\* |
| A → B | Main model | 6-hour average | −2.5 [−4.0, −1.2]\* | −1.1 [−2.1, −0.2] | −0.7 [−1.1, −0.4]\* |
| A → B | Main model | 3 hours in a row | −3.0 [−4.5, −1.5]\* | −1.9 [−3.1, −0.7] | −2.8 [−3.2, −2.4]\* |
| A → B | Main model | Rise over own average | +0.5 [−0.4, +1.4] | +1.3 [+0.7, +2.1]\* | +1.7 [+1.5, +1.9]\* |
| A → B | Without time features | 3-hour average | −1.0 [−1.9, +0.2] | −1.1 [−2.1, −0.2] | −0.9 [−1.2, −0.7]\* |
| A → B | Without time features | 6-hour average | −1.6 [−2.8, −0.2] | −0.4 [−1.5, +0.7] | −0.3 [−0.6, −0.0] |
| A → B | Without time features | 3 hours in a row | −2.2 [−3.6, −0.8] | −1.3 [−2.5, −0.1] | −0.5 [−0.8, −0.2] |
| A → B | Without time features | Rise over own average | +1.7 [+0.6, +2.8] | +2.4 [+1.6, +3.3]\* | +3.0 [+2.8, +3.2]\* |

## Findings

1. **Early alarms are mostly not random.** In the first 48 ICU hours, patients who will develop sepsis are in alarm 26% of the hours, never-septic patients 7% at the same hours: 3.47 [3.01, 3.99] times as often. In a new hospital the signal is weaker but still there: 2.35 [2.11, 2.64] times. Both hold after correction.
2. **But they do not announce that sepsis is near.** A warning would grow stronger as onset approaches. At home the ratio is about the same 12–24 hours before onset (3.6) and more than 48 hours before (3.3); in the new hospital it is even slightly lower (2.2 and 2.5). The model seems to recognize patients who are sicker in general, not the coming event. In line with this, most too-early first alarms begin on the first day in the ICU (80% at home, 71% in the new hospital). (Descriptive; not one of the planned comparisons.)
3. **After hour 60 the alarm says almost nothing.** It is on in 95% of the hours of patients who will develop sepsis and in 81% of those who never will; in the new hospital 96% and 98%. This is the record-length shortcut. It pulled the planned ratio down to 1.56 [1.38, 1.78] at home and 1.09 [1.07, 1.13] in the new hospital; read alone, these would wrongly suggest that early alarms are nearly random.
4. **The planned rule failed.** Asking for a rise over the patient's own average does not give fewer too-early first alarms than a higher threshold (+1.8 [+0.7, +3.2] points, adjusted p 0.128). In the other three comparisons it gives more, also after correction. This fits finding 2: there is no rise to wait for.
5. **No rule changes the picture.** "3 hours in a row" does best, 1–3 points fewer than the higher threshold, but on hospital B it also misses more patients (−3.0 [−4.5, −1.5] points). Even the higher threshold only moves too-early first alarms from 57% to 54%, while patients caught on time fall from 82% to 76%.

**In practice:** an alarm of this model should be read as "this patient is at higher risk", not as "sepsis will start within hours". A rule on top of the model does not improve the timing, and a small trial found only a weak timing signal in the records themselves ([report 25](25_timing_signal.md)).

## Limits

- Patients who develop sepsis later are, by definition, still in the ICU for at least 12 more hours, and long stays go with severe illness. The comparison holds the hour fixed, not the severity, the hospital or the type of ICU.
- The first-48-hours ratio was added after the planned one had been seen. It uses the project's usual limit against the shortcut (report 9), not one chosen for this result.
- Different patients contribute to each time-to-onset column, so the columns are not a course over time.
- "Too early" follows the challenge's 12-hour window. Whether an earlier alarm could help was not studied.
- Sepsis onset was derived from the records afterwards; an infection may have started earlier than its label.
- The rules were compared at one level of missed patients (5 points); other levels may differ.
