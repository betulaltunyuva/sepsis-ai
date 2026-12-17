# 18. Decision-Curve Analysis

## Question

Discrimination and utility say how well the model ranks and times alarms. A clinician asks something else: *at the level of false alarms I am willing to accept, is acting on this model better than checking every patient, checking none, or using SIRS?* Decision curves answer this [Vickers & Elkin 2006].

## Method

- **Net benefit** at risk threshold *p*<sub>t</sub> = true positives / N − false positives / N × *p*<sub>t</sub> / (1 − *p*<sub>t</sub>). Choosing *p*<sub>t</sub> = 5% means one true alarm is worth 19 false ones. Shown per 1,000 patient-hours: the number of correctly flagged hours, net of the false alarms weighted by that exchange rate.
- **Decisions are hourly**, as in the challenge: is this hour in the label window (from 6 hours before sepsis onset)? Only each patient's **first 48 hours** are used, so the record-length shortcut cannot inflate the result.
- **Strategies:** LightGBM's predicted probability, alarm on every hour, no alarms, and SIRS ≥ 2. 200 patient-level bootstrap resamples give 95% intervals for the model's advantage.
- **Data:** internal test set (6,051 patients, 212,250 hours, 1.19% positive) and hospital B with the hospital-A model (20,000 patients, 695,090 hours, 0.95% positive).

## Results

![](figures/decision_curve.png)

Net benefit per 1,000 patient-hours (95% CI of the differences):

| Test set | Threshold | LightGBM | Alarm every hour | SIRS ≥ 2 | LightGBM − best of all/none | LightGBM − SIRS |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Internal test | 1% | 6.36 | 1.94 | 3.03 | +4.42 (+3.83 to +4.92) | +3.34 (+2.58 to +4.07) |
| Internal test | 2% | 3.83 | -8.24 | 0.04 | +3.83 (+2.84 to +4.76) | +3.79 (+3.11 to +4.45) |
| Internal test | 5% | 1.04 | -40.08 | -9.29 | +1.04 (+0.48 to +1.56) | +10.33 (+9.54 to +11.15) |
| Internal test | 10% | 0.12 | -97.86 | -26.22 | +0.12 (-0.17 to +0.42) | +26.35 (+25.23 to +27.63) |
| Hospital B (trained on A) | 1% | 2.13 | -0.52 | 1.92 | +2.13 (+1.72 to +2.47) | +0.21 (-0.13 to +0.53) |
| Hospital B (trained on A) | 2% | 0.77 | -10.73 | -0.58 | +0.77 (+0.53 to +1.06) | +1.35 (+1.03 to +1.71) |
| Hospital B (trained on A) | 5% | 0.05 | -42.64 | -8.42 | +0.05 (-0.05 to +0.16) | +8.46 (+8.06 to +8.88) |
| Hospital B (trained on A) | 10% | -0.05 | -100.57 | -22.63 | -0.05 (-0.09 to +0.01) | +22.58 (+22.04 to +23.16) |

## Findings

1. **On the same hospitals the model is useful across the relevant range.** Its net benefit is above both default strategies (alarm on every hour, no alarms), with the 95% interval above zero, for thresholds 0.5–7.5%.
2. **On the unseen hospital the advantage shrinks** (interval above zero for 0.75–4%), in line with the weak transfer found in stages 4 and 9 and the underestimated risk found in stage 12: when the model's probabilities are too low, a given threshold raises fewer alarms than intended.
3. **SIRS ≥ 2 is useful only if false alarms are almost free.** Its net benefit is positive only up to a threshold of 2% internally and 1.75% on hospital B, and falls steeply below zero beyond that: it flags many hours for the benefit it brings. The model beats SIRS at every threshold from 2% on in both test sets; at 1% on hospital B the two are not distinguishable.
4. **Net benefit per hour is small in absolute terms** because positive hours are rare (1.19% and 0.95% of the first 48 hours); the comparison between strategies, not the absolute value, is what matters.

## Limits

- Hourly decisions treat each hour of one patient as a separate decision; the bootstrap resamples patients, which accounts for that dependence in the intervals.
- Net benefit assumes the predicted probabilities are calibrated. They are internally, but not on hospital B (stage 12), where local recalibration would shift the curve.
- Thresholds above about 20% are not shown: the model rarely predicts such risks in the first 48 hours.

## Reference

- Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Medical Decision Making*. 2006;26(6):565–574.
