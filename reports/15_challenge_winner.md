# 15. The Challenge Winner and the Record-Length Shortcut

## Question

Stages 6 and 9 showed that our LightGBM uses record length ("hours in ICU") as a shortcut and that the standard full-record evaluation rewards it. A fair objection is that this may be a weakness of our model. This stage asks: **does the method that won the PhysioNet/CinC 2019 Challenge also rely on the shortcut, and how much of its score is left in the first 48 hours?**

## Method

The winning entry, "Can I get your signature?" (Morrill et al.), scored 0.433 and 0.434 utility on the hidden test sets of hospitals A and B and −0.123 on the unseen hospital C. Its code is public on PhysioNet (`sources/CanIgetyoursignature.zip`). It needs Python 3.6/3.7 and 2019 library versions, so the pipeline was re-implemented with numpy in `src/sepsisai/challenge_winner.py`, following the team's code and the configuration of their submitted model:

- 276 features: the 40 raw columns carried forward (including ICULOS), 28 measurement counts divided by ICULOS, derived values (shock index, BUN/creatinine, SaO2/FiO2, SOFA and its 24-hour change), measurement counts in the last 7 hours, 2nd and 3rd moments of all 73 columns over 8 hours, order-3 log-signatures of the lead-lag paths of SOFA, BUN/creatinine and SaO2/FiO2, and 5-hour max/min of the vital signs;
- a LightGBM **regressor** trained on the per-hour utility gain of an alarm, with the parameters of the submitted model and 1000 trees.

**Fidelity check.** The submitted model was read from the archive as LightGBM text (nothing was unpickled). With our features it reproduces the team's saved alarms for the example patient p000009 in **100.0%** of 258 hours (218 vs. 218 alarms).

**Retraining.** The submitted model was trained on all public data, including our test patients, so it cannot be evaluated here. The re-implemented pipeline was therefore retrained on our patient splits (3 seeds: 42, 7, 123), in the internal setup (train → test) and the external one (train on A → test on A and on B). Evaluation is the same as for our models in stages 9 and 10: the first *H* hours of each patient, with the threshold chosen on the same horizon of the validation set. Our LightGBM (seed 42) and SIRS are evaluated in the same run; at 48 hours and on full records the seed-42 models are compared with a patient-level paired bootstrap (1,000 draws).

## Results

### The submitted model: feature importance

In the model the team actually submitted, **ICULOS is the most important feature**: 30.4% of the total split gain, 9 times the second feature (temperature, 3.5%) and more than the next nine together (18.2%).

|   rank | feature                     | share of total gain   |
|-------:|:----------------------------|:----------------------|
|      1 | Hours in ICU (ICULOS)       | 30.4%                 |
|      2 | Temperature                 | 3.5%                  |
|      3 | Max temperature, 5 h        | 2.7%                  |
|      4 | FiO2 measurements, 7 h      | 2.5%                  |
|      5 | Variance of FiO2 count, 8 h | 2.2%                  |
|      6 | WBC                         | 1.7%                  |
|      7 | Hospital → ICU time         | 1.5%                  |
|      8 | Lactate                     | 1.4%                  |
|      9 | Alkalinephos                | 1.4%                  |
|     10 | Bilirubin_total             | 1.3%                  |

### Retrained on our splits: utility by evaluated horizon

![](figures/challenge_winner.png)

**Internal test** (winner: mean ± standard deviation over 3 seeds; others: seed 42)

|                                              | first 24 h    | first 36 h    | first 48 h    | first 60 h    | full record   |
|:---------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Challenge winner (re-implemented, retrained) | 0.248 ± 0.003 | 0.225 ± 0.001 | 0.224 ± 0.003 | 0.259 ± 0.004 | 0.443 ± 0.002 |
| Our LightGBM                                 | 0.253         | 0.232         | 0.234         | 0.269         | 0.451         |
| SIRS (clinical rule)                         | 0.047         | 0.009         | 0.008         | 0.011         | 0.083         |

**A → B**

|                                              | first 24 h    | first 36 h    | first 48 h    | first 60 h    | full record   |
|:---------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Challenge winner (re-implemented, retrained) | 0.075 ± 0.004 | 0.083 ± 0.003 | 0.085 ± 0.003 | 0.115 ± 0.003 | 0.312 ± 0.002 |
| Our LightGBM                                 | 0.001         | 0.028         | 0.012         | 0.047         | 0.262         |
| SIRS (clinical rule)                         | 0.011         | 0.025         | 0.023         | 0.026         | −0.014        |

**A → A**

|                                              | first 24 h    | first 36 h    | first 48 h    | first 60 h    | full record   |
|:---------------------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Challenge winner (re-implemented, retrained) | 0.203 ± 0.007 | 0.185 ± 0.009 | 0.197 ± 0.004 | 0.234 ± 0.007 | 0.441 ± 0.005 |
| Our LightGBM                                 | 0.169         | 0.137         | 0.165         | 0.210         | 0.422         |
| SIRS (clinical rule)                         | 0.019         | 0.003         | 0.001         | 0.000         | 0.053         |

### Confidence intervals (seed 42)

**First 48 hours**

|                                              | Internal test         | A → A                 | A → B                 |
|:---------------------------------------------|:----------------------|:----------------------|:----------------------|
| Challenge winner (re-implemented, retrained) | 0.224 [0.166, 0.275]  | 0.194 [0.121, 0.262]  | 0.083 [0.054, 0.110]  |
| Our LightGBM                                 | 0.234 [0.174, 0.288]  | 0.165 [0.077, 0.241]  | 0.012 [−0.017, 0.042] |
| SIRS (clinical rule)                         | 0.008 [−0.005, 0.023] | 0.001 [−0.015, 0.019] | 0.023 [0.014, 0.035]  |

**Full record**

|                                              | Internal test        | A → A                 | A → B                  |
|:---------------------------------------------|:---------------------|:----------------------|:-----------------------|
| Challenge winner (re-implemented, retrained) | 0.443 [0.403, 0.478] | 0.435 [0.385, 0.478]  | 0.312 [0.288, 0.337]   |
| Our LightGBM                                 | 0.451 [0.414, 0.489] | 0.422 [0.374, 0.468]  | 0.262 [0.237, 0.290]   |
| SIRS (clinical rule)                         | 0.083 [0.052, 0.111] | 0.053 [−0.025, 0.115] | −0.014 [−0.051, 0.024] |

| test          | horizon     | comparison            | difference [95% CI]    | result               |
|:--------------|:------------|:----------------------|:-----------------------|:---------------------|
| Internal test | first 48 h  | winner − SIRS         | +0.214 [0.160, 0.265]  | significantly better |
| Internal test | first 48 h  | winner − Our LightGBM | −0.010 [−0.042, 0.021] | not distinguishable  |
| Internal test | full record | winner − SIRS         | +0.359 [0.319, 0.398]  | significantly better |
| Internal test | full record | winner − Our LightGBM | −0.009 [−0.026, 0.010] | not distinguishable  |
| A → A         | first 48 h  | winner − SIRS         | +0.191 [0.119, 0.260]  | significantly better |
| A → A         | first 48 h  | winner − Our LightGBM | +0.028 [−0.020, 0.077] | not distinguishable  |
| A → B         | first 48 h  | winner − SIRS         | +0.059 [0.031, 0.085]  | significantly better |
| A → B         | first 48 h  | winner − Our LightGBM | +0.070 [0.050, 0.091]  | significantly better |
| A → A         | full record | winner − SIRS         | +0.383 [0.316, 0.458]  | significantly better |
| A → A         | full record | winner − Our LightGBM | +0.013 [−0.020, 0.044] | not distinguishable  |
| A → B         | full record | winner − SIRS         | +0.325 [0.289, 0.362]  | significantly better |
| A → B         | full record | winner − Our LightGBM | +0.049 [0.036, 0.062]  | significantly better |

### Discrimination within bands of ICU time (AUROC, seed 42)

**Internal test**

|              |   0–12 |   12–24 |   24–36 |   36–48 |   48–60 |   60+ |
|:-------------|-------:|--------:|--------:|--------:|--------:|------:|
| Winner       |   0.8  |    0.84 |    0.81 |    0.79 |    0.82 |  0.71 |
| Our LightGBM |   0.79 |    0.84 |    0.8  |    0.83 |    0.82 |  0.68 |
| Hour only    |   0.51 |    0.48 |    0.48 |    0.56 |    0.67 |  0.51 |

**A → B**

|              |   0–12 |   12–24 |   24–36 |   36–48 |   48–60 |   60+ |
|:-------------|-------:|--------:|--------:|--------:|--------:|------:|
| Winner       |   0.65 |    0.73 |    0.77 |    0.73 |    0.75 |  0.62 |
| Our LightGBM |   0.59 |    0.72 |    0.74 |    0.74 |    0.7  |  0.59 |
| Hour only    |   0.47 |    0.48 |    0.52 |    0.56 |    0.6  |  0.51 |

### Why the retrained winner raises its alarms (SHAP, seed 42)

| test          | alarms evaluated   | ICULOS is the largest reason   | ICULOS share of mean abs. SHAP   | most common largest reasons                                         |
|:--------------|:-------------------|:-------------------------------|:---------------------------------|:--------------------------------------------------------------------|
| Internal test | first 48 h         | 33%                            | 6.8%                             | Hours in ICU (ICULOS) 33%, Temperature 21%, Max temperature, 5 h 6% |
| Internal test | full record        | 57%                            | 23.4%                            | Hours in ICU (ICULOS) 57%, Temperature 13%, Max temperature, 5 h 4% |
| A → A         | first 48 h         | 35%                            | 7.4%                             | Hours in ICU (ICULOS) 35%, Temperature 19%, Resp_min5h 10%          |
| A → B         | first 48 h         | 31%                            | 7.6%                             | Hours in ICU (ICULOS) 31%, Temperature 18%, Calcium 8%              |
| A → A         | full record        | 58%                            | 27.6%                            | Hours in ICU (ICULOS) 58%, Temperature 12%, Resp_min5h 6%           |
| A → B         | full record        | 68%                            | 33.6%                            | Hours in ICU (ICULOS) 68%, Temperature 9%, Resp_min5h 3%            |

## Findings

1. **The winning method leans on the same shortcut, even more than our model.** In the submitted model ICULOS carries 30.4% of the split gain and is ranked first. Retrained on our splits, ICULOS is the largest single reason for **57%** of its alarms on full records of the internal test (our LightGBM: 40%, stage 6) and for 68% on hospital B.
2. **Half or more of its score comes after hour 48.** On the internal test its utility falls from 0.443 on full records to 0.224 in the first 48 hours (−50%); on hospital B from 0.312 to 0.085 (−73%).
3. **In the same hospital it equals our LightGBM.** Winner − our LightGBM on the internal test: first 48 hours −0.010 [−0.042, 0.021] (not distinguishable); full record −0.009 [−0.026, 0.010] (not distinguishable). So the shortcut finding is not a weakness of one model: a strong, independently designed method behaves the same way.
4. **On the new hospital it keeps more signal than our models, but far from enough.** A → B, first 48 hours: winner 0.085 ± 0.003 (3 seeds), SIRS 0.023, our LightGBM 0.012 (seed 42; 0.027 ± 0.024 over 3 seeds in stage 10). Winner − SIRS +0.059 [0.031, 0.085], winner − our LightGBM +0.070 [0.050, 0.091], both significantly better, and the result is stable across seeds. The gain is largest in the first 12 hours (AUROC 0.65 vs. 0.59). It is still far below the same model's score on its own hospital (0.197 on A → A) and below our LightGBM fine-tuned with 5,000 local patients (0.134, stage 11).
5. **The physiological signal is still there.** Within 12-hour bands of ICU time its AUROC is 0.71–0.84 on the internal test and 0.62–0.77 on B, while the hour alone gives 0.48–0.67.
6. **In the first 48 hours the clock matters less.** For alarms in the first 48 hours of the internal test, ICULOS is the largest reason for 33% of alarms.

## What does it mean?

The record-length shortcut is a property of the benchmark, not of one model: the method that won the challenge also ranks "hours in ICU" as its most important input, and its score shrinks in the same way when the evaluation is limited to hours in which septic and non-septic patients are both still recorded. Its 0.433 / 0.434 on the hidden test sets of hospitals A and B were measured on full records and therefore include the shortcut.

The comparison also turned up something useful: on the new hospital the winning method keeps clearly more of its early-hour signal than our LightGBM, although both are equal at home. Its design differs from ours in three ways (a regression on the per-hour utility gain instead of a classifier, sampling-rate and moment features, and path signatures); which of them helps transfer is not tested here and is a natural next experiment. Even so, without local data the score on B's first 48 hours stays far below the home-hospital level, and the challenge's negative score on its hidden hospital C (−0.123) shows that a new hospital can be harder still.

## Limits

- A re-implementation, not the team's own environment: library versions differ (LightGBM 4 vs. 2.2) and the log-signature basis was matched to esig by reasoning, not by running esig; the fidelity check covers one example patient whose saved output belongs to the submitted model.
- The threshold is chosen on our validation set at each horizon, as for our models; the team chose theirs by cross-validation on the full records.
- The archived code differs in details from the team's paper (for example, the paper lists signatures of MAP and of cumulative sums); the archived code is what the challenge evaluated.
- Only the winning entry was tested; the other top-5 entries also have public code.
