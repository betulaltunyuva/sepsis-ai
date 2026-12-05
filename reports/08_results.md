# 8. Results

## Summary

Models that predict sepsis hours before the clinical diagnosis were built on ~40,000 ICU patients from the PhysioNet 2019 data and evaluated with the challenge's official *utility* score on patient-level splits. On test patients from the same hospitals the best model is LightGBM (utility 0.451); the SIRS clinical rule scores 0.083. When the model is trained on hospital A only and tested on hospital B, the score drops sharply (LightGBM 0.422 → 0.262).

## Main results: utility [95% confidence interval]

Confidence intervals come from 1000 patient-level bootstrap samples (seed-42 models). Logistic regression and SIRS are given as point estimates only.

|                             | Internal             | A → A                | A → B                |
|:----------------------------|:---------------------|:---------------------|:---------------------|
| LightGBM                    | 0.451 [0.414, 0.489] | 0.422 [0.374, 0.468] | 0.262 [0.237, 0.290] |
| LightGBM (no time features) | 0.419 [0.378, 0.458] | 0.364 [0.319, 0.414] | 0.240 [0.215, 0.264] |
| Causal Transformer          | 0.365 [0.324, 0.401] | 0.380 [0.329, 0.426] | 0.272 [0.245, 0.299] |
| GRU                         | 0.369 [0.328, 0.408] | 0.325 [0.269, 0.373] | 0.164 [0.137, 0.191] |
| Logistic regression         | 0.322                | 0.357                | 0.238                |
| SIRS (clinical rule)        | 0.083                | 0.053                | -0.014               |

## Model comparisons (paired bootstrap)

Difference > 0: the first model is better. `P(diff<=0)`: share of bootstrap samples in which the first model is not better.

| test     | comparison                             |   difference |   lower_95% |   upper_95% |   P(diff<=0) | result                                    |
|:---------|:---------------------------------------|-------------:|------------:|------------:|-------------:|:------------------------------------------|
| Internal | LightGBM − LightGBM (no time features) |        0.033 |       0.009 |       0.057 |        0.003 | significantly better                      |
| Internal | Causal Transformer − LightGBM          |       -0.086 |      -0.113 |      -0.06  |        1     | significantly worse                       |
| Internal | Causal Transformer − GRU               |       -0.004 |      -0.034 |       0.026 |        0.6   | not distinguishable (interval includes 0) |
| A → A    | LightGBM − LightGBM (no time features) |        0.057 |       0.024 |       0.09  |        0.002 | significantly better                      |
| A → A    | Causal Transformer − LightGBM          |       -0.042 |      -0.077 |      -0.005 |        0.989 | significantly worse                       |
| A → A    | Causal Transformer − GRU               |        0.055 |       0.015 |       0.095 |        0.004 | significantly better                      |
| A → B    | LightGBM − LightGBM (no time features) |        0.022 |       0.005 |       0.039 |        0.005 | significantly better                      |
| A → B    | Causal Transformer − LightGBM          |        0.01  |      -0.007 |       0.026 |        0.125 | not distinguishable (interval includes 0) |
| A → B    | Causal Transformer − GRU               |        0.108 |       0.087 |       0.129 |        0     | significantly better                      |

## Loss when the hospital changes (A → A minus A → B)

| model                       |   drop |   lower_95% |   upper_95% |
|:----------------------------|-------:|------------:|------------:|
| LightGBM                    |  0.159 |       0.106 |       0.213 |
| LightGBM (no time features) |  0.124 |       0.073 |       0.177 |
| GRU                         |  0.16  |       0.101 |       0.218 |
| Causal Transformer          |  0.107 |       0.053 |       0.16  |

Difference between the losses:

| comparison                             |   difference |   lower_95% |   upper_95% |   P(diff<=0) | result              |
|:---------------------------------------|-------------:|------------:|------------:|-------------:|:--------------------|
| LightGBM − Causal Transformer          |        0.052 |       0.012 |       0.091 |        0.004 | significant         |
| GRU − Causal Transformer               |        0.052 |       0.006 |       0.097 |        0.013 | significant         |
| LightGBM − LightGBM (no time features) |        0.035 |      -0.003 |       0.072 |        0.034 | not distinguishable |

## Seed variability

The models trained on hospital A were retrained with different random seeds (GRU with seed 42 only):

| test   | model                       |   seeds |   mean |     std |   min |   max |
|:-------|:----------------------------|--------:|-------:|--------:|------:|------:|
| A → A  | LightGBM                    |       3 |  0.425 |   0.005 | 0.422 | 0.431 |
| A → A  | Causal Transformer          |       3 |  0.382 |   0.002 | 0.38  | 0.384 |
| A → A  | LightGBM (no time features) |       3 |  0.368 |   0.011 | 0.359 | 0.38  |
| A → A  | GRU                         |       1 |  0.325 | nan     | 0.325 | 0.325 |
| A → B  | Causal Transformer          |       3 |  0.268 |   0.005 | 0.263 | 0.272 |
| A → B  | LightGBM                    |       3 |  0.268 |   0.013 | 0.258 | 0.283 |
| A → B  | LightGBM (no time features) |       3 |  0.227 |   0.016 | 0.209 | 0.24  |
| A → B  | GRU                         |       1 |  0.164 | nan     | 0.164 | 0.164 |

## Key findings

1. **LightGBM is the best model in the same hospitals.** 0.451 on the internal test, clearly better than the deep models (Transformer 0.365, GRU 0.369) and the clinical rules. Hand-crafted features are still very valuable at this data size.
2. **Is the Transformer better than LightGBM on hospital B?** Difference +0.010 [-0.007, +0.026]: **not distinguishable (interval includes 0)**. Across seeds on B the Transformer scores 0.263–0.272 and LightGBM 0.258–0.283; seed means are Transformer 0.268 and LightGBM 0.268. The stage-5 impression that "the Transformer leads on B" (0.272 vs. 0.262) was the noise of a single seed. On the A test set the difference is -0.042 (significantly worse).
3. **The Transformer is more robust to the hospital change and more stable.** Loss when the hospital changes: LightGBM 0.159, Transformer 0.107; difference between the losses +0.052 [+0.012, +0.091] (significant). But the smaller loss comes from the Transformer starting lower on A: on B the two are equal. So the Transformer transfers better, but it does not end up beating LightGBM. It is also more stable across seeds (std on B 0.005; LightGBM 0.013).
4. **What time features add:** on the internal test, LightGBM − LightGBM without time features = +0.033 [+0.009, +0.057] (significantly better). Part of this comes from the structure of the dataset: septic patients' records end ~3 hours after onset, and most patients still in the ICU at late hours are septic (see 06_explainability.md).
5. **Alarm burden:** at the utility-optimal threshold, ~30% of non-septic patients get at least one false alarm, and more than half of septic patients get their first alarm more than 12 hours early. The "3-hour average" rule cuts new alarms by ~30% at the same score (see 07_alarm_burden.md).

## Limitations

- **Two hospitals.** External validation used a single hospital (B); the challenge's hidden third hospital (C) is not public.
- **Dataset structure.** Because septic patients' records are cut short, features such as hours in the ICU look more informative than they really are; scores may be optimistic.
- **Label definition.** SepsisLabel was derived by applying the Sepsis-3 criteria retrospectively; the true clinical time of diagnosis may differ.
- **Limited hyperparameter search.** Models were trained with reasonable defaults; a systematic search (e.g. Optuna) could raise the scores somewhat.
- **Not prospective.** The model was not tested in a real-time ICU with clinicians.

## Future work

- Hospital-specific threshold tuning / calibration and domain adaptation
- An evaluation that is not affected by record truncation (e.g. a fixed observation window)
- A loss function that targets alarm timing directly (to reduce very early alarms)
- External validation on other datasets such as MIMIC-IV / eICU

## Report index

| Stage | Report |
|---|---|
| 1 | [Exploratory analysis](01_exploratory_analysis.md) |
| 2 | [Evaluation setup and clinical rules](02_evaluation.md) |
| 3 | [Feature engineering](03_features.md) |
| 4 | [LightGBM and logistic regression](04_models.md) |
| 5 | [GRU and Transformer](05_deep_learning.md) |
| 6 | [Explainability (SHAP)](06_explainability.md) |
| 7 | [Alarm burden](07_alarm_burden.md) |
| 8 | Results (this report) |

⚠️ This project is for research and teaching only; it must not be used for clinical decisions.
