# 10. Shortcut-Free Training

## Question

Stage 9 showed that the record-length shortcut inflates the scores, and that in the first 48 hours, where the shortcut does not work, the model without time features seemed to transfer better to hospital B. This stage asks: **is a model trained so that it cannot learn the shortcut better under realistic conditions and in another hospital?**

## Method

Four LightGBM variants, each with 3 seeds (42, 7, 123) and in two setups (internal test; train on A → test on A and B):

| Variant | Features | Training data |
|---|---|---|
| Full record, all features (current) | 194 | Full records |
| Full record, no time features | 168 (no ICULOS and no measurement counts) | Full records |
| Trained on first 48 h | 194 | Only the first 48 hours of each patient |
| Trained on first 48 h, no time features | 168 | Only the first 48 hours of each patient |

The models trained on the horizon never see the late hours in which almost only septic patients remain recorded; early stopping also uses the first 48 hours of the validation set. The evaluation is the same as in stage 9: the first *H* hours of each patient, with the threshold chosen on the same horizon of the validation set. At 48 hours the seed-42 models were compared with a patient-level paired bootstrap (1,000 draws).

## Results

![](figures/shortcut_free_training.png)

### First 48 hours: mean ± standard deviation over 3 seeds

|                                         | Internal test   | A → A         | A → B         |
|:----------------------------------------|:----------------|:--------------|:--------------|
| Full record, all features (current)     | 0.220 ± 0.012   | 0.172 ± 0.009 | 0.027 ± 0.024 |
| Full record, no time features           | 0.202 ± 0.014   | 0.149 ± 0.012 | 0.036 ± 0.016 |
| Trained on first 48 h                   | 0.216 ± 0.016   | 0.149 ± 0.004 | 0.020 ± 0.010 |
| Trained on first 48 h, no time features | 0.201 ± 0.005   | 0.149 ± 0.015 | 0.009 ± 0.010 |

### Full record (standard evaluation): mean ± standard deviation over 3 seeds

|                                         | Internal test   | A → A         | A → B         |
|:----------------------------------------|:----------------|:--------------|:--------------|
| Full record, all features (current)     | 0.440 ± 0.010   | 0.425 ± 0.005 | 0.268 ± 0.013 |
| Full record, no time features           | 0.407 ± 0.013   | 0.368 ± 0.011 | 0.227 ± 0.016 |
| Trained on first 48 h                   | 0.375 ± 0.002   | 0.346 ± 0.008 | 0.139 ± 0.027 |
| Trained on first 48 h, no time features | 0.323 ± 0.009   | 0.269 ± 0.003 | 0.071 ± 0.017 |

### By horizon (mean of 3 seeds)

**A → B**

|                                         |   first 24 h |   first 36 h |   first 48 h |   first 60 h |   full record |
|:----------------------------------------|-------------:|-------------:|-------------:|-------------:|--------------:|
| Full record, all features (current)     |        0.019 |        0.031 |        0.027 |        0.056 |         0.268 |
| Full record, no time features           |        0.023 |        0.032 |        0.036 |        0.057 |         0.227 |
| Trained on first 48 h                   |        0.023 |        0.025 |        0.02  |        0.037 |         0.139 |
| Trained on first 48 h, no time features |        0.014 |        0.012 |        0.009 |        0.02  |         0.071 |

**Internal test**

|                                         |   first 24 h |   first 36 h |   first 48 h |   first 60 h |   full record |
|:----------------------------------------|-------------:|-------------:|-------------:|-------------:|--------------:|
| Full record, all features (current)     |        0.233 |        0.214 |        0.22  |        0.253 |         0.44  |
| Full record, no time features           |        0.235 |        0.197 |        0.202 |        0.233 |         0.407 |
| Trained on first 48 h                   |        0.229 |        0.21  |        0.216 |        0.24  |         0.375 |
| Trained on first 48 h, no time features |        0.229 |        0.207 |        0.201 |        0.217 |         0.323 |

### First 48 hours: confidence intervals (seed 42)

|                                         | Internal test         | A → A                 | A → B                 |
|:----------------------------------------|:----------------------|:----------------------|:----------------------|
| Full record, all features (current)     | 0.234 [0.174, 0.288]  | 0.165 [0.077, 0.241]  | 0.012 [−0.017, 0.042] |
| Full record, no time features           | 0.212 [0.141, 0.269]  | 0.157 [0.072, 0.233]  | 0.049 [0.020, 0.076]  |
| Trained on first 48 h                   | 0.229 [0.175, 0.279]  | 0.150 [0.080, 0.218]  | 0.032 [0.010, 0.054]  |
| Trained on first 48 h, no time features | 0.205 [0.153, 0.252]  | 0.155 [0.086, 0.222]  | 0.012 [−0.011, 0.034] |
| SIRS (clinical rule)                    | 0.008 [−0.005, 0.023] | 0.001 [−0.015, 0.019] | 0.023 [0.014, 0.035]  |

| test          | comparison                                                                    | difference [95% CI]     | result               |
|:--------------|:------------------------------------------------------------------------------|:------------------------|:---------------------|
| Internal test | Trained on first 48 h − Full record, all features (current)                   | −0.004 [−0.032, 0.022]  | not distinguishable  |
| Internal test | Trained on first 48 h, no time features − Full record, all features (current) | −0.028 [−0.058, −0.000] | significantly worse  |
| Internal test | Full record, no time features − Full record, all features (current)           | −0.023 [−0.054, 0.006]  | not distinguishable  |
| Internal test | Trained on first 48 h, no time features − Full record, no time features       | −0.006 [−0.042, 0.034]  | not distinguishable  |
| Internal test | Trained on first 48 h, no time features − Trained on first 48 h               | −0.024 [−0.047, −0.002] | significantly worse  |
| Internal test | Trained on first 48 h, no time features − SIRS (clinical rule)                | +0.196 [0.145, 0.242]   | significantly better |
| A → A         | Trained on first 48 h − Full record, all features (current)                   | −0.015 [−0.053, 0.030]  | not distinguishable  |
| A → A         | Trained on first 48 h, no time features − Full record, all features (current) | −0.010 [−0.047, 0.027]  | not distinguishable  |
| A → A         | Full record, no time features − Full record, all features (current)           | −0.008 [−0.048, 0.035]  | not distinguishable  |
| A → A         | Trained on first 48 h, no time features − Full record, no time features       | −0.002 [−0.044, 0.044]  | not distinguishable  |
| A → A         | Trained on first 48 h, no time features − Trained on first 48 h               | +0.004 [−0.034, 0.044]  | not distinguishable  |
| A → A         | Trained on first 48 h, no time features − SIRS (clinical rule)                | +0.153 [0.085, 0.224]   | significantly better |
| A → B         | Trained on first 48 h − Full record, all features (current)                   | +0.020 [0.003, 0.036]   | significantly better |
| A → B         | Trained on first 48 h, no time features − Full record, all features (current) | +0.000 [−0.015, 0.015]  | not distinguishable  |
| A → B         | Full record, no time features − Full record, all features (current)           | +0.037 [0.022, 0.053]   | significantly better |
| A → B         | Trained on first 48 h, no time features − Full record, no time features       | −0.037 [−0.053, −0.020] | significantly worse  |
| A → B         | Trained on first 48 h, no time features − Trained on first 48 h               | −0.020 [−0.034, −0.005] | significantly worse  |
| A → B         | Trained on first 48 h, no time features − SIRS (clinical rule)                | −0.011 [−0.036, 0.012]  | not distinguishable  |

### How much do the models lean on time? (SHAP, internal test, first 48 hours)

|                                         | share of |SHAP| from time features   | top 5 features                                                                                                                                                                           |
|:----------------------------------------|:-------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Full record, all features (current)     | 9.1%                                 | FiO2 (oxygen given) · hours since last measured, Time from hospital to ICU admission, Hours in ICU, Lactate · hours since last measured, Creatinine                                      |
| Full record, no time features           | 0.0%                                 | FiO2 (oxygen given) · hours since last measured, Time from hospital to ICU admission, SIRS score, Lactate · hours since last measured, White blood cells · change between last two tests |
| Trained on first 48 h                   | 6.7%                                 | FiO2 (oxygen given) · hours since last measured, Time from hospital to ICU admission, BUN, Creatinine, Shock index (HR/SBP)                                                              |
| Trained on first 48 h, no time features | 0.0%                                 | FiO2 (oxygen given) · hours since last measured, Time from hospital to ICU admission, BUN, Creatinine, Lactate · hours since last measured                                               |

## Findings

The findings rest on **the mean of three seeds**. The bootstrap confidence intervals in the table belong to a single seed (42); they measure the randomness of the test patients, not the randomness of training (see finding 6).

1. **Shortcut-free training does not fix the transfer to hospital B.** In the first 48 hours of B the seed means of the four variants are 0.009–0.036; SIRS 0.023. The highest mean: Full record, no time features (0.036), but the differences are the same size as the variation between seeds (std 0.010–0.024).
2. **Single-seed differences on B are not consistent.** With seed 42, trained on first 48 h − current model = +0.020 [0.003, 0.036] (significantly better), but over the mean of three seeds the order is reversed (0.020 vs. 0.027). So no winner can be declared among the variants on B.
3. **In the same hospital the cost of training on the horizon is small.** Seed means in the first 48 hours: on the internal test the current model 0.220, trained on first 48 h 0.216 (practically no difference); on A → A 0.172 vs. 0.149 (~0.02 points lower; on A → A the training data is halved). With the time features removed too: 0.201 on the internal test (seed-42 difference −0.028 [−0.058, −0.000]).
4. **The model trained on the horizon leans less on time.** In SHAP the share of the time features goes from 9.1% to 6.7%; "hours in the ICU" drops out of the top five features, replaced by BUN, creatinine and the shock index.
5. **The cost in the standard evaluation:** on the full record the current model scores 0.440 on the internal test, the horizon-trained model without time features 0.323. A model that does not use the shortcut naturally looks worse in the standard evaluation, which rewards the shortcut.
6. **A finding of stage 9 depended on the seed.** In stage 9 (single seed, 42) the model without time features was significantly better than the current model in the first 48 hours of B (+0.037 [0.022, 0.053]). Over three seeds this is not consistent: current model 0.013 / 0.012 / 0.054, model without time features 0.041 / 0.049 / 0.018 (seeds 7 / 42 / 123). A bootstrap confidence interval measures the randomness of the test patients, not the randomness of training; both need to be looked at.

## What does it mean?

Shortcut-free training is possible **at a small cost in the same hospital**, but it **does not fix the transfer to another hospital**: in the first 48 hours of B the seed means of the four variants are in 0.009–0.036, SIRS 0.023. So the main source of the difficulty on B is probably not the record-length shortcut but the difference between the two hospitals (patient mix, measurement habits; for example EtCO2 was never measured in A). This negative result points to the next direction: removing the shortcut is not enough for transferability; threshold or model tuning with a small amount of data from the new hospital (domain adaptation) should be tried.

Still, **the model trained on the first 48 hours** is a more defensible candidate for real use: on the internal test it matches the current model (0.216 vs. 0.220), but since it never sees the late hours in which almost only septic patients remain recorded, it cannot learn the shortcut and leans less on time (finding 4). Removing the time features entirely costs another ~0.015 points on the internal test.
