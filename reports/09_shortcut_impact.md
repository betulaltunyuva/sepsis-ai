# 9. Impact of the Shortcut: An Evaluation Unaffected by Record Truncation

## Why?

Stage 6 found a shortcut: 99.4% of non-septic patients' records are shorter than 60 hours, while septic patients' records run until ~3 hours after sepsis onset. So at late hours "still being recorded" gives sepsis away. This stage measures how much of the earlier scores comes from this.

## Method

1. **Time horizon:** only the first *H* hours of each patient were evaluated (24, 36, 48, 60 hours and the full record). Below 48 hours most non-septic patients are still recorded, so the shortcut cannot work. The threshold was re-chosen at each horizon on the same horizon of the validation set. The models were not retrained.
2. **Hour-stratified AUROC:** discrimination was measured between hours in the same hour range, which neutralizes "how long has the patient been in the ICU". A score that looks only at the hour was used as the reference.
3. **Confidence intervals:** at the 48-hour horizon, a patient-level paired bootstrap with 1,000 draws.

A short horizon also changes the exam: patients who develop sepsis outside the window do not count as septic in that window, and what remains are mostly patients with early sepsis and a short history:

**Internal test**

| horizon     |   patients |   patients developing sepsis in the window % |   positive hours % |
|:------------|-----------:|---------------------------------------------:|-------------------:|
| first 24 h  |       6051 |                                          3.5 |               1.29 |
| first 36 h  |       6051 |                                          4   |               1.18 |
| first 48 h  |       6051 |                                          4.6 |               1.19 |
| first 60 h  |       6051 |                                          5.1 |               1.28 |
| full record |       6051 |                                          7.3 |               1.81 |

**A → B**

| horizon     |   patients |   patients developing sepsis in the window % |   positive hours % |
|:------------|-----------:|---------------------------------------------:|-------------------:|
| first 24 h  |      20000 |                                          2.6 |               1.01 |
| first 36 h  |      20000 |                                          3.2 |               0.93 |
| first 48 h  |      20000 |                                          3.7 |               0.95 |
| first 60 h  |      20000 |                                          4   |               1.02 |
| full record |      20000 |                                          5.7 |               1.41 |

## Results

![](figures/shortcut_horizon.png)

### Utility

**Internal test**

|                             |   first 24 h |   first 36 h |   first 48 h |   first 60 h |   full record |
|:----------------------------|-------------:|-------------:|-------------:|-------------:|--------------:|
| LightGBM                    |        0.253 |        0.232 |        0.234 |        0.269 |         0.451 |
| LightGBM (no time features) |        0.256 |        0.21  |        0.212 |        0.248 |         0.419 |
| Causal Transformer          |        0.1   |        0.102 |        0.102 |        0.145 |         0.365 |
| GRU                         |        0.191 |        0.166 |        0.162 |        0.179 |         0.369 |
| SIRS (clinical rule)        |        0.047 |        0.009 |        0.008 |        0.011 |         0.083 |

**A → B**

|                             | first 24 h   | first 36 h   | first 48 h   | first 60 h   | full record   |
|:----------------------------|:-------------|:-------------|:-------------|:-------------|:--------------|
| LightGBM                    | 0.001        | 0.028        | 0.012        | 0.047        | 0.262         |
| LightGBM (no time features) | 0.035        | 0.047        | 0.049        | 0.072        | 0.240         |
| Causal Transformer          | −0.005       | 0.012        | 0.024        | 0.054        | 0.272         |
| GRU                         | −0.013       | −0.022       | −0.027       | −0.006       | 0.164         |
| SIRS (clinical rule)        | 0.011        | 0.025        | 0.023        | 0.026        | −0.014        |

### AUROC

**Internal test**

|                             |   first 24 h |   first 36 h |   first 48 h |   first 60 h |   full record |
|:----------------------------|-------------:|-------------:|-------------:|-------------:|--------------:|
| LightGBM                    |        0.814 |        0.813 |        0.815 |        0.82  |         0.852 |
| LightGBM (no time features) |        0.815 |        0.809 |        0.811 |        0.814 |         0.841 |
| Causal Transformer          |        0.728 |        0.737 |        0.743 |        0.753 |         0.806 |
| GRU                         |        0.769 |        0.768 |        0.771 |        0.774 |         0.81  |
| SIRS (clinical rule)        |        0.654 |        0.638 |        0.635 |        0.631 |         0.642 |

**A → B**

|                             |   first 24 h |   first 36 h |   first 48 h |   first 60 h |   full record |
|:----------------------------|-------------:|-------------:|-------------:|-------------:|--------------:|
| LightGBM                    |        0.654 |        0.677 |        0.683 |        0.694 |         0.762 |
| LightGBM (no time features) |        0.667 |        0.69  |        0.699 |        0.704 |         0.756 |
| Causal Transformer          |        0.67  |        0.696 |        0.704 |        0.716 |         0.776 |
| GRU                         |        0.637 |        0.632 |        0.635 |        0.65  |         0.717 |
| SIRS (clinical rule)        |        0.636 |        0.639 |        0.641 |        0.648 |         0.665 |

### Discrimination with the hour held fixed

![](figures/shortcut_stratified_auroc.png)

**Internal test**

| hour_range   |   positive hours % |   Hour only (reference) |   LightGBM |   LightGBM (no time features) |   Causal Transformer |   GRU |   SIRS (clinical rule) |
|:-------------|-------------------:|------------------------:|-----------:|------------------------------:|---------------------:|------:|-----------------------:|
| 0–12         |                1.4 |                   0.511 |      0.793 |                         0.799 |                0.693 | 0.734 |                  0.647 |
| 12–24        |                1.1 |                   0.475 |      0.837 |                         0.833 |                0.802 | 0.813 |                  0.678 |
| 24–36        |                0.9 |                   0.481 |      0.8   |                         0.789 |                0.774 | 0.766 |                  0.592 |
| 36–48        |                1.3 |                   0.562 |      0.827 |                         0.82  |                0.783 | 0.787 |                  0.618 |
| 48–60        |                3.5 |                   0.666 |      0.825 |                         0.783 |                0.788 | 0.735 |                  0.553 |
| 60+          |               11.7 |                   0.51  |      0.678 |                         0.632 |                0.64  | 0.661 |                  0.573 |

**A → B**

| hour_range   |   positive hours % |   Hour only (reference) |   LightGBM |   LightGBM (no time features) |   Causal Transformer |   GRU |   SIRS (clinical rule) |
|:-------------|-------------------:|------------------------:|-----------:|------------------------------:|---------------------:|------:|-----------------------:|
| 0–12         |                1.3 |                   0.467 |      0.59  |                         0.603 |                0.633 | 0.632 |                  0.645 |
| 12–24        |                0.7 |                   0.483 |      0.717 |                         0.74  |                0.725 | 0.717 |                  0.648 |
| 24–36        |                0.7 |                   0.524 |      0.738 |                         0.765 |                0.778 | 0.689 |                  0.67  |
| 36–48        |                1.1 |                   0.564 |      0.736 |                         0.748 |                0.75  | 0.661 |                  0.65  |
| 48–60        |                2.8 |                   0.603 |      0.704 |                         0.681 |                0.719 | 0.669 |                  0.665 |
| 60+          |                8.6 |                   0.513 |      0.586 |                         0.55  |                0.576 | 0.591 |                  0.6   |

### First 48 hours: confidence intervals and comparisons

**Internal test**

|                             | utility (first 48 h)   |
|:----------------------------|:-----------------------|
| LightGBM                    | 0.234 [0.174, 0.288]   |
| LightGBM (no time features) | 0.212 [0.141, 0.269]   |
| Causal Transformer          | 0.102 [0.049, 0.147]   |
| GRU                         | 0.162 [0.105, 0.215]   |
| SIRS (clinical rule)        | 0.008 [−0.005, 0.023]  |

| comparison                                       | difference [95% CI]     | result               |
|:-------------------------------------------------|:------------------------|:---------------------|
| LightGBM − LightGBM (no time features)           | 0.023 [−0.006, 0.054]   | not distinguishable  |
| LightGBM − Causal Transformer                    | 0.132 [0.088, 0.173]    | significantly better |
| Causal Transformer − LightGBM (no time features) | −0.110 [−0.158, −0.062] | significantly worse  |
| LightGBM − SIRS (clinical rule)                  | 0.224 [0.169, 0.280]    | significantly better |

**A → B**

|                             | utility (first 48 h)   |
|:----------------------------|:-----------------------|
| LightGBM                    | 0.012 [−0.017, 0.042]  |
| LightGBM (no time features) | 0.049 [0.020, 0.076]   |
| Causal Transformer          | 0.024 [−0.006, 0.051]  |
| GRU                         | −0.027 [−0.056, 0.002] |
| SIRS (clinical rule)        | 0.023 [0.014, 0.035]   |

| comparison                                       | difference [95% CI]     | result              |
|:-------------------------------------------------|:------------------------|:--------------------|
| LightGBM − LightGBM (no time features)           | −0.037 [−0.053, −0.022] | significantly worse |
| LightGBM − Causal Transformer                    | −0.011 [−0.035, 0.014]  | not distinguishable |
| Causal Transformer − LightGBM (no time features) | −0.026 [−0.050, −0.002] | significantly worse |
| LightGBM − SIRS (clinical rule)                  | −0.012 [−0.041, 0.018]  | not distinguishable |

## Findings

1. **In a realistic evaluation the score roughly halves.** On the internal test LightGBM scores 0.451 on the full record and 0.234 in the first 48 hours. The drop has two sources: the model's length-of-stay shortcut and the exam itself. Even the SIRS rule, which knows nothing about time, scores 0.008 at 48 hours and 0.083 on the full record: after hour 60 almost only septic patients remain recorded, so nearly every alarm in those hours counts as correct.
2. **The discrimination is real.** With the hour held fixed (12-hour slices of the first 48 hours), LightGBM's AUROC on the internal test is 0.793–0.837; the hour-only reference is 0.475–0.562. The model can genuinely read sepsis risk from physiology; what it struggles with is the timing that utility rewards.
3. **The advantage of the time features disappears outside the shortcut.** In the first 48 hours, LightGBM − LightGBM without time features: 0.023 [−0.006, 0.054] on the internal test (not distinguishable), −0.037 [−0.053, −0.022] on B (significantly worse). **Note:** this difference belongs to a single training seed (42); with three seeds in stage 10 it turned out not to be consistent (see 10_shortcut_free_training.md).
4. **In the first 48 hours of hospital B the models are at the level of the clinical rule.** LightGBM 0.012, LightGBM without time features 0.049, Transformer 0.024, SIRS 0.023. LightGBM − SIRS: −0.012 [−0.041, 0.018] (not distinguishable). On AUROC LightGBM and the Transformer still lead (LightGBM 0.683, Transformer 0.704; SIRS 0.641, GRU 0.635), but this advantage does not turn into timely alarms.
5. **Almost all of the score on B comes from after hour 60.** LightGBM on B: 0.047 in the first 60 hours, 0.262 on the full record.
6. **The first hours are the hardest part.** In the 0–12 hour slice on B, LightGBM's AUROC is 0.590 and SIRS's 0.645: for a patient just admitted to the ICU of another hospital, the model falls behind the simple clinical rule.
7. **Outside the shortcut, too, the Transformer is not distinguishable from LightGBM.** In the first 48 hours on B, LightGBM − Transformer: −0.011 [−0.035, 0.014] (not distinguishable); LightGBM without time features is significantly better than the Transformer (−0.026 [−0.050, −0.002], Transformer − LightGBM without time features).

## What does it mean?

The scores in the earlier reports (internal test 0.451, B 0.262) are optimistic because of the structure of this dataset. In the first 48 hours, where the shortcut does not work, the model is still far above the clinical rule in the same hospitals (0.234 vs. 0.008), but in a hospital it has never seen it drops to the level of the clinical rule. Evaluations on the PhysioNet 2019 data should take record length into account.

**Next step (stage 10):** whether training that cannot rely on the shortcut fixes the transfer to another hospital was tested; it does not (see 10_shortcut_free_training.md).
