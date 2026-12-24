# 19. A Bounded Hyperparameter Search for LightGBM

## Question

The main LightGBM settings were fixed in advance and never tuned. Would tuning change the conclusions: the internal score, the halving on the first 48 hours, or the weak transfer to hospital B?

## Method

- **Search:** 16 settings on the internal training set: the fixed setting and 15 drawn at random (seeded) from the grid below, learning rate kept at 0.05, each with early stopping on validation AUPRC (up to 3,000 trees), as in the main model.
- **Choice:** the best validation AUPRC. The test sets were not used during the search.
- **Comparison:** on the internal test set and on hospital B (models trained on hospital A), on complete records and on the first 48 hours: the saved main model, the fixed setting retrained the way the search trains, the tuned setting, and the SIRS rule. Thresholds are chosen on validation data at the same horizon; differences in utility have paired patient-level bootstrap 95% intervals (1,000 resamples).
- **Bins:** the search builds LightGBM's histogram bins once, without the training seed, so they come from a different random sample of rows than the main model's. Early stopping reacts to that: the fixed setting stopped at fewer trees than the saved main model. The retrained fixed model separates this effect from the effect of the settings. (An earlier version of this report blamed 32-bit input; [report 21](21_seed_ensemble.md) tested the possible causes one at a time and found this one.)

| Parameter | Values tried | Fixed in advance |
|---|---|:---:|
| `num_leaves` | 15, 31, 63, 127, 255 | 63 |
| `min_child_samples` | 50, 100, 200, 500, 1000 | 200 |
| `feature_fraction` | 0.5, 0.7, 0.9 | 0.7 |
| `bagging_fraction` | 0.6, 0.8, 1.0 | 0.8 |
| `lambda_l2` | 0.0, 1.0, 5.0, 20.0 | 1.0 |

## Search results (validation set)

|    |   num_leaves |   min_child_samples |   feature_fraction |   bagging_fraction |   lambda_l2 |   trees |   val AUPRC |                  |
|---:|-------------:|--------------------:|-------------------:|-------------------:|------------:|--------:|------------:|:-----------------|
|  1 |           63 |                 100 |                0.5 |                1   |          20 |      92 |     0.14514 |                  |
|  2 |           31 |                1000 |                0.7 |                0.6 |           1 |      52 |     0.14458 |                  |
|  3 |           15 |                1000 |                0.9 |                0.6 |           5 |      80 |     0.14311 |                  |
|  4 |           63 |                 100 |                0.5 |                0.8 |          20 |      69 |     0.14297 |                  |
|  5 |           15 |                 200 |                0.5 |                1   |           5 |     140 |     0.14227 |                  |
|  6 |           15 |                 500 |                0.7 |                0.8 |           1 |      95 |     0.14215 |                  |
|  7 |           15 |                 500 |                0.9 |                0.8 |           0 |      86 |     0.1393  |                  |
|  8 |          127 |                 200 |                0.5 |                1   |           1 |      64 |     0.13632 |                  |
|  9 |          255 |                 200 |                0.9 |                1   |          20 |      84 |     0.13607 |                  |
| 10 |           63 |                1000 |                0.9 |                1   |           5 |      58 |     0.13588 |                  |
| 11 |           63 |                 200 |                0.7 |                0.8 |           1 |      48 |     0.13547 | fixed in advance |
| 12 |          127 |                  50 |                0.7 |                0.6 |           5 |      59 |     0.13337 |                  |
| 13 |          127 |                 200 |                0.9 |                0.8 |           1 |      57 |     0.12794 |                  |
| 14 |          255 |                 500 |                0.7 |                1   |           1 |      53 |     0.12744 |                  |
| 15 |          127 |                  50 |                0.7 |                0.8 |           1 |      65 |     0.12537 |                  |
| 16 |          255 |                  50 |                0.9 |                0.6 |           0 |      73 |     0.11212 |                  |

The setting fixed in advance ranked **11 of 16** (validation AUPRC 0.1355; best 0.1451). The chosen setting changes `min_child_samples` 200 → 100, `feature_fraction` 0.7 → 0.5, `bagging_fraction` 0.8 → 1.0, `lambda_l2` 1.0 → 20.0: fewer features per tree and a much stronger L2 penalty, i.e. more regularization.

## Test results

**Internal test**

| Model | Trees | Utility, complete | Utility, first 48 h | AUROC, first 48 h | AUPRC, complete |
|---|:---:|:---:|:---:|:---:|:---:|
| Fixed (main model) | 120 | 0.451 | 0.234 | 0.815 | 0.126 |
| Fixed, retrained | 48 | 0.421 | 0.190 | 0.800 | 0.123 |
| Tuned | 92 | 0.437 | 0.214 | 0.812 | 0.144 |
| SIRS rule | – | 0.083 | 0.008 | 0.635 | 0.029 |

| Difference | Complete records | First 48 h |
|---|:---:|:---:|
| Tuned − Fixed (main model) | -0.014 [-0.027, -0.001], significant | -0.020 [-0.040, +0.000], not significant |
| Tuned − Fixed, retrained | +0.016 [+0.001, +0.032], significant | +0.024 [+0.000, +0.048], significant |
| Fixed, retrained − Fixed (main model) | -0.030 [-0.044, -0.017], significant | -0.044 [-0.069, -0.020], significant |
| Fixed (main model) − SIRS rule | +0.368 [+0.327, +0.408], significant | +0.224 [+0.169, +0.280], significant |
| Tuned − SIRS rule | +0.354 [+0.314, +0.395], significant | +0.204 [+0.148, +0.259], significant |

**Hospital B (trained on A)**

| Model | Trees | Utility, complete | Utility, first 48 h | AUROC, first 48 h | AUPRC, complete |
|---|:---:|:---:|:---:|:---:|:---:|
| Fixed (main model) | 210 | 0.262 | 0.012 | 0.683 | 0.064 |
| Fixed, retrained | 145 | 0.283 | 0.051 | 0.705 | 0.067 |
| Tuned | 111 | 0.281 | 0.051 | 0.732 | 0.073 |
| SIRS rule | – | -0.014 | 0.023 | 0.641 | 0.028 |

| Difference | Complete records | First 48 h |
|---|:---:|:---:|
| Tuned − Fixed (main model) | +0.018 [+0.007, +0.030], significant | +0.039 [+0.022, +0.056], significant |
| Tuned − Fixed, retrained | -0.002 [-0.010, +0.007], not significant | +0.001 [-0.011, +0.013], not significant |
| Fixed, retrained − Fixed (main model) | +0.020 [+0.010, +0.030], significant | +0.038 [+0.023, +0.054], significant |
| Fixed (main model) − SIRS rule | +0.276 [+0.242, +0.311], significant | -0.012 [-0.041, +0.018], not significant |
| Tuned − SIRS rule | +0.294 [+0.257, +0.333], significant | +0.028 [+0.005, +0.049], significant |

## Findings

1. **The setting fixed in advance was not the best on validation data, but the gap is small** (AUPRC 0.1355 vs. 0.1451, rank 11 of 16).
2. **Under the same training conditions, tuning helped a little on the internal test set.** Tuned − retrained fixed: complete records +0.016 [+0.001, +0.032], significant; first 48 h +0.024 [+0.000, +0.048], significant. Test AUPRC, the criterion the search optimized, rose as well (0.126 → 0.144). Neither utility difference stays significant after the correction for multiple comparisons in report 20.
3. **But retraining alone moved utility as much as tuning did.** The same fixed setting, retrained with bins from another sample of rows, stopped at 48 trees instead of 120 and scored -0.030 [-0.044, -0.017], significant (complete) and -0.044 [-0.069, -0.020], significant (first 48 h) against the saved main model. So the tuned model is not better than the main model (complete -0.014 [-0.027, -0.001], significant; first 48 h -0.020 [-0.040, +0.000], not significant). Differences of a few hundredths in utility between single training runs should not be read as real.
4. **On hospital B the settings made no difference; the training run did.** Tuned − retrained fixed on B's first 48 hours +0.001 [-0.011, +0.013], not significant, but both retrained models scored 0.051 against the main model's 0.012 (+0.038 [+0.023, +0.054], significant). Against the SIRS rule there: main model -0.012 [-0.041, +0.018], not significant; tuned +0.028 [+0.005, +0.049], significant. Transfer to B's first 48 hours stays close to the clinical rule; whether a given run lands just at or just above it is within run-to-run variation (stage 10: 0.027 ± 0.024 over three seeds for the same model; SIRS 0.023).
5. **The main conclusions hold for every setting.** The score roughly halves on the first 48 hours (tuned: 0.437 → 0.214), and B's first 48 hours stay far below the internal test set (0.051 vs. 0.214) and below what fine-tuning with B data reached in stage 11 (0.134 with 5,000 B patients, 0.173 with 10,000; measured on half of B, so only roughly comparable). The main model is kept unchanged.

## Limits

- A bounded random search (16 settings, one seed, learning rate fixed), not an exhaustive one; it can show whether tuning changes the conclusions, not that no better setting exists.
- The choice was made on internal validation AUPRC, the same criterion as early stopping; a choice by validation utility could pick differently.
- Each model was trained once (one seed). Finding 3 shows how much a single run can vary; report 21 measures it over ten seeds for the main settings.
