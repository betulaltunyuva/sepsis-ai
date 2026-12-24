# 21. Training Seeds: How Much Is Luck, and Does an Ensemble Help?

## Question

Reports 10 and 19 showed that retraining the same model can move utility by a few hundredths. How large is that luck over ten seeds, where does it come from, and does averaging ten models remove it?

## Method

- **Models:** ten LightGBM models with the main settings that differ only in the training seed (42, 7, 123, 1, 2, 3, 4, 5, 6, 8), for the internal split and for hospital A. Seeds and their number were fixed before looking at any result.
- **Ensemble:** the mean of the ten predicted probabilities.
- **Evaluation:** as before: thresholds chosen on validation patients at the same horizon, paired patient-level bootstrap intervals (1,000 resamples). "Average single model" is the mean utility of the ten models in each resample.
- **Correction:** Holm's method over all 18 ensemble comparisons in this report.
- **Check:** the model with seed 42 reproduces the saved predictions of the main model on all three test sets.

## Results

![Utility of ten seeds and their ensemble; utility against the number of trees](figures/seed_ensemble.png)

| Test set | Records | One seed, mean ± SD | Lowest–highest | Main model (seed 42) | Ensemble [95% CI] | SIRS |
|---|---|:---:|:---:|:---:|:---:|:---:|
| Internal test (A + B) | complete | 0.439 ± 0.008 | 0.428 to 0.451 | 0.451 | **0.445** [0.406, 0.481] | 0.083 |
| Internal test (A + B) | first 48 h | 0.215 ± 0.012 | 0.194 to 0.234 | 0.234 | **0.235** [0.175, 0.287] | 0.008 |
| Hospital A (trained on A) | complete | 0.423 ± 0.007 | 0.413 to 0.431 | 0.422 | **0.429** [0.384, 0.473] | 0.053 |
| Hospital A (trained on A) | first 48 h | 0.171 ± 0.012 | 0.156 to 0.194 | 0.165 | **0.178** [0.113, 0.238] | 0.001 |
| Hospital B (trained on A) | complete | 0.274 ± 0.023 | 0.246 to 0.301 | 0.262 | **0.286** [0.262, 0.312] | −0.014 |
| Hospital B (trained on A) | first 48 h | 0.036 ± 0.030 | −0.003 to 0.070 | 0.012 | **0.054** [0.033, 0.073] | 0.023 |

### Differences (95% interval, Holm-adjusted p)

| Test set | Records | Ensemble − average single model | Ensemble − main model | Ensemble − SIRS |
|---|---|:---:|:---:|:---:|
| Internal test (A + B) | complete | +0.006 [−0.000, +0.012], adjusted p 0.427 | −0.007 [−0.017, +0.004], adjusted p 1.000 | +0.362 [+0.319, +0.402], adjusted p <0.001 |
| Internal test (A + B) | first 48 h | +0.019 [+0.008, +0.031], adjusted p 0.011 | +0.000 [−0.019, +0.020], adjusted p 1.000 | +0.225 [+0.169, +0.277], adjusted p <0.001 |
| Hospital A (trained on A) | complete | +0.007 [−0.007, +0.020], adjusted p 1.000 | +0.008 [−0.018, +0.034], adjusted p 1.000 | +0.378 [+0.308, +0.452], adjusted p <0.001 |
| Hospital A (trained on A) | first 48 h | +0.008 [−0.015, +0.031], adjusted p 1.000 | +0.013 [−0.029, +0.058], adjusted p 1.000 | +0.176 [+0.116, +0.238], adjusted p <0.001 |
| Hospital B (trained on A) | complete | +0.013 [+0.008, +0.018], adjusted p <0.001 | +0.024 [+0.014, +0.034], adjusted p <0.001 | +0.300 [+0.263, +0.339], adjusted p <0.001 |
| Hospital B (trained on A) | first 48 h | +0.018 [+0.010, +0.027], adjusted p <0.001 | +0.042 [+0.026, +0.057], adjusted p <0.001 | +0.030 [+0.008, +0.051], adjusted p 0.039 |

### How many models are needed?

Mean ± SD over 10 random subsets of the ten models (the subsets overlap, so their SD is too small).

| Test set (first 48 h) | 1 model | 3 models | 5 models | 10 models |
|---|:---:|:---:|:---:|:---:|
| Internal test (A + B) | 0.215 ± 0.012 | 0.231 ± 0.006 | 0.232 ± 0.007 | 0.235 |
| Hospital A (trained on A) | 0.171 ± 0.012 | 0.176 ± 0.011 | 0.183 ± 0.009 | 0.178 |
| Hospital B (trained on A) | 0.036 ± 0.030 | 0.049 ± 0.017 | 0.054 ± 0.009 | 0.054 |

### The same hospital-A models, cut at a fixed number of trees (first 48 h)

Early stopping on hospital A's validation patients kept between 69 and 284 trees. Models shorter than a cut are left out of its row.

| Trees kept | Models | Hospital A → A | Hospital A → B | Lowest–highest on B |
|:---:|:---:|:---:|:---:|:---:|
| 50 | 10 | 0.173 ± 0.013 | 0.086 ± 0.005 | 0.077 to 0.093 |
| 100 | 6 | 0.174 ± 0.008 | 0.061 ± 0.006 | 0.054 to 0.070 |
| 150 | 6 | 0.170 ± 0.007 | 0.041 ± 0.009 | 0.033 to 0.056 |
| 200 | 5 | 0.162 ± 0.002 | 0.017 ± 0.007 | 0.008 to 0.024 |

## Findings

1. **The main model's internal score is the highest of ten seeds.** Seed 42 was fixed in advance, but it gave the highest internal utility: 0.451 on complete records against a typical 0.439 ± 0.008, and 0.234 on the first 48 hours against 0.215 ± 0.012. On hospital B it was one of the weaker ones (rank 8 of 10 on the first 48 hours: 0.012 against 0.036 ± 0.030). The averages over seeds are the better summary of the method.
2. **The ensemble beats the average single model, by about 0.02 on the first 48 hours.** Internal: +0.019 [+0.008, +0.031], adjusted p 0.011. Hospital B: +0.018 [+0.010, +0.027], adjusted p <0.001. On hospital A's own test patients the gain is not measurable (+0.008 [−0.015, +0.031], adjusted p 1.000). Internally it only matches the lucky seed 42 (+0.000 [−0.019, +0.020], adjusted p 1.000). What it buys is a score that does not depend on one draw.
3. **On hospital B, seed luck is mostly training length.** Over the ten models, more trees went with a lower score on B's first 48 hours (rank correlation −0.94). Cutting the same models shows that length itself is the reason: at 50 trees all ten score 0.077–0.093 on B, above SIRS (0.023), and the spread between seeds nearly disappears (0.086 ± 0.005); all five models that reach 200 trees fall, to 0.017 ± 0.007. On hospital A the same cuts change little (0.173 ± 0.013 at 50 trees, 0.162 ± 0.002 at 200). The likely reading: later trees fit details of hospital A that do not carry over, and data from hospital A alone barely show it.
4. **The main conclusions hold, one of them in a softer form.** The internal score still halves on the first 48 hours (ensemble 0.445 → 0.235). Transfer to B stays weak (0.054 for the ensemble against 0.178 on hospital A, and 0.134 after fine-tuning with 5,000 local patients in report 11, measured on half of B). But "no better than SIRS on B" described the main model, not the method: the ensemble is slightly better than SIRS there (+0.030 [+0.008, +0.051], adjusted p 0.039). This is the weakest of the differences that hold, and it would not survive a correction over all tests of the project.
5. **The open question of report 19 is answered.** There the main settings, retrained, stopped at 48 trees instead of 120. The cause is the seed for LightGBM's histogram bins: the search built its bins without the training seed, so they came from a different random sample of rows. Changing only that gives 48 trees; changing only the other setting that differed (`feature_pre_filter`) leaves 120. The earlier explanation, 32-bit input, was wrong: the features are stored in 32 bits and were for the main model too. The scores in report 19 are not affected.

The main model is kept: it was fixed in advance, and every other report builds on it.

## Limits

- Finding 3 was made after seeing hospital B's results, so "50 trees" is an explanation, not a tuned setting. A fair test would choose shorter models by a rule that uses hospital A only, and check it on another hospital.
- Ten seeds describe the spread for this data split and these settings; a different patient split adds its own variation.
- The bootstrap intervals cover which patients were drawn; the spread over seeds covers training. Neither covers both.
