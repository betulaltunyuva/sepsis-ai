# 11. Hospital Adaptation

## Question

Stage 10 showed that removing the shortcut does not fix the transfer to another hospital: models trained on A stayed at the level of the clinical rule (SIRS) in the first 48 hours of hospital B. The question of this stage: **if a small amount of data is collected from B, how much does the model improve, and how many patients are enough?**

## Method

- B's 20,000 patients were split in two, keeping the sepsis rate: an **adaptation pool** (10,000) and the **B test set** (10,000 patients, 368 of them septic in the first 48 hours). No adaptation step touched the test set (`splits/hospital_b_adaptation.csv`).
- Samples of 250, 500, 1,000, 2,500, 5,000, 10,000 patients were drawn from the pool; each size was repeated 5 times with different patients.
- Starting model: stage 10's "trained on first 48 h" LightGBM (trained on A).
- All training, threshold selection and evaluation used the first 48 hours of each patient.

| Strategy | What is done |
|---|---|
| No adaptation | The A model with the threshold chosen on A's validation set (today's situation) |
| Threshold only | The same A model; the threshold is re-chosen on the whole B sample. The model does not change |
| Fine-tuning | 100 new trees are added to the A model using 70% of the B sample (learning rate 0.02); the threshold is chosen on the other 30% |
| B-only model | A is forgotten; a model is trained from scratch on 70% of the B sample; threshold on the other 30% |
| SIRS | The clinical rule; threshold chosen on the whole B sample |

Number of septic patients in the samples (note how few there are in the small samples):

| patients used from B   | septic patients in the sample (mean, min–max)   |
|:-----------------------|:------------------------------------------------|
| 250                    | 10 (6–15)                                       |
| 500                    | 19 (16–22)                                      |
| 1,000                  | 37 (21–48)                                      |
| 2,500                  | 94 (87–102)                                     |
| 5,000                  | 190 (183–206)                                   |
| 10,000                 | 375 (375–375)                                   |

## Results

![](figures/adaptation.png)

### Utility (mean ± std over 5 repeats)

|                                | 250            | 500            | 1,000         | 2,500         | 5,000         | 10,000        |
|:-------------------------------|:---------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| No adaptation (A threshold)    | 0.023 ± 0.000  | 0.023 ± 0.000  | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.023 ± 0.000 |
| Threshold only (chosen on B)   | 0.011 ± 0.015  | 0.020 ± 0.005  | 0.014 ± 0.009 | 0.018 ± 0.011 | 0.022 ± 0.001 | 0.021 ± 0.000 |
| Fine-tuning (A model + B data) | 0.025 ± 0.062  | 0.021 ± 0.060  | 0.075 ± 0.041 | 0.068 ± 0.047 | 0.134 ± 0.007 | 0.173 ± 0.020 |
| B-only model                   | −0.017 ± 0.045 | −0.047 ± 0.134 | 0.019 ± 0.053 | 0.053 ± 0.029 | 0.112 ± 0.018 | 0.139 ± 0.021 |
| SIRS (threshold chosen on B)   | 0.008 ± 0.009  | 0.011 ± 0.008  | 0.008 ± 0.009 | 0.011 ± 0.008 | 0.015 ± 0.000 | 0.015 ± 0.000 |

### AUROC (mean ± std over 5 repeats)

|                                | 250           | 500           | 1,000         | 2,500         | 5,000         | 10,000        |
|:-------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| No adaptation (A threshold)    | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 |
| Threshold only (chosen on B)   | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 | 0.709 ± 0.000 |
| Fine-tuning (A model + B data) | 0.742 ± 0.008 | 0.741 ± 0.030 | 0.776 ± 0.017 | 0.793 ± 0.006 | 0.800 ± 0.002 | 0.816 ± 0.005 |
| B-only model                   | 0.673 ± 0.015 | 0.691 ± 0.037 | 0.733 ± 0.029 | 0.771 ± 0.009 | 0.790 ± 0.006 | 0.804 ± 0.005 |
| SIRS (threshold chosen on B)   | 0.651 ± 0.000 | 0.651 ± 0.000 | 0.651 ± 0.000 | 0.651 ± 0.000 | 0.651 ± 0.000 | 0.651 ± 0.000 |

### With 1,000 patients: confidence intervals and comparisons (first repeat)

|                                | utility [95% CI]      |
|:-------------------------------|:----------------------|
| No adaptation (A threshold)    | 0.023 [−0.006, 0.051] |
| Threshold only (chosen on B)   | 0.004 [−0.001, 0.011] |
| Fine-tuning (A model + B data) | 0.016 [0.005, 0.029]  |
| B-only model                   | 0.008 [−0.004, 0.022] |
| SIRS (threshold chosen on B)   | 0.015 [0.003, 0.028]  |

| comparison                                                    | difference [95% CI]     | result               |
|:--------------------------------------------------------------|:------------------------|:---------------------|
| Threshold only (chosen on B) − No adaptation (A threshold)    | −0.018 [−0.046, 0.009]  | not distinguishable  |
| Fine-tuning (A model + B data) − No adaptation (A threshold)  | −0.006 [−0.032, 0.021]  | not distinguishable  |
| B-only model − No adaptation (A threshold)                    | −0.015 [−0.043, 0.015]  | not distinguishable  |
| Fine-tuning (A model + B data) − Threshold only (chosen on B) | +0.012 [0.003, 0.023]   | significantly better |
| B-only model − Fine-tuning (A model + B data)                 | −0.008 [−0.017, −0.000] | significantly worse  |
| Fine-tuning (A model + B data) − SIRS (threshold chosen on B) | +0.001 [−0.014, 0.016]  | not distinguishable  |
| Threshold only (chosen on B) − SIRS (threshold chosen on B)   | −0.011 [−0.024, 0.002]  | not distinguishable  |

### With 10,000 patients: confidence intervals and comparisons (first repeat)

|                                | utility [95% CI]      |
|:-------------------------------|:----------------------|
| No adaptation (A threshold)    | 0.023 [−0.006, 0.051] |
| Threshold only (chosen on B)   | 0.021 [−0.010, 0.051] |
| Fine-tuning (A model + B data) | 0.155 [0.103, 0.202]  |
| B-only model                   | 0.107 [0.058, 0.160]  |
| SIRS (threshold chosen on B)   | 0.015 [0.003, 0.028]  |

| comparison                                                    | difference [95% CI]     | result               |
|:--------------------------------------------------------------|:------------------------|:---------------------|
| Threshold only (chosen on B) − No adaptation (A threshold)    | −0.002 [−0.004, 0.002]  | not distinguishable  |
| Fine-tuning (A model + B data) − No adaptation (A threshold)  | +0.132 [0.094, 0.169]   | significantly better |
| B-only model − No adaptation (A threshold)                    | +0.085 [0.040, 0.129]   | significantly better |
| Fine-tuning (A model + B data) − Threshold only (chosen on B) | +0.134 [0.096, 0.170]   | significantly better |
| B-only model − Fine-tuning (A model + B data)                 | −0.047 [−0.077, −0.015] | significantly worse  |
| Fine-tuning (A model + B data) − SIRS (threshold chosen on B) | +0.140 [0.091, 0.185]   | significantly better |
| Threshold only (chosen on B) − SIRS (threshold chosen on B)   | +0.006 [−0.024, 0.036]  | not distinguishable  |

## Findings

1. **Changing only the threshold does not help.** However much data there is, the threshold chosen on B stays between 0.011 and 0.022; without adaptation 0.023. The problem is not the threshold but how the model ranks patients: the A model's AUROC on B is 0.709.
2. **With enough data fine-tuning is strong and reliable.** From 5,000 patients on it is consistent across repeats: 0.134 ± 0.007. With 10,000 patients 0.173 ± 0.020; in the first repeat the difference from no adaptation is +0.132 [0.094, 0.169] (significantly better). This is above the score the same model gets in its own hospital (A → A, 0.149).
3. **With small samples the result depends on luck.** At 250–2,500 patients the standard deviation of fine-tuning is 0.041–0.062; in some repeats it falls below even the unadapted model. With very few septic patients in the sample (see the table) the threshold cannot be chosen reliably.
4. **The model improves even with little data; choosing the threshold is the hard part.** Fine-tuning raises AUROC from 0.709 to 0.742 even with 250 patients, and it rises steadily with more data to 0.816 at 10,000 patients. The large swings in utility most likely come from the threshold being chosen with few septic patients (it is chosen on 30% of the sample).
5. **A's knowledge helps.** Fine-tuning beats the B model trained from scratch at every size; at 10,000 patients 0.173 vs. 0.139 (B only − fine-tuning = −0.047 [−0.077, −0.015], significantly worse). With small samples the model trained from scratch is worse than even the unadapted A model.
6. **Adapting the clinical rule changes nothing.** Even with its threshold chosen on B, SIRS scores 0.008–0.015.

## What does it mean?

In a new hospital this model **cannot be used as it is**: it stays at the level of the clinical rule, and tuning only the alarm threshold does not fix that. But when **the A model is fine-tuned with data from the new hospital**, performance rises clearly, and with 10,000 patients it passes the level it reaches in its own hospital. The practical takeaway: a reliable adaptation needs about **5,000 ICU patients** from the new hospital (~190 septic patients in this dataset); with fewer, the result depends on luck.

**Limitations and next steps:**

- The fine-tuning settings (100 trees, learning rate 0.02) were kept fixed; more cautious settings for small samples, or choosing the threshold with more patients (e.g. cross-validation), could reduce the swings with small samples.
- Only one new hospital (B) was tested; whether the finding holds in other hospitals is unknown.
- In real use adaptation data accumulates over time; a continuously updated model should be studied separately.
