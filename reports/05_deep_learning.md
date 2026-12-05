# 5. Deep Learning: GRU and Causal Transformer

## Approach

LightGBM was given 194 hand-crafted features (trends, clinical scores...). The sequence models were given only **raw** information for each hour and were expected to learn the trends themselves:

- last measured value (34), whether it was measured in this hour (34), time since the last measurement (34), age/gender/unit/time (7)
- **GRU:** steps through the hours, summarizing the patient's history in a memory vector
- **Causal Transformer:** each hour attends to itself and all earlier hours; future hours are masked
- **LightGBM + GRU:** the average of the two models' logits (combining models that make different kinds of errors)

Neither model can see the future; `tests/test_deep.py` checks this. Training: hourly weighted cross-entropy, AdamW, early stopping on validation AUPRC. The threshold was chosen on the validation set by utility.

## Summary (test sets, normalized utility)

|                                               |   Internal test |   A → A |   A → B (external validation) |
|:----------------------------------------------|----------------:|--------:|------------------------------:|
| LightGBM (stage 4, 194 hand-crafted features) |           0.451 |   0.422 |                         0.262 |
| GRU (raw sequence)                            |           0.369 |   0.325 |                         0.164 |
| Causal Transformer (raw sequence)             |           0.365 |   0.38  |                         0.272 |
| LightGBM + GRU average                        |           0.422 |   0.4   |                         0.266 |

## Detail: internal test

|                                               |   utility |   auroc |   auprc |   alarm_rate_% |   threshold |
|:----------------------------------------------|----------:|--------:|--------:|---------------:|------------:|
| LightGBM (stage 4, 194 hand-crafted features) |     0.451 |   0.852 |   0.125 |         14.031 |       0.028 |
| GRU (raw sequence)                            |     0.369 |   0.81  |   0.104 |         14.824 |       0.118 |
| Causal Transformer (raw sequence)             |     0.365 |   0.806 |   0.113 |         14.738 |       0.268 |
| LightGBM + GRU average                        |     0.422 |   0.845 |   0.132 |         13.922 |      -2.819 |

## Detail: A → B external validation

|                                               |   utility |   auroc |   auprc |   alarm_rate_% |   threshold |
|:----------------------------------------------|----------:|--------:|--------:|---------------:|------------:|
| LightGBM (stage 4, 194 hand-crafted features) |     0.262 |   0.762 |   0.064 |         12.401 |       0.018 |
| GRU (raw sequence)                            |     0.164 |   0.717 |   0.049 |         10.317 |       0.089 |
| Causal Transformer (raw sequence)             |     0.272 |   0.776 |   0.07  |         12.043 |       0.121 |
| LightGBM + GRU average                        |     0.266 |   0.768 |   0.066 |          7.663 |      -2.983 |

## How much is lost when the hospital changes?

The same A model, on A's test patients and on hospital B:

|                                               |   A→A minus A→B |
|:----------------------------------------------|----------------:|
| LightGBM (stage 4, 194 hand-crafted features) |           0.159 |
| GRU (raw sequence)                            |           0.16  |
| Causal Transformer (raw sequence)             |           0.108 |
| LightGBM + GRU average                        |           0.134 |

## Interpretation

1. **In the same hospitals LightGBM leads clearly.** Internal test: LightGBM 0.451, GRU 0.369, Transformer 0.365. This is a common result on tabular data: at this data size, hand-crafted features (trends, clinical scores, measurement rates) are stronger than what a deep model learns on its own.
2. **But the Transformer transfers best to the other hospital.** On hospital B: Transformer 0.272, LightGBM 0.262, GRU 0.164. When the hospital changes the Transformer loses 0.11 points; LightGBM 0.16, GRU 0.16. A possible explanation: LightGBM's features and tree splits fit hospital A's measurement habits (such as how often tests are ordered) more tightly.
3. **The gap between GRU and Transformer is striking.** With the same inputs the GRU drops much more on B than the Transformer (0.16 vs. 0.11). The Transformer can look at the whole history directly at every hour; the GRU squeezes the history into a single memory vector, and this compression may be more prone to memorizing A-specific patterns.
4. **Combining did not help.** The LightGBM + GRU average changes the score by -0.029 on the internal test and +0.003 on B. AUPRC rises slightly, but alarm timing gets worse.
5. **Limitation:** each model was trained once with a single random seed and without confidence intervals. Differences of 0.01-0.02 may be noise; the Transformer's lead on B (0.272 vs. 0.262) is a hopeful sign, not a firm result. Stage 8 (08_results.md) repeats the training with three seeds and adds patient-level bootstrap confidence intervals: with those, the lead on B disappears.
