# 16. A Reusable Check for the Record-Length Shortcut

## Question

Stages 9–15 found that on PhysioNet/CinC 2019 much of the full-record score comes from how long a patient has been recorded: septic patients' records end shortly after onset, so still being in the data reveals the outcome. The challenge winner relies on it too. **Can this shortcut be found automatically, in any hourly dataset, before a model is trained?**

## The check

`sepsisai.shortcut_check` takes one row per patient per time step with a 0/1 label and needs no model. It measures:

| Measure | Meaning | Flag when |
|---|---|---|
| Time-only AUROC | How well the time step alone separates positive from negative rows (each row scored with its time step's label rate) | ≥ 0.65 |
| Enrichment | Share of positives among patients still recorded at step t, divided by the overall share | ≥ 3× at any step |
| Tail | Steps recorded after a positive patient's first positive label | 90th percentile ≤ 12 |

Two or more flags give the verdict **likely**, one **possible**, none **not detected**. The suggested evaluation horizon is the first step at which positives among those still recorded exceed 2× the overall share. The tests check that a synthetic dataset with the pattern is flagged on all three measures and a synthetic clean one on none (`tests/test_shortcut_check.py`).

Usage on any dataset (CSV or Parquet):

```bash
python -m sepsisai.shortcut_check records.parquet --id patient_id --time hour --label SepsisLabel --out out/
```

## Results on PhysioNet/CinC 2019

![](figures/shortcut_check.png)

|                                                                    | Both hospitals   | Hospital A       | Hospital B       | Both hospitals, first 48 h only   |
|:-------------------------------------------------------------------|:-----------------|:-----------------|:-----------------|:----------------------------------|
| Verdict (flags)                                                    | **likely** (3/3) | **likely** (3/3) | **likely** (3/3) | **possible** (1/3)                |
| Time-only AUROC                                                    | 0.70             | 0.70             | 0.71             | 0.57                              |
| Largest enrichment among those still recorded                      | 11.5× (step 96)  | 11.2× (step 59)  | 12.0× (step 93)  | 1.0× (step 0)                     |
| Hours recorded after the first positive label (median / 90th pct.) | 9 / 9            | 9 / 9            | 9 / 9            | 9 / 9                             |
| Median hours recorded (septic / non-septic)                        | 38 / 39          | 38 / 39          | 37 / 38          | 20 / 39                           |
| Suggested evaluation horizon                                       | first 49 h       | first 49 h       | first 49 h       | none needed                       |

## Findings

1. **The check finds the shortcut on both hospitals, on all three measures.** Time alone separates the labels with AUROC 0.70; among patients still recorded at hour 60, 82% are septic against 7.3% overall; 90% of septic records stop within 9 hours of the first positive label (the label starts 6 hours before onset, so this is about 3 hours after onset). Hospital A and B look the same.
2. **The usual sanity check would miss it.** Median stay is almost the same for septic and non-septic patients (38 and 39 hours). The shortcut is not in the average length but in when records stop relative to the event, which is what the tail and enrichment measure.
3. **The suggested horizon matches the one chosen by hand.** The check suggests evaluating the first 49 hours; stage 9 chose 48 hours by looking at the data.
4. **Cutting the records to the first 48 hours removes most of the shortcut but not all.** Time-only AUROC falls from 0.70 to 0.57 and enrichment from 11.5× to 1.0×; the tail flag stays, because septic records still stop soon after onset. The verdict drops from likely to possible.

## Limits

- The thresholds are rules of thumb set on one dataset and synthetic data; they mark what to look at, not a proof that a model uses the shortcut (stages 9–10 test that directly).
- Time is counted from each patient's first row; a dataset whose records start at different points of the stay needs a common time origin first.
- The time-only AUROC is computed in-sample, so it is an upper bound for a model that sees only time.
