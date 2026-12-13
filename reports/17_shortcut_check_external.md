# 17. The Shortcut Check on Other ICU Datasets

## Question

The record-length check (stage 16) flags PhysioNet/CinC 2019 on all three measures. Is this a property of ICU data in general, or of how this dataset was prepared? And does the check stay quiet where no shortcut should exist?

## Data

Two open-access PhysioNet datasets, downloaded by the script (about 7 MB; only stay lengths and outcomes are used, no measurements):

| Dataset | Records | Task built for the check |
|---|---|---|
| PhysioNet/CinC 2012, set A [Silva et al. 2012] | 4,000 ICU patients, each record cut at 48 hours by design | In-hospital death, the same label on every hour (the challenge's task) |
| eICU Collaborative Research Database demo [Pollard et al. 2018] | 2,507 ICU stays from many US hospitals, whole stays from admission to discharge or death | **Decompensation:** label 1 in the 24 hours before death in the ICU, a widely used benchmark task [Harutyunyan et al. 2019]; and **ICU mortality** on every hour |
| *(same eICU stays)* | | **Sepsis, Sepsis-3-style:** the PhysioNet 2019 recipe (suspected infection and a rise of at least 2 points in a partial SOFA score within 48 h before to 24 h after it; label from 6 h before onset to the end of the stay), with the first systemic antibiotic order as suspected infection |

PhysioNet 2012 is a negative control: a fixed record length leaves nothing for record length to reveal. eICU shows what natural ICU records look like when they end at discharge or death. The check's time-only AUROC is in-sample (each hour scored with its own label rate), an upper bound that noise inflates on small data; the findings therefore use a cross-fitted version (5 folds of patients: rates learned on four, scored on the fifth) with a 95% interval from 200 patient-level bootstrap resamples. Where time carries no signal, cross-fitted values fall slightly below 0.5: a fold with more positives at a given hour leaves fewer for the other folds, so the learned rates lean the wrong way. Values near or below 0.5 therefore mean no usable signal.

## Results

![](figures/shortcut_check_external.png)

|                                                                    | PhysioNet 2019 (sepsis)   | PhysioNet 2012 (in-hospital death, first 48 h)   | eICU demo (decompensation, 24 h)   | eICU demo (ICU mortality, every hour)   | eICU demo (sepsis, Sepsis-3-style)   |
|:-------------------------------------------------------------------|:--------------------------|:-------------------------------------------------|:-----------------------------------|:----------------------------------------|:-------------------------------------|
| Patients or stays (positive)                                       | 40,336 (2,932, 7.3%)      | 4,000 (554, 13.8%)                               | 2,507 (126, 5.0%)                  | 2,507 (126, 5.0%)                       | 2,507 (109, 4.3%)                    |
| Verdict (flags)                                                    | **likely** (3/3)          | **not detected** (0/3)                           | **not detected** (0/3)             | **not detected** (0/3)                  | **possible** (1/3)                   |
| Time-only AUROC, in-sample (the check's measure)                   | 0.70                      | 0.50                                             | 0.57                               | 0.60                                    | 0.65                                 |
| Time-only AUROC, cross-fitted (95% CI)                             | 0.70 (0.69–0.71)          | 0.47 (0.44–0.48)                                 | 0.45 (0.37–0.53)                   | 0.57 (0.40–0.64)                        | 0.63 (0.49–0.67)                     |
| Largest enrichment among those still recorded                      | 11.5× (hour 96)           | 1.0× (hour 47)                                   | 2.4× (hour 207)                    | 2.4× (hour 207)                         | 3.3× (hour 168)                      |
| Hours recorded after the first positive label (median / 90th pct.) | 9 / 9                     | 47 / 47                                          | 23 / 23                            | 40 / 180                                | 64 / 222                             |
| Median hours recorded (positive / negative)                        | 38 / 39                   | 48 / 48                                          | 40 / 36                            | 40 / 36                                 | 66 / 35                              |
| Suggested evaluation horizon                                       | first 49 h                | none needed                                      | first 161 h                        | first 161 h                             | first 53 h                           |

## Findings

1. **The check stays quiet on the negative control.** On PhysioNet 2012, where every record covers the same 48 hours, time separates nothing (cross-fitted AUROC 0.47 (0.44–0.48), in-sample 0.50) and positives are never more than 1.04× as common among those still recorded: verdict *not detected*.
2. **Natural ICU records show a much weaker pattern.** In eICU, stays that end in death are somewhat longer (median 40 vs. 36 hours). Out of sample, time carries no usable signal: cross-fitted AUROC 0.45 (0.37–0.53) for decompensation and 0.57 (0.40–0.64) for ICU mortality (in-sample 0.57 and 0.60); enrichment reaches 2.4× only after about 207 hours. No measure passes its threshold.
3. **PhysioNet 2019 stands out.** Cross-fitted time-only AUROC 0.70 (0.69–0.71) and enrichment 11.5× are far above eICU's, although the median record is almost as long for septic as for non-septic patients (38 vs. 39 hours). Death ends an ICU stay; sepsis onset does not. Yet PhysioNet 2019's septic records stop about 3 hours after onset (90% within 9 hours of the first positive label), which ties record length to the label far more strongly than the natural end of a stay does in eICU. The strength of the shortcut comes from how the records were cut, not from ICU care itself.
4. **The same disease in natural records: a real but much weaker pattern.** With a Sepsis-3-style label (109 of 2,507 stays septic), septic stays in eICU are clearly longer (median 66 vs. 35 hours), as a challenge entry suspected for ICU care in general. Record length therefore does carry some sepsis signal in real ICUs: cross-fitted time-only AUROC 0.63 (0.49–0.67), enrichment 3.3× after 168 hours, verdict *possible*. But it is far weaker than in PhysioNet 2019 (enrichment 3.3× vs. 11.5×), and the tail shows why: septic eICU records continue for a median of 64 hours after the first positive label, PhysioNet 2019's for 9. Longer stays are a clinical effect; records that stop within hours of onset are not.
5. **Suggested horizons differ accordingly:** first 49 hours for PhysioNet 2019, first 53 hours for eICU sepsis and 161 for eICU decompensation, none for PhysioNet 2012.

## Limits

- The eICU demo is small (126 deaths); its intervals are wide, and enrichment at late hours rests on about 100 stays. On such data the check's in-sample AUROC overstates the time signal (see the table); the cross-fitted value is the fairer one.
- The eICU sepsis label is an approximation: the demo's culture table is almost empty, so suspected infection is the first systemic antibiotic order (matched by drug name), and the SOFA score has no respiratory, neurological or vasopressor components. Only 109 stays are septic, many of them from admission (antibiotics started on the first day), so the late-hour estimates rest on few patients.
- The tail measure depends on how a label is defined: for the 24-hour decompensation label the record always ends 23 hours after the first positive hour, because death ends the stay. That is how the task is built, not a shortcut, and it stays below the flag only because the threshold is 12 hours.

## References

- Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting in-hospital mortality of ICU patients: the PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*. 2012;39:245–248.
- Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data*. 2018;5:180178.
- Harutyunyan H, Khachatrian H, Kale DC, Ver Steeg G, Galstyan A. Multitask learning and benchmarking with clinical time series data. *Scientific Data*. 2019;6:96.
