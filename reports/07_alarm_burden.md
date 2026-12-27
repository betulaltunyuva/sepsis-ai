# 7. Alarm Burden

The utility score counts every hour separately and barely penalizes false alarms. In the clinic what matters is **how many patients are caught on time** and **how many times an alarm goes off for nothing**. Metrics:

- `caught_on_time_%`: septic patients with at least one alarm in the ideal window (12 h before sepsis → 3 h after)
- `first_alarm_too_early_%`: septic patients whose first alarm comes more than 12 hours early
- `false_alarm_patients_%`: non-septic patients with at least one alarm
- `new_alarms_per_day`: newly starting alarms per patient-day (the number of alarms a nurse hears)
- `alarm_hours_per_day`: hours spent in alarm per patient-day

## Alarm rules (threshold: by utility on the validation set)

### Internal test

| rule                                           |   utility |   caught_on_time_% |   first_alarm_too_early_% |   false_alarm_patients_% |   new_alarms_per_day |   alarm_hours_per_day |
|:-----------------------------------------------|----------:|-------------------:|--------------------------:|-------------------------:|---------------------:|----------------------:|
| LightGBM · Raw score                           |     0.451 |             82.273 |                    57.5   |                   30.244 |                0.469 |                 3.368 |
| LightGBM · 3-hour average                      |     0.45  |             80.227 |                    56.364 |                   28.07  |                0.331 |                 3.61  |
| LightGBM · 2 hours in a row                    |     0.446 |             80.455 |                    54.773 |                   29.05  |                0.367 |                 3.369 |
| LightGBM · 3 hours in a row                    |     0.438 |             80     |                    54.318 |                   27.5   |                0.318 |                 3.263 |
| LightGBM (no time features) · Raw score        |     0.419 |             88.182 |                    59.773 |                   37.836 |                0.611 |                 4.486 |
| LightGBM (no time features) · 3-hour average   |     0.417 |             84.773 |                    57.273 |                   32.579 |                0.398 |                 4.362 |
| LightGBM (no time features) · 2 hours in a row |     0.416 |             86.818 |                    57.045 |                   35.199 |                0.466 |                 4.292 |
| LightGBM (no time features) · 3 hours in a row |     0.406 |             84.773 |                    55.227 |                   33.114 |                0.398 |                 4.055 |

### A → B

| rule                                           |   utility |   caught_on_time_% |   first_alarm_too_early_% |   false_alarm_patients_% |   new_alarms_per_day |   alarm_hours_per_day |
|:-----------------------------------------------|----------:|-------------------:|--------------------------:|-------------------------:|---------------------:|----------------------:|
| LightGBM · Raw score                           |     0.262 |             69.002 |                    49.037 |                   35.741 |                0.48  |                 2.976 |
| LightGBM · 3-hour average                      |     0.253 |             65.937 |                    47.198 |                   32.363 |                0.333 |                 3.159 |
| LightGBM · 2 hours in a row                    |     0.261 |             65.061 |                    46.322 |                   30.115 |                0.331 |                 2.743 |
| LightGBM · 3 hours in a row                    |     0.255 |             60.333 |                    43.958 |                   25.554 |                0.255 |                 2.487 |
| LightGBM (no time features) · Raw score        |     0.24  |             63.222 |                    44.046 |                   25.156 |                0.385 |                 2.293 |
| LightGBM (no time features) · 3-hour average   |     0.239 |             56.83  |                    38.091 |                   18.602 |                0.219 |                 2.084 |
| LightGBM (no time features) · 2 hours in a row |     0.231 |             60.595 |                    41.944 |                   23.168 |                0.288 |                 2.25  |
| LightGBM (no time features) · 3 hours in a row |     0.224 |             59.545 |                    40.368 |                   23.009 |                0.256 |                 2.277 |

## Operating points: limiting false alarms

The threshold was chosen on the validation set so that "at most 10% / 20% of non-septic patients get a false alarm".

### Internal test

| operating point                                  |   utility |   caught_on_time_% |   first_alarm_too_early_% |   false_alarm_patients_% |   new_alarms_per_day |   alarm_hours_per_day |
|:-------------------------------------------------|----------:|-------------------:|--------------------------:|-------------------------:|---------------------:|----------------------:|
| LightGBM · by utility                            |     0.451 |             82.273 |                    57.5   |                   30.244 |                0.469 |                 3.368 |
| LightGBM · false alarms ≤ 10%                    |     0.321 |             56.364 |                    36.136 |                    9.41  |                0.186 |                 1.206 |
| LightGBM · false alarms ≤ 20%                    |     0.407 |             71.591 |                    48.864 |                   19.194 |                0.324 |                 2.197 |
| LightGBM (no time features) · by utility         |     0.419 |             88.182 |                    59.773 |                   37.836 |                0.611 |                 4.486 |
| LightGBM (no time features) · false alarms ≤ 10% |     0.252 |             51.818 |                    31.818 |                    9.196 |                0.177 |                 0.985 |
| LightGBM (no time features) · false alarms ≤ 20% |     0.344 |             69.773 |                    46.136 |                   19.569 |                0.34  |                 2.053 |

### A → B

| operating point                                  |   utility |   caught_on_time_% |   first_alarm_too_early_% |   false_alarm_patients_% |   new_alarms_per_day |   alarm_hours_per_day |
|:-------------------------------------------------|----------:|-------------------:|--------------------------:|-------------------------:|---------------------:|----------------------:|
| LightGBM · by utility                            |     0.262 |             69.002 |                    49.037 |                   35.741 |                0.48  |                 2.976 |
| LightGBM · false alarms ≤ 10%                    |     0.217 |             39.317 |                    28.021 |                    4.507 |                0.096 |                 1.045 |
| LightGBM · false alarms ≤ 20%                    |     0.244 |             46.585 |                    33.012 |                    9.423 |                0.142 |                 1.36  |
| LightGBM (no time features) · by utility         |     0.24  |             63.222 |                    44.046 |                   25.156 |                0.385 |                 2.293 |
| LightGBM (no time features) · false alarms ≤ 10% |     0.155 |             33.1   |                    22.417 |                    4.407 |                0.086 |                 0.801 |
| LightGBM (no time features) · false alarms ≤ 20% |     0.199 |             43.17  |                    28.371 |                    8.988 |                0.146 |                 1.135 |

![](figures/alarm_tradeoff.png)

## Interpretation

1. **The threshold chosen by utility gives many alarms.** With the full model 30% of non-septic patients get at least one false alarm; 0.5 new alarms go off per patient-day.
2. **The best balance is the "3-hour average" rule.** New alarms (per patient-day) 0.47 → 0.33 (29% fewer), with almost the same utility (0.451 → 0.450). "3 hours in a row" cuts alarms a little more (0.32) but costs more utility (0.438). Smoothing one-hour spikes merges alarms that would otherwise switch on and off.
3. **For more than half of septic patients the first alarm is very early** (57%: more than 12 hours before sepsis). Some of these patients may already be seriously ill, but in the clinic "an alarm 12+ hours early" rarely leads to action. No simple rule fixes this; better timing needs improvements in the model itself. [Report 24](24_early_alarms.md) looks at these alarms in detail.
4. **Thresholds shift again on hospital B.** The threshold chosen on A as "false alarms ≤ 10%" gives 4.5% false alarms on B, but on-time detection falls to 39%. The model without time features gives fewer false alarms on B (25%; full model 36%). In real use the threshold has to be re-tuned in every hospital.
5. **Limiting false alarms to 10%:** septic patients caught on time 82% → 56%, utility 0.321. Which point to pick is a clinical decision: the cost of a missed sepsis against the cost of alarm fatigue.
6. **The model without time features** catches 88% on time and gives 38% false alarms at the threshold chosen by utility. Because its alarm reasons are clinically more meaningful (see 06_explainability.md), the dashboard shows both models.
