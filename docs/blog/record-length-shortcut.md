# Your sepsis model may be learning when the record ends

*A hidden shortcut in the PhysioNet 2019 sepsis data, how much it inflates scores, and what actually helps a model work in a new hospital.*

**Betül ALTUNYUVA** · December 2026 · [Code](https://github.com/betulaltunyuva/sepsis-ai) · [Live demo](https://sepsisai-demo.streamlit.app) · [Paper draft](https://github.com/betulaltunyuva/sepsis-ai/blob/main/paper/SepsisAI_paper.md)

---

The PhysioNet/Computing in Cardiology Challenge 2019 is one of the most widely used public benchmarks for early sepsis prediction: 40,336 ICU patients from two hospitals, hourly vital signs and lab values, and a label that turns positive six hours before sepsis onset. I trained a LightGBM model on it and got a good score. Then I looked at *why* the model raised its alarms, and most of that score turned out to have little to do with sepsis.

## The model's favourite feature was the clock

On complete records, LightGBM with 194 hand-made features reached a normalized utility of **0.451**, against **0.083** for the SIRS screening rule. (Utility is the challenge's metric: 1 means perfectly timed alarms, 0 means never raising one.)

Then I computed SHAP values for every alarm the model raised. For **40% of the alarms, the single biggest reason was "hours in ICU"**: not lactate, not heart rate, not temperature.

That was surprising, because I had already checked this. Removing all time features from the model cost only 0.033 utility, which looked like proof that the model did not rely on time. The aggregate ablation hid what the per-alarm explanations showed.

## Why "still being here" means "septic" in this dataset

The answer is in how the records end. Every septic patient's record stops **at most 3 hours after sepsis onset**: exactly 3 hours for 64% of them, 2 hours for 27%. That is precisely where the challenge's utility window closes. Non-septic records, meanwhile, run until ICU discharge, and **99.4% of non-septic stays are shorter than 60 hours**.

So the longer a patient is still in the data, the more likely they are septic:

| Still recorded after hour | Septic among them |
|:---:|:---:|
| 24 | 6% |
| 48 | 14% |
| 60 | **82%** |
| 72 | **83%** (1,030 patients) |

![Share of septic patients among those still recorded](../../reports/figures/readme/story_1_shortcut.png)

This is not leakage in the strict sense. A causal model cannot see when a record will end. But "still being in the ICU at hour 70" carries information here that it would not carry in a real ICU, and a model that sees ICU time, measurement counts or anything correlated with them will happily use it.

The organizers' paper describes two truncation rules: records end at ICU discharge, and stays longer than two weeks are cut to two weeks. It does not mention that septic records end shortly after onset. A challenge team noticed in 2019 that septic patients stay longer and read it as a clinical effect of sepsis. A 2026 study drops the ICU-time feature as a leakage precaution. I could not find anyone who explained where the difference comes from or measured what it does to the scores. (My [literature notes](https://github.com/betulaltunyuva/sepsis-ai/blob/main/paper/literature_notes.md) list what I found.)

You can check this yourself in a few lines, with the challenge's `.psv` files merged into one table:

```python
import pandas as pd

g = df.groupby("patient_id")
stays = pd.DataFrame({"hours": g.size(), "septic": g["SepsisLabel"].max() == 1})
for h in [24, 48, 60, 72]:
    still = stays[stays.hours > h]
    print(f"after hour {h}: {still.septic.mean():.0%} septic ({len(still)} patients)")

# how long septic records continue after onset (the label turns 1 six hours before onset)
onset = df[df.SepsisLabel == 1].groupby("patient_id")["ICULOS"].min() + 6
print((g["ICULOS"].max() - onset).dropna().value_counts(normalize=True).sort_index())
```

## How much of the score is the shortcut?

To measure it I left the models alone and changed only the evaluation. Each model was scored on each patient's **first 48 hours**, where non-septic patients are still in the data and the shortcut has little to work with. The threshold was re-tuned on the validation set at the same horizon.

![Utility by evaluated horizon](../../reports/figures/readme/story_2_impact.png)

- **The internal score halves:** LightGBM drops from 0.451 to **0.234**.
- **Even a rule that knows nothing about time is inflated.** SIRS scores 0.008 on the first 48 hours but 0.083 on complete records, because after hour 60 almost any alarm lands on a septic patient. Part of the inflation comes from the evaluation population itself, not from the model.
- **On the unseen hospital, the honest score is close to the clinical rule's.** Trained on hospital A and tested on hospital B, LightGBM scores 0.262 on complete records. On the first 48 hours it scores **0.012**, statistically indistinguishable from SIRS (0.023). Almost all of the 0.262 comes after hour 60. (Over ten training seeds the first-48-hour score is 0.036 ± 0.030, and averaging the ten models gives 0.054: low, but not zero.)

The physiological signal is real, though. Within 12-hour bands of ICU time, where the clock carries no information, LightGBM's AUROC is still **0.79–0.84**, while a score that only knows the hour sits at 0.48–0.56. The model can tell sick from less sick. What is hard is the *timing* the utility metric rewards, especially for patients who become septic soon after admission.

## Even the challenge winner relies on it

A fair objection: maybe this is just a weakness of *my* model. So I tested the method that won the 2019 challenge, "Can I get your signature?" by Morrill and colleagues, which scored 0.433 and 0.434 on the hidden test sets of hospitals A and B. Its code is public on PhysioNet. It needs 2019-era libraries, so I re-implemented its 276 features (path signatures, moments, measurement rates and the raw values) and its LightGBM regressor. As a check, my features fed into the team's own submitted model reproduce their saved alarms for an example patient in 258 of 258 hours.

**In the model the team submitted, the most important feature is "hours in ICU":** 30% of all split gain, nine times the next one. I then retrained the method on my patient splits, so it never saw my test patients, and evaluated it the same way as my models:

| | Complete records | First 48 hours |
|---|:---:|:---:|
| Challenge winner, same hospitals | 0.443 | **0.224** |
| My LightGBM, same hospitals | 0.451 | 0.234 |
| Challenge winner, trained on A, tested on B | 0.312 | **0.085** |
| My LightGBM, trained on A, tested on B | 0.262 | 0.012 |

![The challenge winner by evaluated horizon](../../reports/figures/challenge_winner.png)

Its score halves too, and "hours in ICU" is the main reason for 57% of its alarms. So the shortcut belongs to the benchmark, not to one model, and the challenge's own leaderboard scores include it.

There was also a surprise. On the new hospital's first 48 hours the winning method kept clearly more signal than my models (0.085 vs. 0.012; the difference is +0.070 with a 95% interval of 0.050 to 0.091, and stable across seeds). Its design differs from mine in a few ways: it regresses on the utility gain of each hour instead of classifying, and it adds measurement-rate features and path signatures. I have not tested yet which of these helps. Even so, 0.085 is far below its home-hospital score.

## Removing the shortcut does not fix the new hospital

If the shortcut were why models fail on hospital B, models that *cannot* learn it should transfer better. I trained four LightGBM variants, with and without time features and on complete records or only the first 48 hours, each with three random seeds.

![Shortcut-free training on hospital B](../../reports/figures/readme/story_3_negative.png)

They didn't. On hospital B's first 48 hours all four stay at the clinical-rule level (0.009–0.036 utility, mean of three seeds, against 0.023 for SIRS). Training on the first 48 hours is almost free on the home hospital and makes the model lean less on time, which I would prefer for real use, but it does not solve transfer.

Two single-seed results also looked "significant" with tight bootstrap intervals and then disappeared when I repeated them with other seeds. Bootstrap intervals capture which test patients you happened to draw, not the randomness of training. For gradient-boosted models a few extra seeds are cheap, so there is little excuse to skip them.

This also matches the challenge's own history: the top entries scored around 0.43 on hospitals A and B but **below zero on the hidden third hospital** (the winner: 0.433, 0.434, −0.123).

## What does help: a few thousand local patients

I split hospital B in half. One half was a test set that no adaptation step ever touched; from the other half I drew samples of 250 to 10,000 patients, five times per size.

![Fine-tuning with local data](../../reports/figures/readme/story_4_adaptation.png)

- **Re-tuning only the alarm threshold does nothing** at any sample size. The problem is not where the alarm line sits but how the model ranks hospital B's patients (AUROC 0.709).
- **Fine-tuning works, given enough data.** Adding 100 trees to the hospital-A model with **5,000** local patients (about 190 septic) lifts utility on B's first 48 hours from 0.023 to **0.134 ± 0.007**; with 10,000 it reaches **0.173**, above the same model's score on its own hospital.
- **Starting from hospital A beats starting from scratch** at every sample size.
- **Below ~2,500 patients the result is luck.** Discrimination already improves with 250 patients, but choosing an alarm threshold from ten septic cases is unreliable.

## A checklist for your own model

If you work with this dataset, or any ICU data where record length might depend on the outcome:

1. **Plot the outcome rate among patients still recorded at each hour.** If it climbs steeply, record length is a feature whether you include it or not.
2. **Report a horizon-restricted score** (for example the first 48 hours) next to the complete-record score.
3. **Measure discrimination within bands of ICU time**, and compare it with a score that only knows the hour.
4. **Explain individual alarms, not just the model.** An ablation that "only costs 0.03" can hide a feature that drives 40% of alarms.
5. **Repeat important comparisons with several seeds.** Bootstrap intervals do not cover training randomness. My own headline score, 0.451, turned out to be the highest of ten seeds; the average is 0.439.
6. **Plan for local data.** On these hospitals, a new site needed a few thousand admissions for fine-tuning; a new threshold alone was not enough.
7. **Test a fix in the other direction before you believe it.** Shorter models, chosen without the new hospital, doubled my low score from hospital A to B (0.036 to 0.073, adjusted p < 0.001). From B to A the same rule cut it from 0.043 to 0.006. I had already recommended it, and took that back.

## Limits

This is one dataset with two hospitals, and adaptation was tested on a single new hospital. Labels come from a retrospective application of Sepsis-3. My literature search was targeted, not exhaustive. None of the models are fit for clinical use. The next step is to check the same questions on MIMIC-IV and eICU, where records do not end at sepsis onset.

---

Everything here can be reproduced: the [code](https://github.com/betulaltunyuva/sepsis-ai) runs end to end with fixed seeds and 111 tests, and the [live demo](https://sepsisai-demo.streamlit.app) replays held-out patients hour by hour with the SHAP reasons behind each alarm. The full analysis, with confidence intervals for every number, is in the [paper draft](https://github.com/betulaltunyuva/sepsis-ai/blob/main/paper/SepsisAI_paper.md). Feedback and corrections are welcome as [GitHub issues](https://github.com/betulaltunyuva/sepsis-ai/issues).

*Data: PhysioNet/CinC Challenge 2019 (Reyna et al., Critical Care Medicine 2020), ODbL license.*
