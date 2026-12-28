<div align="center">

<img src="assets/banner.svg" alt="SepsisAI: predicting sepsis in the ICU hours before diagnosis" width="100%">

<br>
<br>

[![Live demo](https://img.shields.io/badge/live%20demo-open%20the%20dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://sepsisai-demo.streamlit.app)
[![Tests](https://img.shields.io/github/actions/workflow/status/betulaltunyuva/sepsis-ai/tests.yml?branch=main&style=for-the-badge&label=tests&logo=githubactions&logoColor=white)](https://github.com/betulaltunyuva/sepsis-ai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
[![License](https://img.shields.io/badge/license-MIT-1baf7a?style=for-the-badge)](LICENSE)

## Half of a good sepsis score can come from how long the record is

**[🔍 The finding](#-the-finding)** · **[✅ Check your data](#-check-your-own-data)** · **[💡 What else we learned](#-what-else-we-learned)** · **[🩺 Demo](#-demo)** · **[📄 Paper](#-paper-and-documents)** · **[📚 Full details](DETAILS.md)**

</div>

Models that predict **sepsis**, a life-threatening reaction to infection, are often compared on one public dataset: the PhysioNet 2019 challenge, with 40,336 intensive-care patients from two hospitals. In that dataset, most patients still in the records after three days have sepsis. A model can score well by noticing the clock instead of the patient.

SepsisAI found this by asking its own model why it raised each alarm, then measured what it costs.

<table align="center">
<tr>
<td align="center" width="33%"><h2>83%</h2>of patients still recorded at hour 72 are septic</td>
<td align="center" width="33%"><h2>0.439 → 0.215</h2>our model's score when only the first 48 hours count</td>
<td align="center" width="33%"><h2>0.443 → 0.224</h2>the same test for the method that won the challenge</td>
</tr>
</table>

<sub>Scores are the challenge's normalized utility: 1 means perfectly timed alarms, 0 means never raising one. They are averages over repeated training runs: ten for our model, three for the winning method.</sub>

> [!WARNING]
> This is an educational and research project. It must not be used for clinical decision-making.

---

## 🔍 The finding

<table>
  <tr>
    <td width="50%"><img src="reports/figures/readme/story_1_shortcut.png" width="410" alt="Share of septic patients among those still recorded, by ICU hour"></td>
    <td width="50%"><img src="reports/figures/readme/story_2_impact.png" width="410" alt="Utility by evaluated time horizon"></td>
  </tr>
  <tr>
    <td align="center"><b>The shortcut</b><br><sub>The longer a patient stays in the records,<br>the more likely the patient is septic.</sub></td>
    <td align="center"><b>Its cost</b><br><sub>Scoring only the first 48 hours, where the shortcut<br>cannot act, halves the score.<br>(One training run, our main model.)</sub></td>
  </tr>
</table>

- **Why it happens.** Septic patients' records end about 3 hours after sepsis onset, and almost all other stays end within 60 hours. Few patients are left after that, and most of them are septic.
- **The model used it.** "Hours in the ICU" was the main reason for **40%** of its alarms. Removing time features lowered the score by only 0.03, so a standard ablation would have made it look minor.
- **It is not only our model.** We rebuilt the winning method from its public code. It also ranks hours in the ICU first and loses half its score.
- **It comes from how this dataset was prepared.** The same check finds nothing in PhysioNet 2012 and only a much weaker pattern in eICU.
- **The medical signal is real.** Among patients at the same ICU hour, the model still separates septic from non-septic patients well (AUROC 0.79–0.84).

**If you use this dataset,** report the score on the first 48 hours next to the full-record score.

---

## ✅ Check your own data

One command looks for this shortcut in any hourly dataset, without training a model. It needs one row per patient per time step, with a 0/1 label:

```bash
git clone https://github.com/betulaltunyuva/sepsis-ai.git
cd sepsis-ai
pip install -e ".[check]"
python -m sepsisai.shortcut_check records.parquet --id patient_id --time hour --label SepsisLabel
```

It reports whether a shortcut is likely and suggests how many hours to score. Add `--out folder/` to save the report and figure. [Example report](reports/16_shortcut_check.md)

---

## 💡 What else we learned

| Question | Answer | Report |
|---|---|:---:|
| Does the model beat the clinical rule? | Yes, in the hospitals it was trained on: **0.215 ± 0.012** over ten training runs vs. 0.008 for SIRS on the first 48 hours | [9](reports/09_shortcut_impact.md), [21](reports/21_seed_ensemble.md) |
| Does it work in a new hospital? | Poorly: **0.036 ± 0.030** on the first 48 hours from hospital A to B, close to SIRS (0.023), and 0.043 ± 0.015 from B to A (ten training runs each) | [9](reports/09_shortcut_impact.md), [23](reports/23_reverse_direction.md) |
| Does removing the shortcut fix that? | No. Four variants stayed at the level of the clinical rule | [10](reports/10_shortcut_free_training.md) |
| What does fix it? | Fine-tuning with about **5,000 local patients** (0.023 → 0.134). A new alarm threshold alone does nothing | [11](reports/11_hospital_adaptation.md) |
| And with no local data? | We found no reliable fix. Training shorter helped from A to B (0.036 → 0.073) but **hurt** from B to A (0.043 → 0.006) | [22](reports/22_shorter_models.md), [23](reports/23_reverse_direction.md) |
| Does an alarm mean sepsis is near? | Not really. It marks **sicker patients**: in the first 48 hours, patients who will develop sepsis are in alarm 3.5 times as often as others at the same hour, but no more often 12–24 hours before onset than two days before. The records hold only a weak timing signal (AUROC 0.60, chance = 0.50) | [24](reports/24_early_alarms.md), [25](reports/25_timing_signal.md) |

The other findings, on calibration, patient groups, alarm burden, tuning and statistical checks, are in [DETAILS.md](DETAILS.md#-highlights) with their confidence intervals.

---

## 🩺 Demo

<div align="center">

<img src="assets/demo.gif" alt="Animated replay of a held-out ICU patient: the risk score crosses the alarm threshold six hours before clinical sepsis" width="760">

<sub>A held-out test patient replayed hour by hour. The risk crosses the alarm threshold <b>6 hours before clinical sepsis</b> (red line);<br>the card on the right shows the reasons behind it.</sub>

</div>

**In the browser:** open the [live demo](https://sepsisai-demo.streamlit.app). It is written in plain language; no medical or technical background is needed. If it has been idle, it takes about a minute to wake up.

**On your computer,** in the cloned folder (uses the 0.5 MB sample in [`demo/`](demo/), no dataset needed):

```bash
pip install -r app/requirements.txt
streamlit run app/panel.py
```

**Reproduce everything:** one command, `python -m sepsisai.pipeline`, runs the 45 steps with fixed seeds on a regular laptop without a GPU. Setup and the 120 tests are described in [DETAILS.md](DETAILS.md#-getting-started).

---

## 📄 Paper and documents

| | Document | |
|:---:|---|---|
| 📝 | **Paper:** *Record-Length Shortcuts and Hospital Shift in Early Sepsis Prediction* | [PDF](paper/build/SepsisAI_paper.pdf) · [Markdown](paper/SepsisAI_paper.md) · [Türkçe PDF](paper/build/SepsisAI_paper.tr.pdf) |
| ✅ | **TRIPOD+AI checklist** for the paper | [PDF](paper/build/TRIPOD_AI_checklist.pdf) · [Markdown](paper/TRIPOD_AI_checklist.md) |
| 📚 | **Full details:** all findings, results, stages, dashboard, pipeline, project structure, roadmap | [DETAILS.md](DETAILS.md) |
| 📄 | **25 reports**, each generated by its script from the saved results | [reports/](reports/) · [list](DETAILS.md#-reports) |
| 🪪 | **Model card:** intended use, data, performance, limitations | [MODEL_CARD.md](MODEL_CARD.md) |
| 📓 | **Project log:** every decision in the order it was made | [PROJECT_LOG.md](PROJECT_LOG.md) |

---

## ⚠️ Limitations

- **Two hospitals only.** Fine-tuning was tested on hospital B alone, and a result that holds in one direction can fail in the other.
- **A lucky main model.** The figures, the demo and most reports use one model. Its training seed was fixed in advance, but it gave the highest score of ten seeds: 0.451 → 0.234 on the first 48 hours, against an average of 0.439 → 0.215. Do not read single-run differences of a few hundredths as real.
- **Early alarms.** 57% of septic patients get their first alarm more than 12 hours before onset.
- **Labels and patient groups.** `SepsisLabel` applies the Sepsis-3 criteria in retrospect, not at the bedside. Only age, sex and ICU type could be checked for fairness.
- **Not tested in a live ICU.**

---

## 📚 Data and citation

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): 40,336 de-identified ICU patients from two hospitals, 40 hourly variables (8 vital signs, 26 laboratory values, 6 demographic/admission fields). The data is licensed under the **Open Data Commons Open Database License (ODbL)** and is not included in this repository; step 1 downloads it from PhysioNet.

> Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*, 48(2), 210–217.

To cite this project, use GitHub's **Cite this repository** button (generated from [`CITATION.cff`](CITATION.cff)), and please cite the challenge paper above as well.

---

## ⚖️ License

The source code is released under the [MIT License](LICENSE). The PhysioNet data is not part of this repository and keeps its own ODbL license; files derived from it (patient splits, result files, figures and the demo animation) are shared under ODbL with attribution to the challenge.

---

## 👩‍💻 Developer

**Betül ALTUNYUVA**

---

<div align="center">
<sub>🩺 SepsisAI is an educational and research project built on public, de-identified data. It is not a medical device and must not be used for clinical decisions.</sub>
</div>
