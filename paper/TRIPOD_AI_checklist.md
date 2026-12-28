# TRIPOD+AI checklist

Where each item of the TRIPOD+AI reporting guideline for prediction model studies (Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378) is reported in "Record-Length Shortcuts and Hospital Shift in Early Sepsis Prediction". The study both develops models (D) and evaluates them, internally and in an unseen hospital (E). Section numbers refer to the manuscript; "A" marks its appendix.

| Item | Topic | Reported in | Notes |
|:---:|---|---|---|
| 1 | Title | Title | Models for early sepsis prediction in ICU patients, development and re-evaluation |
| 2 | Abstract | Abstract | Structured: background, methods, results, conclusions (see the abstract items below) |
| 3a | Healthcare context, rationale, existing models | 1, 1.1 | Existing challenge entries and evaluation studies [15–22] |
| 3b | Target population, intended purpose and users | 1, 2.1, 4 (Limitations) | Adult ICU patients; early warning for clinicians; stated as research only, not for clinical decisions |
| 3c | Known health inequalities | 3.6, A.2, 4 (Limitations) | Age, sex and ICU type analysed; the data contain no ethnicity or socioeconomic fields |
| 4 | Objectives, development and/or validation | 1 (contributions) | Both |
| 5a | Data sources and representativeness | 2.1, Table 1 | Routine ICU data from two US hospital systems, public challenge data |
| 5b | Dates of data collection | 2.1 | Not available: records carry no calendar dates |
| 6a | Setting, number and location of centres | 2.1 | ICUs of two hospital systems (A, B) |
| 6b | Eligibility criteria | 2.1 | All patients of the public training data; no exclusions |
| 6c | Treatments | 2.1 | Not recorded in the data |
| 7 | Data pre-processing and quality checks | 2.1, 2.3 | Carry-forward, measurement-history features, standardization for sequence models; tests check that no future or other-patient data are used |
| 8a | Outcome, time horizon, how assessed | 2.1, 2.2 | Sepsis-3 label from the challenge, positive from 6 h before onset; utility window 12 h before to 3 h after onset |
| 8b | Qualifications of outcome assessors | 2.1 | Not applicable: the label was derived algorithmically by the organizers |
| 8c | Blinding of outcome assessment | 2.1 | Not applicable, for the same reason |
| 9a | Choice of initial predictors | 2.1, 2.3 | All 40 available variables; 194 derived features |
| 9b | Definition and timing of predictors | 2.3 | Features use only data available up to each hour; feature code in `src/sepsisai/features.py` |
| 9c | Qualifications of predictor assessors | n/a | Not applicable: routinely recorded measurements |
| 10 | Sample size | 2.2 | All available patients; no calculation in advance; smallest test set has 269 septic patients; bootstrap intervals reported |
| 11 | Missing data | 2.1 (Table 1), 2.3 | Missingness by hospital in Table 1; no imputation for LightGBM, mean value plus masks for sequence models |
| 12a | Use of data, partitioning | 2.2 | Patient-level 70/15/15 splits; hospital A only for external validation; hospital-B adaptation pool and test set (2.4) |
| 12b | Handling of predictors | 2.3 | No transformation for trees; standardization for sequence models |
| 12c | Model type, building steps, hyperparameters, internal validation | 2.3, 2.4, 3.9, A.5 | Hyperparameters fixed in advance, checked afterwards with a bounded search of 16 settings that did not change the conclusions; early stopping on validation data; challenge winner with its submitted parameters |
| 12d | Heterogeneity across clusters | 2.2, 3.1–3.5 | Hospitals analysed separately (internal, A → A, A → B) |
| 12e | Performance measures and model comparison | 2.2, 2.4, 3.9, A.6 | Utility, AUROC, AUPRC, calibration, alarm burden; paired bootstrap; Holm's correction for multiple comparisons |
| 12f | Model updating | 2.4 | Threshold re-tuning, fine-tuning, local models, Platt and isotonic recalibration |
| 12g | How predictions were calculated | Code and data availability | Scripts and code in the repository |
| 13 | Class imbalance | 2.3 | None for LightGBM; septic hours weighted 5× for sequence models |
| 14 | Fairness | 2.4, 3.6, A.2 | Subgroup analysis; per-unit alarm thresholds with equal false-alarm rates |
| 15 | Model output and thresholds | 2.2, 2.3 | Hourly risk score; alarm threshold chosen on validation data to maximize utility |
| 16 | Differences between development and evaluation data | 2.1, 3.6, 4 | Patient mix, ICU types, measurement practice (EtCO2 absent in hospital A, unit fields missing) |
| 17 | Ethical approval | Ethics statement | Public, de-identified data; no approval required |
| 18a | Funding | Funding and competing interests | Independent personal project; no specific funding |
| 18b | Conflicts of interest | Funding and competing interests | None |
| 18c | Protocol | Protocol, registration and patient involvement | No protocol prepared in advance; decisions, and the plans of four later analyses, recorded in the repository |
| 18d | Registration | Protocol, registration and patient involvement | Not registered |
| 18e | Data sharing | Code and data availability | PhysioNet, ODbL |
| 18f | Code sharing | Code and data availability | Public repository, MIT license |
| 19 | Patient and public involvement | Protocol, registration and patient involvement | None |
| 20a | Flow of participants | 2.2 | Patients and septic patients in every split |
| 20b | Characteristics by data source | Table 1 | Age, sex, ICU type, record length, outcome, missingness by hospital |
| 20c | Development vs. evaluation distributions | Table 1 | Hospital A (development) vs. hospital B (evaluation) |
| 21 | Participants and events in each analysis | 2.2, 2.4, Table 5 | Including the hospital-B adaptation samples |
| 22 | Full model specification | Code and data availability | Code and training scripts regenerate every model; trained model files are not distributed |
| 23a | Performance with confidence intervals, subgroups | 3.1–3.9, A.2, Tables 2–6 | |
| 23b | Heterogeneity across clusters | 3.1, 3.3, 3.5, A.9 | Internal vs. A → A vs. A → B |
| 24 | Model updating results | 3.5, 3.6 | |
| 25 | Interpretation, including fairness | 4 | |
| 26 | Limitations | 4 (Limitations) | |
| 27a | Poor-quality or unavailable inputs at implementation | 2.3 | Missing inputs are handled by design (carry-forward, native missing values) |
| 27b | User interaction and expertise | 3b above, 4 | Research prototype; no clinical use intended |
| 27c | Next steps for applicability and generalisability | 4, 5 | Horizon-restricted evaluation, local adaptation, other datasets |

## TRIPOD+AI for Abstracts

| Item | Topic | Covered |
|:---:|---|---|
| 1 | Title | Yes |
| 2 | Background | Yes |
| 3 | Objectives | Yes |
| 4 | Data sources | Yes |
| 5 | Eligibility and setting | Yes (40,336 ICU patients, two hospitals) |
| 6 | Outcome and time horizon | Partly (sepsis; the 6-hour label offset is in the main text) |
| 7 | Model type, building steps, internal validation | Yes |
| 8 | Performance measures | Yes |
| 9 | Participants and outcome events | Partly (patients; septic counts in Table 1) |
| 10 | Predictors in the final model | Yes (194 hourly features) |
| 11 | Performance with confidence intervals | Yes |
| 12 | Interpretation | Yes |
| 13 | Registration | Not registered |
