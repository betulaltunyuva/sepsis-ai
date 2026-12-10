# Literature check: is the record-length shortcut known?

*December 2026. A targeted search, not a systematic review: web searches on the PhysioNet/CinC 2019 data, ICULOS, length of stay, leakage, evaluation strategy and cross-site transfer, followed by reading the most relevant sources. The official challenge manuscript and four challenge entries were read in full text. Google Scholar, Scopus and the full CinC 2019 proceedings were not searched exhaustively.*

## Verdict

| Claim in the paper | Prior work found | Status |
|---|---|---|
| Septic and non-septic patients differ strongly in ICU length of stay | Singh et al. 2019 [S1] report it (non-septic mostly < 60 h, mean ≈ 37 h; septic mean ≈ 60 h) and attribute it to clinical complications | **Known observation.** Cite it. |
| "Hours in ICU" (ICULOS) is a problematic feature on this dataset | Jin & Lee 2026 [S2] remove ICULOS "to mitigate temporal leakage" without describing a mechanism | **Partly known.** Cite it. |
| *Why*: septic records end at most ~3 h after t<sub>sepsis</sub>, where the utility window closes, while non-septic records run to discharge | Not described in the organizers' manuscript [S3] or their later analysis [S4], which document truncation only at ICU discharge and at two weeks. Not found anywhere else. | **Apparently new.** State it as "not documented", not "first to find". |
| *How much*: horizon-restricted utility halves the internal score, a time-blind rule (SIRS) is inflated too, and the external score falls to the clinical-rule level | Not found. General principles exist: outcome-dependent time indexing inflates performance [S5]; length-of-stay mismatch biases evaluation [S6] | **Apparently new for this benchmark.** Cite the principles. |
| Models fail on an unseen hospital | The challenge's top entries scored −0.04 to −0.16 utility on hidden hospital C vs ~0.40–0.43 on A and B [S4]; external AUROC drops across sites in multi-national data [S7] | **Known.** Our A → B result is consistent; cite both. |
| Fine-tuning with target-hospital data restores performance | Moor et al. 2023 [S7]: fine-tuning on 10% of the target site raised external AUROC from 0.761 to 0.807. Ding et al. 2023 [S8] compare fine-tuning and collaborative learning with PhysioNet 2019 as one "hospital" | **Known in principle.** New here: the sample-size curve (250–10,000 patients) on the A → B split, scored with utility on the first 48 hours, and the finding that re-tuning only the threshold does nothing. |
| Calibration, subgroups, per-unit thresholds | No PhysioNet 2019 study found that combines them | Not checked in depth; no novelty claim made. |

**Positioning for the paper.** Present the shortcut as an artifact of how the public records end, explain the mechanism and quantify its effect. Say that the length-of-stay difference itself was noted before [S1], and that recent work drops ICULOS for leakage reasons [S2] without measuring the effect. Do not claim to be the first to notice that ICULOS matters.

## Sources

**[S1]** Singh J, Oshiro K, Krishnan R, Sato M, Ohkuma T, Kato N. Utilizing Informative Missingness for Early Prediction of Sepsis. *Computing in Cardiology* 2019;46. doi:10.22489/CinC.2019.280
A challenge entry (CTL-Team, 5th place). In its data analysis it notes a significant difference in ICULOS between septic and non-septic patients, and suggests sepsis-related complications as the reason. It does not link the difference to record truncation or the utility window.

**[S2]** Jin H, Lee H. Leakage-Aware Federated Learning for ICU Sepsis Early Warning: Fixed Alert-Rate Evaluation on PhysioNet/CinC 2019 and MIMIC-IV. *Applied Sciences* 2026;16(6):2735. doi:10.3390/app16062735
Removes ICULOS from the PhysioNet 2019 features "to mitigate temporal leakage" and evaluates cross-hospital transfer (A ↔ B) with AUROC/AUPRC at fixed horizons. It gives no mechanism or measured effect, and does no local fine-tuning.

**[S3]** Reyna MA, Josef CS, Jeter R, et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine* 2020;48(2):210–217.
The data description lists two truncation rules: records end at ICU discharge, and stays over two weeks are cut to two weeks. It also excludes patients with fewer than 8 hours of data or with t<sub>sepsis</sub> within 4 hours of admission. It does not say that septic records end shortly after onset.

**[S4]** Reyna MA, Clifford GD. Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. arXiv:2012.11013, 2020.
Repeats the same truncation rules. Top entries scored 0.40–0.43 on test sets A and B but between −0.04 and −0.16 on hidden hospital C (winner: 0.433 / 0.434 / −0.123). The authors note that most methods did noticeably better on A and B than on C.

**[S5]** Sherman E, Gurm H, Balis U, Owens S, Wiens J. Leveraging Clinical Time-Series Data for Prediction: A Cautionary Tale. *AMIA Annu Symp Proc* 2017;2017:1571–1580.
Choosing the prediction time relative to the outcome can give unrealistic performance; evaluation should use an outcome-independent reference point such as admission.

**[S6]** Do DK, Rockenschaub P, Boie SD, Kumpf O, Volk HD, Balzer F, von Dincklage F, Lichtner G. The Impact of Evaluation Strategy on Sepsis Prediction Model Performance Metrics in Intensive Care Data: Retrospective Cohort Study. *J Med Internet Res* 2026;28:e72083. doi:10.2196/72083
The same model gives very different AUROC under continuous, fixed-horizon and peak-score evaluation (MIMIC-IV, external BerlinICU). Fixed-horizon and peak-score evaluation can be skewed when case and control lengths of stay are not matched. It mentions the PhysioNet 2019 utility score only as an example of a time-weighted metric.

**[S7]** Moor M, Bennett N, Plečko D, Horn M, Rieck B, Meinshausen N, Bühlmann P, Borgwardt K. Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine* 2023;62:102124. doi:10.1016/j.eclinm.2023.102124
Four ICU databases (MIMIC-III, eICU, HiRID, AUMC): internal AUROC 0.846, external 0.761, and 0.807 after fine-tuning on 10% of the target site. Does not use the PhysioNet 2019 data.

**[S8]** Ding R, Rong F, Han X, Wang L. Cross-center Early Sepsis Recognition by Medical Knowledge Guided Collaborative Learning for Data-scarce Hospitals. *Proceedings of the ACM Web Conference (WWW '23)*, 2023. doi:10.1145/3543507.3583989
Treats MIMIC-III and the PhysioNet 2019 data as two hospitals with 1–10% of each hospital's patients. Collaborative learning and fine-tuning beat local models on the data-scarce side. Uses AUROC/AUPRC, not utility.

**[S9]** Moor M, Rieck B, Horn M, Jutzeler CR, Borgwardt K. Early Prediction of Sepsis in the ICU Using Machine Learning: A Systematic Review. *Front Med* 2021;8:607952.
22 studies with very heterogeneous sepsis definitions, prediction windows and evaluation setups; only 2 shared code and data.

**Read but not used:** a medRxiv preprint on falsification tests for care-intensity shortcuts in sepsis models (2026, MIMIC/eICU, not peer-reviewed), and Fu et al., CinC 2019 (doi:10.22489/CinC.2019.317), which reports stay lengths without comparing septic and non-septic patients.

## Still worth doing before submission

- A Google Scholar search for papers citing the challenge paper [S3] together with "ICULOS", "length of stay" or "truncat*". It has more than a thousand citations, so a short targeted pass is enough.
- Skim the remaining CinC 2019 entries for any remark on septic records ending after onset.
- Check every reference against the original, as the paper's note already says.
