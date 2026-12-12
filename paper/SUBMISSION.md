# Preprint submission kit

Everything needed to post the paper on a preprint server. The PDFs are built from the Markdown sources with
`python paper/build_pdf.py` (Microsoft Edge or Google Chrome prints them; no TeX needed).

| File | Use |
|---|---|
| [`build/SepsisAI_paper.pdf`](build/SepsisAI_paper.pdf) | The manuscript to upload (English, A4, 14 pages, figures embedded) |
| [`build/TRIPOD_AI_checklist.pdf`](build/TRIPOD_AI_checklist.pdf) | Reporting checklist ([source](TRIPOD_AI_checklist.md)): where each TRIPOD+AI item is reported; upload as a supplementary file |
| [`build/SepsisAI_paper.tr.pdf`](build/SepsisAI_paper.tr.pdf) | Turkish version, for sharing (preprint servers take one language) |

## Before uploading

- [ ] **Affiliation and e-mail.** The PDF shows only the author's name. Add an affiliation line in `SepsisAI_paper.md` (below the name) if there is one, and rebuild; the e-mail goes into the submission form.
- [ ] **Funding and competing interests.** Both servers ask for these in the form. If true, state: *"This work received no specific funding."* and *"The author declares no competing interests."*
- [ ] **Read the PDF once more**, especially the numbers in the abstract and the reference list.
- [ ] **Bump the date line** in `build_pdf.py` if the month changes.

## Where to post

**Recommended: medRxiv.** It needs no endorsement, gives a DOI, and reaches the clinical-prediction audience the paper addresses. medRxiv generally does not accept papers already posted on another preprint server, so choose one of the two.

| | medRxiv (health sciences) | arXiv |
|---|---|---|
| Subject area | Health Informatics | cs.LG (Machine Learning); cross-list stat.ML |
| File | PDF | PDF (accepted because it was not produced from TeX) |
| First-time authors | Screened by staff, usually a few days | New submitters in a category may need an endorsement from an established arXiv author |
| Also asks for | Ethics statement, data availability, protocol/registration and patient involvement (all in the paper), funding, competing interests, reporting guideline (TRIPOD+AI checklist above) | Abstract ≤ 1,920 characters (below) |
| License | CC BY 4.0 lets others reuse with attribution | CC BY 4.0 |

Both give a permanent link; medRxiv also gives a DOI. A preprint can later be submitted to a journal; most journals in the field accept that, but check the target journal's policy.

## Short abstract for the submission form (1,741 characters)

Early sepsis prediction models are usually developed and compared on the PhysioNet/Computing in Cardiology Challenge 2019 data, scored with the challenge's utility metric on complete ICU records. We trained clinical rules, logistic regression, LightGBM and causal sequence models on 40,336 patients from two hospitals with patient-level splits, external validation, bootstrap confidence intervals and multiple seeds, and re-implemented the challenge-winning method. On complete records LightGBM reached a utility of 0.451 versus 0.083 for SIRS, but only 0.262 on the unseen hospital. Alarm-level SHAP showed that hours in the ICU drove 40% of alarms. The data explain why: septic records end about three hours after onset, while almost all non-septic stays end within 60 hours, so 83% of patients still recorded at hour 72 are septic. Restricting evaluation to each patient's first 48 hours halved the internal score (0.234) and reduced the external score to the level of the clinical rule (0.012 vs. 0.023), although discrimination at fixed ICU time remained real (AUROC 0.79-0.84). The challenge-winning method relied on the same shortcut, falling from 0.443 to 0.224. Models trained so that they could not use the shortcut did not transfer better; fine-tuning with 5,000-10,000 local patients did (0.134-0.173 on the new hospital's first 48 hours). Local recalibration fixed predicted probabilities but not alarms. A model-free check released with the code flags this kind of record-length leak in other hourly datasets and suggests an evaluation horizon. Complete-record utility on this benchmark overstates performance; horizon-restricted, time-stratified evaluation and planned local adaptation should accompany models developed on it.
