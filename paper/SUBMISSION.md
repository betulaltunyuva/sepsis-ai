# Preprint submission kit

Everything needed to post the paper on a preprint server. The PDFs are built from the Markdown sources with
`python paper/build_pdf.py` (Microsoft Edge or Google Chrome prints them; no TeX needed).

| File | Use |
|---|---|
| [`build/SepsisAI_paper.pdf`](build/SepsisAI_paper.pdf) | The manuscript to upload (English, A4, 19 pages, figures embedded) |
| [`build/TRIPOD_AI_checklist.pdf`](build/TRIPOD_AI_checklist.pdf) | Reporting checklist ([source](TRIPOD_AI_checklist.md)): where each TRIPOD+AI item is reported; upload as a supplementary file |
| [`build/SepsisAI_paper.tr.pdf`](build/SepsisAI_paper.tr.pdf) | Turkish version, for sharing (preprint servers take one language) |

## Before uploading

- [ ] **E-mail and affiliation in the form.** The e-mail goes into the submission form. This is an independent project with no institutional affiliation; if the form requires one, enter "Independent researcher".
- [x] **Funding and competing interests.** Stated in the paper (no specific funding; no competing interests); give the same answers in the form.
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

## Short abstract for the submission form (1,706 characters)

Early sepsis prediction models are often compared on the PhysioNet/Computing in Cardiology Challenge 2019 data by a normalized utility score on complete ICU records. We asked how much of this score reflects recognizing sepsis, and whether models carry over to a new hospital. On 40,336 ICU patients from two hospitals we trained LightGBM, sequence models and logistic regression, retrained the challenge-winning method, and compared them with clinical rules, using patient-level splits, an unseen-hospital test, bootstrap intervals and repeated training seeds. Septic patients' records end about 3 hours after onset, while 99.4% of other stays are shorter than 60 hours, so 83% of patients still recorded at hour 72 are septic. Hours in the ICU was the main reason for 40% of LightGBM's alarms. Its utility fell from 0.451 on complete records to 0.234 on the first 48 hours (means over ten seeds: 0.439 and 0.215); the challenge-winning method also lost half its score. Discrimination at a fixed ICU time remained (AUROC 0.79-0.84). In the unseen hospital, first-48-hour utility was 0.036 over ten seeds, close to the clinical rule SIRS (0.023). Models trained without the shortcut did not transfer better; fine-tuning with 5,000 local patients raised utility from 0.023 to 0.134. Local recalibration corrected the predicted risks but not the alarms. Alarms more than 12 hours before onset appeared to mark sicker patients, not approaching sepsis. A model-free check released with the code flags this kind of shortcut in other hourly datasets. Complete-record utility on this dataset overstates performance; we recommend horizon-restricted evaluation, several training seeds, and planned local fine-tuning.
