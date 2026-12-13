"""Runs the record-length shortcut check on two other open ICU datasets, to see whether the shortcut found in
PhysioNet/CinC 2019 appears elsewhere.

  PhysioNet/CinC 2012 (set A, 4,000 patients): every record is cut at 48 hours by design and the outcome is
      in-hospital death, so record length should reveal little. A real-data negative control.
  eICU Collaborative Research Database demo (2,520 ICU stays, many US hospitals): whole ICU stays, records end at
      discharge or death. Two hourly tasks are built from each stay:
        decompensation  label 1 in the 24 hours before death in the ICU (as in the widely used benchmark task)
        ICU mortality   every hour of a stay that ends in death is labelled 1

The datasets are downloaded from PhysioNet (open access, about 7 MB) into the cache folder and never into the
repository. Only stay lengths and outcomes are used: the check needs no measurements.

Output: reports/17_shortcut_check_external.md, reports/figures/shortcut_check_external.png,
        reports/results/17_shortcut_check_external.json
Run:  python scripts/37_shortcut_check_external.py   (after step 36 for the PhysioNet 2019 column; about 1 minute)
"""

import io
import json
import tarfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import roc_auc_score

from sepsisai.config import CACHE_DIR, DATASET_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED
from sepsisai.shortcut_check import check, figure

RESULTS_DIR = REPORTS_DIR / "results"
EXTERNAL = CACHE_DIR / "external"
FILES = {
    "challenge2012/set-a.tar.gz": "https://physionet.org/files/challenge-2012/1.0.0/set-a.tar.gz",
    "challenge2012/Outcomes-a.txt": "https://physionet.org/files/challenge-2012/1.0.0/Outcomes-a.txt",
    "eicu_demo/patient.csv.gz": "https://physionet.org/files/eicu-crd-demo/2.0.1/patient.csv.gz",
    "eicu_demo/medication.csv.gz": "https://physionet.org/files/eicu-crd-demo/2.0.1/medication.csv.gz",
    "eicu_demo/lab.csv.gz": "https://physionet.org/files/eicu-crd-demo/2.0.1/lab.csv.gz",
    "eicu_demo/vitalAperiodic.csv.gz": "https://physionet.org/files/eicu-crd-demo/2.0.1/vitalAperiodic.csv.gz",
}
DECOMPENSATION_HOURS = 24
BOOTSTRAP = 200
FOLDS = 5


def download() -> None:
    for rel, url in FILES.items():
        path = EXTERNAL / rel
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
        print(f"downloaded {rel} ({len(r.content) / 1e6:.1f} MB)")


def challenge2012() -> pd.DataFrame:
    """One row per patient per hour from the first to the last measured hour (records cover the first 48 h)."""
    outcome = pd.read_csv(EXTERNAL / "challenge2012/Outcomes-a.txt", index_col="RecordID")["In-hospital_death"]
    rows = []
    with tarfile.open(EXTERNAL / "challenge2012/set-a.tar.gz") as tar:
        for m in tar.getmembers():
            if not m.isfile() or not m.name.endswith(".txt"):
                continue
            rec = pd.read_csv(io.BytesIO(tar.extractfile(m).read()))
            rid = int(rec.loc[rec["Parameter"] == "RecordID", "Value"].iloc[0])
            minutes = rec["Time"].str.split(":", expand=True).astype(int) @ np.array([60, 1])
            last_hour = min(int(minutes.max() // 60), 47)
            rows.append(pd.DataFrame({"id": rid, "hour": np.arange(last_hour + 1),
                                      "label": int(outcome.loc[rid])}))
    return pd.concat(rows, ignore_index=True)


def eicu_demo() -> pd.DataFrame:
    """One row per ICU stay per hour, from unit admission to unit discharge, with both labels."""
    p = pd.read_csv(EXTERNAL / "eicu_demo/patient.csv.gz",
                    usecols=["patientunitstayid", "unitdischargeoffset", "unitdischargestatus"])
    p = p[p["unitdischargestatus"].notna() & (p["unitdischargeoffset"] > 0)]
    hours = np.ceil(p["unitdischargeoffset"].to_numpy() / 60).astype(int)
    died = (p["unitdischargestatus"] == "Expired").to_numpy()
    ids = np.repeat(p["patientunitstayid"].to_numpy(), hours)
    hour = np.concatenate([np.arange(h) for h in hours])
    end = np.repeat(p["unitdischargeoffset"].to_numpy() / 60, hours)
    dead = np.repeat(died, hours)
    return pd.DataFrame({"id": ids, "hour": hour,
                         "decompensation": (dead & (end - hour <= DECOMPENSATION_HOURS)).astype(int),
                         "mortality": dead.astype(int)})


def cross_fitted_time_auroc(df: pd.DataFrame, id_col: str, label_col: str, time_col: str, cap: int,
                            n_boot: int = BOOTSTRAP, folds: int = FOLDS, seed: int = SEED) -> dict:
    """Out-of-sample time-only AUROC: each time step's label rate is learned on the other folds of patients and used
    to score the held-out fold. The check's own AUROC is in-sample (an upper bound); on small datasets the noise of
    late, sparsely populated time steps inflates it, which cross-fitting removes. 95% percentile interval over
    patient-level bootstrap resamples (folds are assigned per original patient, so duplicates stay together)."""
    d = df.sort_values([id_col, time_col], kind="stable")
    step = np.minimum(d.groupby(id_col, sort=False).cumcount().to_numpy(), cap)
    y = d[label_col].to_numpy().astype(np.int8)
    codes, uniq = pd.factorize(d[id_col], sort=False)
    starts = np.r_[0, np.flatnonzero(np.diff(codes)) + 1]
    lengths = np.diff(np.r_[starts, len(codes)])
    rng = np.random.default_rng(seed)
    fold_of = rng.integers(0, folds, len(uniq))

    def estimate(pick: np.ndarray) -> float:
        idx = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in pick])
        s, yy, f = step[idx], y[idx], np.repeat(fold_of[pick], lengths[pick])
        total_n = np.bincount(s, minlength=cap + 1)
        total_y = np.bincount(s, weights=yy, minlength=cap + 1)
        score = np.empty(len(s))
        for k in range(folds):
            m = f == k
            n_k = total_n - np.bincount(s[m], minlength=cap + 1)
            y_k = total_y - np.bincount(s[m], weights=yy[m], minlength=cap + 1)
            score[m] = (y_k / np.maximum(n_k, 1))[s[m]]
        return float(roc_auc_score(yy, score))

    point = estimate(np.arange(len(uniq)))
    boot = [estimate(rng.integers(0, len(uniq), len(uniq))) for _ in range(n_boot)]
    return {"auroc": round(point, 4), "ci": (round(float(np.percentile(boot, 2.5)), 4),
                                             round(float(np.percentile(boot, 97.5)), 4))}


ANTIBIOTICS = ("CILLIN", "CEF", "PENEM", "VANCOMYCIN", "MICIN", "MYCIN", "FLOXACIN", "CYCLINE", "METRONIDAZOLE",
               "SULFAMETHOXAZOLE", "BACTRIM", "LINEZOLID", "DAPTOMYCIN", "AZTREONAM", "COLISTIN", "TAZOBACTAM",
               "ZOSYN", "UNASYN", "ROCEPHIN", "FLAGYL", "LEVAQUIN", "CIPRO")
NOT_ANTIBIOTIC = ("ERYTHROMYCIN OPHTH", "OPHTH", "TOPICAL", "OINT", "CREAM", "BACITRACIN", "NEOMYCIN", "MUPIROCIN")


def eicu_sepsis(stays: pd.DataFrame) -> pd.DataFrame:
    """Hourly Sepsis-3-style label for the eICU demo, built the way the PhysioNet 2019 label was: suspected
    infection and an acute rise of at least 2 points in a partial SOFA score within 48 hours before to 24 hours after
    it; onset is the earlier of the two times, and the label is 1 from 6 hours before onset to the end of the stay.
    The demo's culture table is almost empty, so suspected infection is the first systemic antibiotic order. The SOFA
    score uses platelets, bilirubin, creatinine and mean arterial pressure < 70 mmHg, as in the PhysioNet 2019
    features (no PaO2, GCS, urine output or vasopressor doses)."""
    med = pd.read_csv(EXTERNAL / "eicu_demo/medication.csv.gz",
                      usecols=["patientunitstayid", "drugstartoffset", "drugname", "routeadmin", "drugordercancelled"])
    name = med["drugname"].fillna("").str.upper() + " " + med["routeadmin"].fillna("").str.upper()
    is_ab = name.str.contains("|".join(ANTIBIOTICS)) & ~name.str.contains("|".join(NOT_ANTIBIOTIC))
    is_ab &= med["drugordercancelled"].fillna("No").ne("Yes")
    t_inf = med[is_ab].groupby("patientunitstayid")["drugstartoffset"].min() / 60

    lab = pd.read_csv(EXTERNAL / "eicu_demo/lab.csv.gz", usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"])
    lab = lab[lab["labname"].isin(["platelets x 1000", "total bilirubin", "creatinine"])].dropna(subset=["labresult"])
    vit = pd.read_csv(EXTERNAL / "eicu_demo/vitalAperiodic.csv.gz",
                      usecols=["patientunitstayid", "observationoffset", "noninvasivemean"]).dropna()
    obs = pd.concat([
        lab.rename(columns={"labresultoffset": "minute", "labname": "var", "labresult": "value"}),
        vit.rename(columns={"observationoffset": "minute", "noninvasivemean": "value"}).assign(var="map"),
    ])
    obs = obs[obs["patientunitstayid"].isin(stays["id"])]
    obs["hour"] = (obs["minute"] // 60).astype(int).clip(lower=0)
    wide = obs.pivot_table(index=["patientunitstayid", "hour"], columns="var", values="value", aggfunc="last")
    grid = stays.set_index(["id", "hour"]).index
    wide = wide.reindex(grid).groupby(level=0).ffill()

    def pts(x, cuts, up=True):
        return sum(((x > c) if up else (x < c)).astype(int) for c in cuts)
    sofa = (pts(wide["platelets x 1000"], [150, 100, 50, 20], up=False) + pts(wide["total bilirubin"], [1.2, 2, 6, 12])
            + pts(wide["creatinine"], [1.2, 2, 3.5, 5]) + (wide["map"] < 70).astype(int))
    rise = sofa - sofa.groupby(level=0).transform(lambda s: s.rolling(24, min_periods=1).min())
    hours = pd.Series(grid.get_level_values(1), index=grid)
    stay_ids = pd.Series(grid.get_level_values(0), index=grid)
    inf = stay_ids.map(t_inf)
    in_window = (rise >= 2) & (hours >= inf - 48) & (hours <= inf + 24)
    t_sofa = hours[in_window].groupby(level=0).min()
    onset = pd.concat([t_inf.reindex(t_sofa.index), t_sofa], axis=1).min(axis=1)
    label = (hours >= stay_ids.map(onset) - 6).astype(int).to_numpy()
    return stays.assign(sepsis=label)


def main() -> None:
    download()
    c12 = challenge2012()
    eicu = eicu_demo()
    p19 = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hour", LABEL])
    views = {  # name: (data, id, label, short name)
        "PhysioNet 2019 (sepsis)": (p19, "patient_id", LABEL, "PhysioNet 2019: sepsis"),
        "PhysioNet 2012 (in-hospital death, first 48 h)": (c12, "id", "label", "PhysioNet 2012: in-hospital death"),
        "eICU demo (decompensation, 24 h)": (eicu, "id", "decompensation", "eICU demo: decompensation (24 h)"),
        "eICU demo (ICU mortality, every hour)": (eicu, "id", "mortality", "eICU demo: ICU mortality"),
        "eICU demo (sepsis, Sepsis-3-style)": (eicu_sepsis(eicu), "id", "sepsis", "eICU demo: sepsis (Sepsis-3-style)"),
    }
    results, ci = {}, {}
    for k, (d, i, y, short) in views.items():
        r = check(d, i, y, "hour", name=short)
        results[k] = r
        ci[k] = cross_fitted_time_auroc(d, i, y, "hour", cap=int(r.curve["step"].max()))
        print(f"{k}: {r.verdict}, AUROC {r.time_auroc:.3f}, cross-fitted {ci[k]}, enrichment {r.max_enrichment}x")
    (RESULTS_DIR / "17_shortcut_check_external.json").write_text(json.dumps(
        {k: r.summary() | {"time_auroc_cross_fitted": ci[k]} for k, r in results.items()}, indent=1), encoding="utf-8")

    surface = "#fcfcfb"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), facecolor=surface)
    for ax, k in zip(axes.ravel(), ["PhysioNet 2019 (sepsis)", "eICU demo (sepsis, Sepsis-3-style)",
                                    "PhysioNet 2012 (in-hospital death, first 48 h)", "eICU demo (decompensation, 24 h)"]):
        figure(results[k], None, ax=ax)
    fig.tight_layout(w_pad=3.5, h_pad=2.5)
    fig.savefig(FIGURES_DIR / "shortcut_check_external.png", dpi=150, facecolor=surface)
    plt.close(fig)
    report(results, ci)


def report(results: dict, ci: dict) -> None:
    def ci_text(k):
        lo, hi = ci[k]["ci"]
        return f"{ci[k]['auroc']:.2f} ({lo:.2f}–{hi:.2f})"

    rows = {
        "Patients or stays (positive)": lambda r: f"{r.patients:,} ({r.positives:,}, {r.positive_rate:.1f}%)",
        "Verdict (flags)": lambda r: f"**{r.verdict}** ({len(r.flags)}/3)",
        "Time-only AUROC, in-sample (the check's measure)": lambda r: f"{r.time_auroc:.2f}",
        "Time-only AUROC, cross-fitted (95% CI)": None,
        "Largest enrichment among those still recorded": lambda r: f"{r.max_enrichment:.1f}× (hour {r.max_enrichment_step})",
        "Hours recorded after the first positive label (median / 90th pct.)":
            lambda r: f"{r.tail_median:.0f} / {r.tail_p90:.0f}",
        "Median hours recorded (positive / negative)": lambda r: f"{r.stay_positive:.0f} / {r.stay_negative:.0f}",
        "Suggested evaluation horizon":
            lambda r: "none needed" if r.suggested_horizon is None else f"first {r.suggested_horizon} h",
    }
    table = pd.DataFrame({k: [ci_text(k) if f is None else f(r) for f in rows.values()]
                          for k, r in results.items()}, index=list(rows)).to_markdown()
    p19, p12 = results["PhysioNet 2019 (sepsis)"], results["PhysioNet 2012 (in-hospital death, first 48 h)"]
    dec, mort = results["eICU demo (decompensation, 24 h)"], results["eICU demo (ICU mortality, every hour)"]
    sep = results["eICU demo (sepsis, Sepsis-3-style)"]
    k19, k12, kd, km, ks = list(results)
    lines = [
        "# 17. The Shortcut Check on Other ICU Datasets",
        "",
        "## Question",
        "",
        "The record-length check (stage 16) flags PhysioNet/CinC 2019 on all three measures. Is this a property of "
        "ICU data in general, or of how this dataset was prepared? And does the check stay quiet where no shortcut "
        "should exist?",
        "",
        "## Data",
        "",
        "Two open-access PhysioNet datasets, downloaded by the script (about 7 MB; only stay lengths and outcomes "
        "are used, no measurements):",
        "",
        "| Dataset | Records | Task built for the check |",
        "|---|---|---|",
        f"| PhysioNet/CinC 2012, set A [Silva et al. 2012] | {p12.patients:,} ICU patients, each record cut at 48 hours by "
        "design | In-hospital death, the same label on every hour (the challenge's task) |",
        f"| eICU Collaborative Research Database demo [Pollard et al. 2018] | {dec.patients:,} ICU stays from many US "
        "hospitals, whole stays from admission to discharge or death | **Decompensation:** label 1 in the 24 hours "
        "before death in the ICU, a widely used benchmark task [Harutyunyan et al. 2019]; and **ICU mortality** on "
        "every hour |",
        "| *(same eICU stays)* | | **Sepsis, Sepsis-3-style:** the PhysioNet 2019 recipe (suspected infection and a "
        "rise of at least 2 points in a partial SOFA score within 48 h before to 24 h after it; label from 6 h before "
        "onset to the end of the stay), with the first systemic antibiotic order as suspected infection |",
        "",
        "PhysioNet 2012 is a negative control: a fixed record length leaves nothing for record length to reveal. eICU shows what natural "
        "ICU records look like when they end at discharge or death. The check's time-only AUROC is in-sample (each hour "
        "scored with its own label rate), an upper bound that noise inflates on small data; the findings therefore "
        f"use a cross-fitted version ({FOLDS} folds of patients: rates learned on four, scored on the fifth) with a "
        f"95% interval from {BOOTSTRAP} patient-level bootstrap resamples. Where time carries no signal, cross-fitted "
        "values fall slightly below 0.5: a fold with more positives at a given hour leaves fewer for the other folds, "
        "so the learned rates lean the wrong way. Values near or below 0.5 therefore mean no usable signal.",
        "",
        "## Results",
        "",
        "![](figures/shortcut_check_external.png)",
        "",
        table,
        "",
        "## Findings",
        "",
        f"1. **The check stays quiet on the negative control.** On PhysioNet 2012, where every record covers the same "
        f"48 hours, time separates nothing (cross-fitted AUROC {ci_text(k12)}, in-sample {p12.time_auroc:.2f}) and positives are never more than "
        f"{p12.max_enrichment:.2f}× as common among those still recorded: verdict *{p12.verdict}*.",
        f"2. **Natural ICU records show a much weaker pattern.** In eICU, stays that end in death are somewhat longer "
        f"(median {dec.stay_positive:.0f} vs. {dec.stay_negative:.0f} hours). Out of sample, time carries no usable "
        f"signal: cross-fitted AUROC {ci_text(kd)} for decompensation and {ci_text(km)} for ICU mortality "
        f"(in-sample {dec.time_auroc:.2f} and {mort.time_auroc:.2f}); enrichment reaches {dec.max_enrichment:.1f}× only "
        f"after about {dec.max_enrichment_step} hours. No measure passes its threshold.",
        f"3. **PhysioNet 2019 stands out.** Cross-fitted time-only AUROC {ci_text(k19)} and enrichment {p19.max_enrichment:.1f}× are "
        f"far above eICU's, although the median record is almost as long for septic as for non-septic patients "
        f"({p19.stay_positive:.0f} vs. {p19.stay_negative:.0f} hours). Death ends an ICU stay; sepsis onset does not. "
        f"Yet PhysioNet 2019's septic records stop about 3 hours after onset (90% within {p19.tail_p90:.0f} hours of "
        "the first positive label), which ties record length to the label far more strongly than the natural end of a "
        "stay does in eICU. The strength of the shortcut comes from how the records were cut, not from ICU care itself.",
        f"4. **The same disease in natural records: a real but much weaker pattern.** With a Sepsis-3-style label "
        f"({sep.positives} of {sep.patients:,} stays septic), septic stays in eICU are clearly longer (median "
        f"{sep.stay_positive:.0f} vs. {sep.stay_negative:.0f} hours), as a challenge entry suspected for ICU care in "
        f"general. Record length therefore does carry some sepsis signal in real ICUs: cross-fitted time-only AUROC "
        f"{ci_text(ks)}, enrichment {sep.max_enrichment:.1f}× after {sep.max_enrichment_step} hours, verdict "
        f"*{sep.verdict}*. But it is far weaker than in PhysioNet 2019 (enrichment {sep.max_enrichment:.1f}× vs. "
        f"{p19.max_enrichment:.1f}×), and the tail shows why: septic eICU records continue for a median of "
        f"{sep.tail_median:.0f} hours after the first positive label, PhysioNet 2019's for {p19.tail_median:.0f}. "
        "Longer stays are a clinical effect; records that stop within hours of onset are not.",
        f"5. **Suggested horizons differ accordingly:** first {p19.suggested_horizon} hours for PhysioNet 2019, "
        f"first {sep.suggested_horizon} hours for eICU sepsis and {dec.suggested_horizon} for eICU decompensation, "
        "none for PhysioNet 2012.",
        "",
        "## Limits",
        "",
        "- The eICU demo is small (126 deaths); its intervals are wide, and enrichment at late hours rests on about "
        "100 stays. On such data the check's in-sample AUROC overstates the time signal (see the table); the "
        "cross-fitted value is the fairer one.",
        f"- The eICU sepsis label is an approximation: the demo's culture table is almost empty, so suspected "
        f"infection is the first systemic antibiotic order (matched by drug name), and the SOFA score has no "
        f"respiratory, neurological or vasopressor components. Only {sep.positives} stays are septic, many of them "
        "from admission (antibiotics started on the first day), so the late-hour estimates rest on few patients.",
        f"- The tail measure depends on how a label is defined: for the 24-hour decompensation label the record "
        f"always ends {dec.tail_median:.0f} hours after the first positive hour, because death ends the stay. "
        "That is how the task is built, not a shortcut, and it stays below the flag only because the threshold is "
        "12 hours.",
        "",
        "## References",
        "",
        "- Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting in-hospital mortality of ICU patients: the "
        "PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*. 2012;39:245–248.",
        "- Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, "
        "a freely available multi-center database for critical care research. *Scientific Data*. 2018;5:180178.",
        "- Harutyunyan H, Khachatrian H, Kale DC, Ver Steeg G, Galstyan A. Multitask learning and benchmarking with "
        "clinical time series data. *Scientific Data*. 2019;6:96.",
        "",
    ]
    (REPORTS_DIR / "17_shortcut_check_external.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[lines.index("## Findings"):lines.index("## Limits")]))


if __name__ == "__main__":
    main()
