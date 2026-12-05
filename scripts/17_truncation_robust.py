"""Measuring the impact of the shortcut: an evaluation that record truncation cannot affect.

The problem (see reports/06_explainability.md): 99.4% of non-septic patients' records are shorter than 60 hours, while
septic patients' records run until ~3 hours after sepsis onset. At late hours "still being recorded" gives sepsis
away; a model could not use this in a real ICU.

Two measurements:
  1) Time horizon: only the first H hours of each patient are evaluated (H = 24, 36, 48, 60, full record).
     The threshold is re-chosen at each horizon on the same horizon of the validation set. At short horizons
     non-septic patients are still recorded too, so the shortcut cannot work.
  2) Hour-stratified AUROC: discrimination is measured between hours in the same hour range, which neutralizes
     "how long has the patient been in the ICU". Reference: a "model" that looks only at the hour (~0.5 expected
     in every stratum).

At the 48-hour horizon the models are compared with a patient-level paired bootstrap.

Output: reports/results/09_truncation.json
        (report and figures: scripts/18_report_truncation.py)
Run:  python scripts/17_truncation_robust.py   (~10 min; includes predictions of the deep models)
"""

import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SPLITS_CSV
from sepsisai.deep import MODELS as DEEP_MODELS
from sepsisai.deep_training import predict
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.sequences import Normalizer, build_inputs, patient_slices
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
HORIZONS = [24, 36, 48, 60, None]          # None = full record
MAIN_HORIZON = 48
HOUR_BINS = [0, 12, 24, 36, 48, 60, 10_000]
MODELS = ["sirs", "lgbm", "lgbm_no_time", "gru", "transformer"]


def horizon_label(h) -> str:
    return "full record" if h is None else f"first {h} h"


def collect_scores(raw, features, inputs, masks_tr, masks) -> dict:
    """Validation and test scores of all models for one setup: {model: {'va': array, 'te': array}}."""
    out = {"sirs": {k: features.loc[m, "sirs"].to_numpy() for k, m in masks.items()}}
    for model in ["lgbm", "lgbm_no_time"]:
        booster = load_lgbm(f"{model}_{masks_tr[0]}")
        cols = booster.feature_name()
        out[model] = {k: booster.predict(features.loc[m, cols]) for k, m in masks.items()}
    norm = Normalizer().fit(inputs[masks_tr[1]])
    pids = raw["patient_id"].to_numpy()
    X = {k: norm.transform(inputs[m]) for k, m in masks.items()}
    slices = {k: patient_slices(pids[m]) for k, m in masks.items()}
    for model in ["gru", "transformer"]:
        net = DEEP_MODELS[model](d_in=X["va"].shape[1])
        net.load_state_dict(torch.load(MODELS_DIR / f"{model}_{masks_tr[0]}.pt"))
        out[model] = {k: predict(net, X[k], slices[k]) for k in masks}
    return out


def evaluate_horizon(va, te, s_va, s_te, horizon, model):
    """Cut at the horizon, choose the threshold on val, measure on test. Returns: utility, AUROC, alarm vector, scorer."""
    mva = np.ones(len(va), bool) if horizon is None else (va["hour"] < horizon).to_numpy()
    mte = np.ones(len(te), bool) if horizon is None else (te["hour"] < horizon).to_numpy()
    v, t = va[mva].reset_index(drop=True), te[mte].reset_index(drop=True)
    thresholds = [1, 2, 3, 4] if model == "sirs" else None
    th, _ = best_threshold(v.assign(s=s_va[mva]), "s", thresholds=thresholds)
    scorer = UtilityScorer(t)
    pred = s_te[mte] >= th
    return scorer(pred), roc_auc_score(t[LABEL], s_te[mte]), pred, scorer


def stratified_auroc(te, scores_te) -> pd.DataFrame:
    rows = []
    bins = pd.cut(te["hour"], HOUR_BINS, right=False)
    for b in bins.cat.categories:
        m = (bins == b).to_numpy()
        y = te.loc[m, LABEL]
        if y.nunique() < 2:
            continue
        row = {"hour_range": f"{int(b.left)}–{int(b.right)}" if b.right < 10_000 else f"{int(b.left)}+",
               "positive_hours_%": 100 * y.mean(), "hour_only": roc_auc_score(y, te.loc[m, "hour"])}
        for model, s in scores_te.items():
            row[model] = roc_auc_score(y, s[m])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    start = time.time()
    raw = pd.read_parquet(DATASET_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    split = raw["patient_id"].map(splits["split"]).to_numpy()
    hosp = raw["hospital"].astype(str).to_numpy()
    lgbm_cols = load_lgbm("lgbm_internal").feature_name()
    features = pd.read_parquet(FEATURES_PARQUET, columns=list(dict.fromkeys(["sirs"] + lgbm_cols)))
    inputs = build_inputs(raw)

    setups = {
        # (model name suffix, train rows the normalization is fitted on), {val, test}
        "internal": (("internal", split == "train"), {"va": split == "val", "te": split == "test"}),
        "external": (("external", (hosp == "A") & (split == "train")),
                     {"va": (hosp == "A") & (split == "val"), "te": hosp == "B"}),
    }

    hz_rows, st_frames, intervals, comparisons, windows = [], [], [], [], []
    for setup, (tr, masks) in setups.items():
        scores = collect_scores(raw, features, inputs, tr, masks)
        va = raw.loc[masks["va"], ["patient_id", "hour", LABEL]].reset_index(drop=True)
        te = raw.loc[masks["te"], ["patient_id", "hour", LABEL]].reset_index(drop=True)
        print(f"{setup}: scores ready ({(time.time() - start) / 60:.1f} min)", flush=True)

        for h in HORIZONS:
            preds, scorer = {}, None
            for model in MODELS:
                u, auc, pred, scorer = evaluate_horizon(va, te, scores[model]["va"], scores[model]["te"], h, model)
                hz_rows.append({"setup": setup, "horizon": horizon_label(h), "model": model,
                                "utility": u, "auroc": auc})
                preds[model] = pred
            t = te if h is None else te[te["hour"] < h]
            per = t.groupby("patient_id")[LABEL].max()
            windows.append({"setup": setup, "horizon": horizon_label(h), "patients": len(per),
                            "septic_patients_%": 100 * per.mean(), "positive_hours_%": 100 * t[LABEL].mean()})
            if h == MAIN_HORIZON:
                boot = bootstrap_utility(scorer, preds)
                summ = summarize(boot, {m: scorer(p) for m, p in preds.items()})
                intervals += [{"setup": setup, "model": m, **r} for m, r in summ.to_dict("index").items()]
                comparisons += [{"setup": setup, "a": a, "b": b, **compare(boot, a, b)}
                                for a, b in [("lgbm", "lgbm_no_time"), ("lgbm", "transformer"),
                                             ("transformer", "lgbm_no_time"), ("lgbm", "sirs")]]
            print(f"  {horizon_label(h):10s} "
                  + "  ".join(f"{r['model']}={r['utility']:.3f}" for r in hz_rows[-len(MODELS):]), flush=True)

        st = stratified_auroc(te, {m: scores[m]["te"] for m in MODELS})
        st_frames.append(st.assign(setup=setup))

    hz = pd.DataFrame(hz_rows)
    st = pd.concat(st_frames, ignore_index=True)
    out = {"horizons": hz_rows, "windows": windows, "stratified_auroc": st.to_dict("records"),
           "intervals_h48": intervals, "comparisons_h48": comparisons}
    (RESULTS_DIR / "09_truncation.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Done ({(time.time() - start) / 60:.1f} min): {RESULTS_DIR / '09_truncation.json'}")


if __name__ == "__main__":
    main()
