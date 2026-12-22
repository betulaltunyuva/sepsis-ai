"""Does the challenge's winning method also lean on record length?

The winning entry of the PhysioNet/CinC 2019 Challenge ("Can I get your signature?", Morrill et al.; utility 0.433 and
0.434 on the hidden test sets of hospitals A and B, -0.123 on the unseen hospital C) is re-implemented in
src/sepsisai/challenge_winner.py from the team's public code and retrained on our patient splits, so it never sees our
test patients. It is then evaluated exactly like our models (scripts 17 and 19): the first H hours of each patient,
with the threshold chosen on the same horizon of the validation set.

Steps
  1) The submitted model (from the team's archive on PhysioNet): the trained LightGBM model is read as text from the
     archive (nothing is unpickled). Fidelity check: our features + their model reproduce their saved alarms for
     patient p000009. Feature importance of the submitted model.
  2) Retraining on our splits with their features, target (per-hour utility gain), model parameters and 1000 trees;
     3 seeds; setups internal (train -> test) and external (A/train -> A/test and B).
  3) Evaluation at 24/36/48/60 h and on full records; hour-stratified AUROC; paired bootstrap at 48 h and on full
     records against SIRS and our LightGBM (seed 42).
  4) SHAP: how often "hours in ICU" (ICULOS) is the largest reason for an alarm of the retrained winner.

Output: reports/results/15_challenge_winner.json
        (report and figure: scripts/34_report_challenge_winner.py)
Run:  python scripts/33_challenge_winner.py   (~40 min; downloads 13 MB on the first run)
"""

import hashlib
import io
import json
import struct
import time
import urllib.request
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai import challenge_winner as cw
from sepsisai.config import (
    CACHE_DIR,
    DATASET_PARQUET,
    FEATURES_PARQUET,
    LABEL,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    SPLITS_CSV,
)
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
WINNER_FEATURES = PROCESSED_DIR / "winner_features.parquet"
ARCHIVE_URL = "https://physionet.org/files/challenge-2019/1.0.0/sources/CanIgetyoursignature.zip"
# SHA-256 of the archive as first downloaded; the model it holds reproduced all 258 of the team's saved hourly
# outputs. PhysioNet's checksum list does not cover the sources, so the pin guards later downloads and the cache.
ARCHIVE_SHA256 = "30b571d6bfd6b3f76bd31af649c4edce372d918389160d25ef65729014df5be1"
SUBMISSION = "CanIgetyoursignature/physionet_submission_6/"
SEEDS = [SEED, 7, 123]
HORIZONS = [24, 36, 48, 60, None]
COMPARE_AT = [48, None]
HOUR_BINS = [0, 12, 24, 36, 48, 60, 10_000]
SHAP_ALARMS = 20_000


def horizon_label(h) -> str:
    return "full record" if h is None else f"first {h} h"


def within(df: pd.DataFrame, h) -> np.ndarray:
    return np.ones(len(df), bool) if h is None else (df["hour"] < h).to_numpy()


def submitted_model() -> dict:
    """Reads the submitted model from the team's archive and checks our features against their saved output."""
    path = CACHE_DIR / "CanIgetyoursignature.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(ARCHIVE_URL, part)
        part.replace(path)
    # Check before reading: the model file is parsed by LightGBM's C++ code, which does not validate every field
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise RuntimeError(f"{path} has SHA-256 {digest}, expected {ARCHIVE_SHA256}; delete it and download again")
    with zipfile.ZipFile(path) as z:
        blob = z.read(SUBMISSION + "models/submissions/submission_6_files/clf.pickle")
        threshold_bytes = z.read(SUBMISSION + "models/submissions/submission_6_files/threshold.pickle")
        patient = pd.read_csv(io.BytesIO(z.read(SUBMISSION + "inputs/p000009.psv")), sep="|")
        saved = pd.read_csv(io.BytesIO(z.read(SUBMISSION + "outputs/p000009.psv")), sep="|")
    # The model is stored inside the pickle as LightGBM's own text format; read that text, do not unpickle
    a = blob.index(b"tree\nversion=")
    b = blob.index(b"end of parameters", a) + len(b"end of parameters\n")
    booster = lgb.Booster(model_str=blob[a:b].decode("ascii"))
    threshold = struct.unpack(">d", threshold_bytes[-9:-1])[0]       # a pickled float: 'G' + 8 bytes + '.'

    patient.insert(0, "hour", range(len(patient)))
    patient.insert(0, "patient_id", "p000009")
    ours = booster.predict(cw.build_features(patient).to_numpy()) > threshold
    theirs = saved["PredictedLabel"].to_numpy().astype(bool)

    gain = pd.Series(booster.feature_importance("gain"), index=cw.feature_names()).sort_values(ascending=False)
    share = gain / gain.sum()
    return {"trees": booster.num_trees(), "features": booster.num_feature(), "threshold": threshold,
            "fidelity_hours": len(theirs), "fidelity_agreement": float((ours == theirs).mean()),
            "fidelity_alarms_theirs": int(theirs.sum()), "fidelity_alarms_ours": int(ours.sum()),
            "gain_top10": [{"feature": f, "gain_%": 100 * s} for f, s in share.head(10).items()],
            "iculos_gain_rank": int(list(gain.index).index("ICULOS") + 1), "iculos_gain_%": 100 * share["ICULOS"]}


def load_features(raw: pd.DataFrame) -> pd.DataFrame:
    if WINNER_FEATURES.exists():
        return pd.read_parquet(WINNER_FEATURES)
    X = cw.build_features(raw)
    X.to_parquet(WINNER_FEATURES)
    return X


def train(X: pd.DataFrame, y: np.ndarray, seed: int) -> lgb.Booster:
    return lgb.train({**cw.LGBM_PARAMS, "seed": seed, "num_threads": 0}, lgb.Dataset(X, y, free_raw_data=True),
                     num_boost_round=cw.NUM_TREES)


def alarm_reasons(booster: lgb.Booster, X: pd.DataFrame) -> dict:
    """Share of alarms whose largest SHAP contribution is ICULOS, and ICULOS's share of mean |SHAP|."""
    if len(X) > SHAP_ALARMS:
        X = X.sample(SHAP_ALARMS, random_state=SEED)
    contrib = np.abs(booster.predict(X.to_numpy(), pred_contrib=True)[:, :-1])
    names = np.array(cw.feature_names())
    top = pd.Series(names[contrib.argmax(axis=1)]).value_counts(normalize=True)
    mean = pd.Series(contrib.mean(axis=0), index=names)
    return {"alarms": len(X), "iculos_top_reason_%": 100 * float(top.get("ICULOS", 0.0)),
            "top_reasons": [{"feature": f, "alarms_%": 100 * s} for f, s in top.head(5).items()],
            "iculos_mean_abs_shap_%": 100 * float(mean["ICULOS"] / mean.sum())}


def main() -> None:
    start = time.time()
    official = submitted_model()
    print(f"submitted model: ICULOS gain rank {official['iculos_gain_rank']} ({official['iculos_gain_%']:.1f}%), "
          f"fidelity {official['fidelity_agreement']:.3f} on {official['fidelity_hours']} hours", flush=True)

    raw = pd.read_parquet(DATASET_PARQUET)
    assert (raw.groupby("patient_id").cumcount().to_numpy() == raw["hour"].to_numpy()).all()
    X = load_features(raw)
    y = cw.utility_target(raw)
    print(f"features {X.shape} ready ({(time.time() - start) / 60:.1f} min)", flush=True)

    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    split = raw["patient_id"].map(splits["split"]).to_numpy()
    hosp = raw["hospital"].astype(str).to_numpy()
    ours_cols = {s: load_lgbm(f"lgbm_{s}").feature_name() for s in ["internal", "external"]}
    feats = pd.read_parquet(FEATURES_PARQUET, columns=list(dict.fromkeys(
        ["sirs"] + ours_cols["internal"] + ours_cols["external"])))

    a_tr, a_va = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    setups = {
        "internal": (split == "train", split == "val", {"internal": split == "test"}),
        "external": (a_tr, a_va, {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }

    rows, strat, intervals, comparisons, reasons = [], [], [], [], []
    for setup, (tr, va, tests) in setups.items():
        masks = {"va": va, **tests}
        frames = {k: raw.loc[m, ["patient_id", "hour", LABEL]].reset_index(drop=True) for k, m in masks.items()}
        ref = {"sirs": {k: feats.loc[m, "sirs"].to_numpy() for k, m in masks.items()}}
        booster = load_lgbm(f"lgbm_{setup}")
        ref["lgbm"] = {k: booster.predict(feats.loc[m, ours_cols[setup]]) for k, m in masks.items()}
        preds = {h: {test: {} for test in tests} for h in COMPARE_AT}

        for name, s in ref.items():          # references, evaluated the same way
            for h in HORIZONS:
                mv = within(frames["va"], h)
                grid = [1, 2, 3, 4] if name == "sirs" else None
                th, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=s["va"][mv]), "s",
                                       thresholds=grid)
                for test in tests:
                    mt = within(frames[test], h)
                    t = frames[test][mt].reset_index(drop=True)
                    rows.append({"setup": setup, "test": test, "model": name, "seed": SEED,
                                 "horizon": horizon_label(h), "utility": UtilityScorer(t)(s[test][mt] >= th),
                                 "auroc": roc_auc_score(t[LABEL], s[test][mt])})
                    if h in COMPARE_AT:
                        preds[h][test][name] = s[test][mt] >= th

        for seed in SEEDS:
            t0 = time.time()
            model = train(X.loc[tr], y[tr], seed)
            s = {k: model.predict(X.loc[m].to_numpy()) for k, m in masks.items()}
            for h in HORIZONS:
                mv = within(frames["va"], h)
                th, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=s["va"][mv]), "s")
                for test in tests:
                    mt = within(frames[test], h)
                    t = frames[test][mt].reset_index(drop=True)
                    pred = s[test][mt] >= th
                    rows.append({"setup": setup, "test": test, "model": "winner", "seed": seed,
                                 "horizon": horizon_label(h), "utility": UtilityScorer(t)(pred),
                                 "auroc": roc_auc_score(t[LABEL], s[test][mt])})
                    if seed == SEED and h in COMPARE_AT:
                        preds[h][test]["winner"] = pred
                    if seed == SEED and h is None:
                        alarm_rows = np.flatnonzero(masks[test])[pred]
                        reasons.append({"setup": setup, "test": test, "horizon": "full record",
                                        **alarm_reasons(model, X.iloc[alarm_rows])})
                    if seed == SEED and h == 48:
                        alarm_rows = np.flatnonzero(masks[test])[mt][pred]
                        reasons.append({"setup": setup, "test": test, "horizon": "first 48 h",
                                        **alarm_reasons(model, X.iloc[alarm_rows])})
            if seed == SEED:
                for test in tests:
                    t = frames[test]
                    bins = pd.cut(t["hour"], HOUR_BINS, right=False)
                    for b in bins.cat.categories:
                        m = (bins == b).to_numpy()
                        if t.loc[m, LABEL].nunique() < 2:
                            continue
                        rng = f"{int(b.left)}–{int(b.right)}" if b.right < 10_000 else f"{int(b.left)}+"
                        strat.append({"setup": setup, "test": test, "hour_range": rng,
                                      "winner": roc_auc_score(t.loc[m, LABEL], s[test][m]),
                                      "lgbm": roc_auc_score(t.loc[m, LABEL], ref["lgbm"][test][m]),
                                      "hour_only": roc_auc_score(t.loc[m, LABEL], t.loc[m, "hour"])})
            last = [r for r in rows if r["setup"] == setup and r["model"] == "winner" and r["seed"] == seed]
            print(f"{setup:9s} seed {seed:3d}: " + "  ".join(
                f"{r['test']}@{r['horizon'].replace('first ', '').replace(' h', 'h')}={r['utility']:.3f}"
                for r in last if r["horizon"] in ("first 48 h", "full record"))
                + f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            del model

        for h in COMPARE_AT:
            for test in tests:
                mt = within(frames[test], h)
                scorer = UtilityScorer(frames[test][mt].reset_index(drop=True))
                boot = bootstrap_utility(scorer, preds[h][test])
                summ = summarize(boot, {k: scorer(p) for k, p in preds[h][test].items()})
                intervals += [{"setup": setup, "test": test, "horizon": horizon_label(h), "model": k, **r}
                              for k, r in summ.to_dict("index").items()]
                comparisons += [{"setup": setup, "test": test, "horizon": horizon_label(h), "a": a, "b": b,
                                 **compare(boot, a, b)} for a, b in [("winner", "sirs"), ("winner", "lgbm")]]
        print(f"{setup}: bootstrap done ({(time.time() - start) / 60:.1f} min)", flush=True)

    out = {"submitted_model": official, "rows": rows, "stratified_auroc": strat, "intervals": intervals,
           "comparisons": comparisons, "alarm_reasons": reasons, "seeds": SEEDS,
           "challenge_hidden_test": {"A": 0.433, "B": 0.434, "C": -0.123, "full": 0.360}}
    (RESULTS_DIR / "15_challenge_winner.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Done ({(time.time() - start) / 60:.1f} min): {RESULTS_DIR / '15_challenge_winner.json'}")


if __name__ == "__main__":
    main()
