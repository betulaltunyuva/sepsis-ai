"""Can hospital A's own data tell us to train shorter, so that the model transfers better?

Report 21 found, after looking at hospital B, that shorter models transfer better. Here the length is chosen without
hospital B, by one rule fixed before its test results were computed: the one-standard-error rule (Breiman et al. 1984).
For each of the ten seeds, take the fewest trees whose validation AUPRC is within one standard error of the best. The
validation data are those of early stopping (same hospitals as training, complete records); the standard error comes
from patient-level bootstrap resamples. No other rule, metric or grid was tried.

No training: the models of step 41 are cut.

Output: reports/22_shorter_models.md, reports/figures/shorter_models.png, reports/results/22_shorter_models.json
Run:  python scripts/42_shorter_models.py [--select-only | --report-only]   (after step 41; about 3 minutes)
"""

import argparse
import importlib.util
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import UtilityScorer
from sepsisai.modeling import load_lgbm, reopen
from sepsisai.stats import bootstrap_utility, compare, patient_auprc_se

RESULTS_JSON = REPORTS_DIR / "results" / "22_shorter_models.json"
STEP = 10           # lengths considered: 10, 20, 30, ... trees
N_BOOT = 200
BATCH = 50_000

spec = importlib.util.spec_from_file_location("seed_ensemble", REPORTS_DIR.parent / "scripts/41_seed_ensemble.py")
s41 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s41)
SEEDS, HORIZONS = s41.SEEDS, s41.HORIZONS


def staged_scores(model: lgb.Booster, X: np.memmap, rows: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Log-odds after 10, 20, ... trees and at full length (length, row), in one pass over the trees."""
    n = model.num_trees()
    lengths = [*range(STEP, n, STEP), n]
    out = np.empty((len(lengths), len(rows)))
    for i in range(0, len(rows), BATCH):
        block, total, start = np.asarray(reopen(X)[rows[i:i + BATCH]]), 0.0, 0
        for k, end in enumerate(lengths):
            total = total + model.predict(block, start_iteration=start, num_iteration=end - start, raw_score=True)
            out[k, i:i + BATCH], start = total, end
    return lengths, out


def choose(model: lgb.Booster, X: np.memmap, rows: np.ndarray, y: np.ndarray, patients: np.ndarray) -> dict:
    lengths, scores = staged_scores(model, X, rows)
    auprc = [s41.average_precision_score(y, s) for s in scores]
    best = int(np.argmax(auprc))
    se = patient_auprc_se(y, scores[best], patients, n_boot=N_BOOT)
    chosen = next(n for n, a in zip(lengths, auprc) if a >= auprc[best] - se)
    return {"full": model.num_trees(), "chosen": chosen, "best_auprc": auprc[best], "se": se,
            "curve": dict(zip(map(str, lengths), auprc))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="choose the lengths (validation data only) and stop")
    parser.add_argument("--report-only", action="store_true", help="rewrite the report and figure from the saved results")
    args = parser.parse_args()
    if args.report_only:
        return report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    cols = load_lgbm("lgbm_internal").feature_name()
    meta = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    X = s41.matrix(cols)
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    hosp = meta["hospital"].astype(str).to_numpy()
    a = hosp == "A"
    val = {"internal": split == "val", "external": a & (split == "val")}
    models = {s: [lgb.Booster(model_str=(s41.SEED_DIR / f"{s}_s{seed}.txt").read_text(encoding="utf-8")) for seed in SEEDS]
              for s in val}

    choices = {}
    for setup, mask in val.items():
        rows = np.flatnonzero(mask)
        y, patients = meta[LABEL].to_numpy()[rows], meta["patient_id"].to_numpy()[rows]
        choices[setup] = {str(seed): choose(m, X, rows, y, patients) for seed, m in zip(SEEDS, models[setup])}
        print(setup, {s: (c["full"], c["chosen"], round(c["best_auprc"], 4), round(c["se"], 4))
                      for s, c in choices[setup].items()}, flush=True)
    if args.select_only:
        return

    tests = {"internal": ("internal", split == "test"), "same_hospital": ("external", a & (split == "test")),
             "external": ("external", hosp == "B")}
    out = {"choices": choices, "tests": {}}
    for test, (setup, mask) in tests.items():
        va_rows, te_rows = np.flatnonzero(val[setup]), np.flatnonzero(mask)
        va, te = meta.iloc[va_rows].reset_index(drop=True), meta.iloc[te_rows].reset_index(drop=True)
        lengths = [c["chosen"] for c in choices[setup].values()]
        scores = {"full": [s41.predict_all(setup, part, models[setup], X, r) for part, r in [("val", va_rows), (test, te_rows)]],
                  "short": [np.concatenate([np.stack([m.predict(block, num_iteration=n) for m, n in zip(models[setup], lengths)])
                                            for i in range(0, len(r), BATCH)
                                            for block in [np.asarray(reopen(X)[r[i:i + BATCH]])]], axis=1)
                            for r in (va_rows, te_rows)]}
        sirs = [reopen(X)[r, cols.index("sirs")] for r in (va_rows, te_rows)]
        out["tests"][test] = {}
        for name, h in HORIZONS.items():
            kv = np.ones(len(va), bool) if h is None else (va["hour"] < h).to_numpy()
            kt = np.ones(len(te), bool) if h is None else (te["hour"] < h).to_numpy()
            v, t = va[kv].reset_index(drop=True), te[kt].reset_index(drop=True)
            scorer, utility, alarms = UtilityScorer(t), {}, {}
            for kind, (pv, pt) in scores.items():
                for i, seed in enumerate(SEEDS):
                    key = f"{kind}_s{seed}"
                    utility[key], alarms[key] = s41.evaluate(v, t, pv[i][kv], pt[i][kt], scorer)
                key = f"{kind}_ensemble"
                utility[key], alarms[key] = s41.evaluate(v, t, pv.mean(axis=0)[kv], pt.mean(axis=0)[kt], scorer)
            utility["sirs"], alarms["sirs"] = s41.evaluate(v, t, sirs[0][kv], sirs[1][kt], scorer, [1, 2, 3, 4])
            boot = bootstrap_utility(scorer, alarms)
            for kind in scores:
                boot[f"{kind}_single"] = boot[[f"{kind}_s{seed}" for seed in SEEDS]].mean(axis=1)
            pairs = [("short_single", "full_single"), ("short_ensemble", "full_ensemble"), ("short_ensemble", "sirs")]
            out["tests"][test][name] = {
                "utility": utility,
                "auroc": {k: float(s41.roc_auc_score(t[LABEL], pt.mean(axis=0)[kt])) for k, (_, pt) in scores.items()},
                "comparisons": {f"{x}_minus_{z}": compare(boot, x, z) for x, z in pairs},
            }
            means = {k: np.mean([utility[f"{k}_s{seed}"] for seed in SEEDS]) for k in scores}
            print(f"{test:13s} {name:9s} full {means['full']:.3f} short {means['short']:.3f} | ensembles "
                  f"{utility['full_ensemble']:.3f} {utility['short_ensemble']:.3f} | sirs {utility['sirs']:.3f}", flush=True)
    RESULTS_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")
    report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))


def report(out: dict) -> None:
    """Written after the results."""


if __name__ == "__main__":
    main()
