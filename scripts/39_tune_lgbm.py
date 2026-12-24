"""A bounded hyperparameter search for LightGBM: are the results an artifact of untuned settings?

The main model's settings were fixed in advance (stage 4). Here 16 settings are tried on the internal training set
(the fixed one plus 15 drawn at random from a grid, learning rate kept at 0.05), each with early stopping on
validation AUPRC. The setting with the best validation AUPRC is chosen; the test sets are not looked at during the
search. The chosen setting is then compared with the saved main models on the internal test set and on hospital B
(trained on hospital A), on complete records and on each patient's first 48 hours (thresholds tuned on validation
data at the same horizon), with paired patient-level bootstrap intervals.

The search is resumable: each finished trial is saved, and a rerun skips it.

Output: reports/19_model_tuning.md, reports/results/19_tuning_trials.json, reports/results/19_tuning.json
Run:  python scripts/39_tune_lgbm.py   (after step 08; about 20 minutes, peak memory about 3 GB)
"""

import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import LGBM_PARAMS, load_lgbm
from sepsisai.stats import bootstrap_utility, compare

RESULTS_DIR = REPORTS_DIR / "results"
TRIALS_JSON = RESULTS_DIR / "19_tuning_trials.json"
N_RANDOM = 15
HORIZON = 48
GRID = {
    "num_leaves": [15, 31, 63, 127, 255],
    "min_child_samples": [50, 100, 200, 500, 1000],
    "feature_fraction": [0.5, 0.7, 0.9],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 5.0, 20.0],
}
DEFAULT = {k: LGBM_PARAMS[k] for k in GRID}


def candidates() -> list[dict]:
    rng = np.random.default_rng(SEED)
    out, seen = [DEFAULT], {tuple(DEFAULT.values())}
    while len(out) < 1 + N_RANDOM:
        c = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        c = {k: (float(v) if isinstance(v, float) else int(v)) for k, v in c.items()}
        if tuple(c.values()) not in seen:
            seen.add(tuple(c.values()))
            out.append(c)
    return out


def train(params: dict, d_tr: lgb.Dataset, d_va: lgb.Dataset) -> lgb.Booster:
    return lgb.train({**LGBM_PARAMS, **params, "seed": SEED, "feature_pre_filter": False}, d_tr,
                     num_boost_round=3000, valid_sets=[d_va], callbacks=[lgb.early_stopping(100, verbose=False)])


def load_features(cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Row information and the feature matrix, read in batches so that the table is held in memory only once."""
    meta = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL])
    X = np.empty((len(meta), len(cols)), dtype=np.float32)
    row = 0
    for batch in pq.ParquetFile(FEATURES_PARQUET).iter_batches(batch_size=100_000, columns=cols):
        n = batch.num_rows
        for j, name in enumerate(cols):
            X[row:row + n, j] = batch.column(name).to_numpy(zero_copy_only=False)
        row += n
    return meta, X


def dataset(X: np.ndarray, y: np.ndarray, cols: list[str], mask: np.ndarray, reference=None) -> lgb.Dataset:
    d = lgb.Dataset(X[mask], y[mask], feature_name=cols, params={"feature_pre_filter": False},
                    reference=reference, free_raw_data=True)
    return d.construct()  # binned now, so the row copy can be freed


def horizon_utility(va, te, s_va, s_te, horizon, thresholds=None):
    """Threshold chosen on validation at the same horizon, utility on test; also returns the alarms and scorer."""
    mva = np.ones(len(va), bool) if horizon is None else (va["hour"] < horizon).to_numpy()
    mte = np.ones(len(te), bool) if horizon is None else (te["hour"] < horizon).to_numpy()
    v, t = va[mva].reset_index(drop=True), te[mte].reset_index(drop=True)
    th, _ = best_threshold(v.assign(s=s_va[mva]), "s", thresholds=thresholds)
    scorer = UtilityScorer(t)
    pred = s_te[mte] >= th
    return scorer(pred), pred, scorer, roc_auc_score(t[LABEL], s_te[mte]), average_precision_score(t[LABEL], s_te[mte])


def search(X: np.ndarray, y: np.ndarray, cols: list[str], tr, va) -> list[dict]:
    trials = json.loads(TRIALS_JSON.read_text(encoding="utf-8")) if TRIALS_JSON.exists() else []
    done = {json.dumps(t["params"], sort_keys=True) for t in trials}
    todo = [c for c in candidates() if json.dumps(c, sort_keys=True) not in done]
    if todo:
        d_tr = dataset(X, y, cols, tr)
        d_va = dataset(X, y, cols, va, reference=d_tr)
        gc.collect()
        for c in todo:
            start = time.time()
            m = train(c, d_tr, d_va)
            trials.append({"params": c, "default": c == DEFAULT,
                           "val_auprc": round(m.best_score["valid_0"]["average_precision"], 5),
                           "trees": m.best_iteration, "minutes": round((time.time() - start) / 60, 2)})
            TRIALS_JSON.write_text(json.dumps(trials, indent=1), encoding="utf-8")
            print(f"trial {len(trials):2d}/{1 + N_RANDOM}: AUPRC {trials[-1]['val_auprc']:.4f}, "
                  f"{m.best_iteration} trees, {trials[-1]['minutes']:.1f} min  {c}", flush=True)
            del m
            gc.collect()
        del d_tr, d_va
        gc.collect()
    return trials


# Compared on each test set. "fixed" is the saved main model; "fixed_rerun" is the same setting retrained the way
# the search trains (histogram bins built without the training seed, see report 21), so that tuned - fixed_rerun isolates the effect of the settings themselves.
COMPARISONS = [("tuned", "fixed"), ("tuned", "fixed_rerun"), ("fixed_rerun", "fixed"),
               ("fixed", "sirs"), ("tuned", "sirs")]


def main() -> None:
    start = time.time()
    cols = load_lgbm("lgbm_internal").feature_name()
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    data, X = load_features(cols)
    y = data[LABEL].to_numpy()
    split = data["patient_id"].map(splits["split"]).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    setups = {"internal": (split == "train", split == "val", split == "test"),
              "external": ((hosp == "A") & (split == "train"), (hosp == "A") & (split == "val"), hosp == "B")}

    trials = search(X, y, cols, *setups["internal"][:2])
    best = max(trials, key=lambda t: t["val_auprc"])
    default = next(t for t in trials if t["default"])
    print(f"chosen: {best['params']} (val AUPRC {best['val_auprc']:.4f} vs default {default['val_auprc']:.4f})")

    sirs = cols.index("sirs")
    summary = {"chosen": best, "default": default, "setups": {}}
    for setup, (tr, va, te) in setups.items():
        d_tr = dataset(X, y, cols, tr)
        d_va = dataset(X, y, cols, va, reference=d_tr)
        models = {"fixed": load_lgbm(f"lgbm_{setup}")}
        for name, params in [("fixed_rerun", DEFAULT), ("tuned", best["params"])]:
            m = train(params, d_tr, d_va)
            models[name] = lgb.Booster(model_str=m.model_to_string(num_iteration=m.best_iteration))
            del m
        del d_tr, d_va
        gc.collect()
        vdf = data.loc[va, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        tdf = data.loc[te, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        scores = {k: (m.predict(X[va]), m.predict(X[te])) for k, m in models.items()}
        saved = pd.read_parquet(RESULTS_DIR / f"04_predictions_{setup}.parquet")
        assert len(saved) == len(tdf) and np.allclose(saved["score"].to_numpy(), scores["fixed"][1], atol=1e-5), \
            "the saved main model does not reproduce its saved predictions; feature order or data differ"
        scores["sirs"] = (X[va, sirs], X[te, sirs])
        res = {"trees": {k: m.num_trees() for k, m in models.items()}}
        for h in [None, HORIZON]:
            name = "complete" if h is None else f"first_{h}h"
            preds, scorer = {}, None
            for k, (s_va, s_te) in scores.items():
                u, pred, scorer, auc, ap = horizon_utility(vdf, tdf, s_va, s_te, h, [1, 2, 3, 4] if k == "sirs" else None)
                res.setdefault(name, {})[k] = {"utility": round(u, 4), "auroc": round(auc, 4), "auprc": round(ap, 4)}
                preds[k] = pred
            boot = bootstrap_utility(scorer, preds)
            for a, b in COMPARISONS:
                res[name][f"{a}_minus_{b}"] = {k: round(v, 4) for k, v in compare(boot, a, b).items()}
        summary["setups"][setup] = res
        print(setup, json.dumps(res), flush=True)
        gc.collect()

    summary["minutes"] = round((time.time() - start) / 60, 1)
    (RESULTS_DIR / "19_tuning.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    report(trials, summary)


def report(trials: list[dict], s: dict) -> None:
    t = pd.DataFrame([{**x["params"], "trees": x["trees"], "val AUPRC": x["val_auprc"],
                       "": "fixed in advance" if x["default"] else ""} for x in trials])
    t = t.sort_values("val AUPRC", ascending=False).reset_index(drop=True)
    t.index += 1
    b, d = s["chosen"], s["default"]
    rank = int(t.index[t[""] == "fixed in advance"][0])
    ri, rb = s["setups"]["internal"], s["setups"]["external"]
    h48 = f"first_{HORIZON}h"
    changed = [f"`{k}` {d['params'][k]} → {b['params'][k]}" for k in GRID if b["params"][k] != d["params"][k]]
    labels = {"fixed": "Fixed (main model)", "fixed_rerun": "Fixed, retrained", "tuned": "Tuned", "sirs": "SIRS rule"}

    def ci(setup, h, a, b_):
        c = s["setups"][setup][h][f"{a}_minus_{b_}"]
        word = "significant" if c["lower_95"] > 0 or c["upper_95"] < 0 else "not significant"
        return f"{c['diff']:+.3f} [{c['lower_95']:+.3f}, {c['upper_95']:+.3f}], {word}"

    def table(setup):
        r = s["setups"][setup]
        out = [f"| Model | Trees | Utility, complete | Utility, first {HORIZON} h | AUROC, first {HORIZON} h | AUPRC, complete |",
               "|---|:---:|:---:|:---:|:---:|:---:|"]
        for k, lab in labels.items():
            trees = r["trees"].get(k, "–")
            out.append(f"| {lab} | {trees} | {r['complete'][k]['utility']:.3f} | {r[h48][k]['utility']:.3f} | "
                       f"{r[h48][k]['auroc']:.3f} | {r['complete'][k]['auprc']:.3f} |")
        return out

    def diffs(setup):
        out = [f"| Difference | Complete records | First {HORIZON} h |", "|---|:---:|:---:|"]
        for a, b_ in COMPARISONS:
            out.append(f"| {labels[a]} − {labels[b_]} | {ci(setup, 'complete', a, b_)} | {ci(setup, h48, a, b_)} |")
        return out

    lines = [
        "# 19. A Bounded Hyperparameter Search for LightGBM",
        "",
        "## Question",
        "",
        "The main LightGBM settings were fixed in advance and never tuned. Would tuning change the conclusions: the "
        f"internal score, the halving on the first {HORIZON} hours, or the weak transfer to hospital B?",
        "",
        "## Method",
        "",
        f"- **Search:** {len(trials)} settings on the internal training set: the fixed setting and {N_RANDOM} drawn at "
        "random (seeded) from the grid below, learning rate kept at 0.05, each with early stopping on validation "
        "AUPRC (up to 3,000 trees), as in the main model.",
        "- **Choice:** the best validation AUPRC. The test sets were not used during the search.",
        "- **Comparison:** on the internal test set and on hospital B (models trained on hospital A), on complete "
        f"records and on the first {HORIZON} hours: the saved main model, the fixed setting retrained the way the "
        "search trains, the tuned setting, and the SIRS rule. Thresholds are chosen on validation data at the same "
        "horizon; differences in utility have paired patient-level bootstrap 95% intervals (1,000 resamples).",
        "- **Bins:** the search builds LightGBM's histogram bins once, without the training seed, so they come from a "
        "different random sample of rows than the main model's. Early stopping reacts to that: the fixed setting stopped "
        "at fewer trees than the saved main model. The retrained fixed model separates this effect from the effect of the "
        "settings. (An earlier version of this report blamed 32-bit input; [report 21](21_seed_ensemble.md) tested the "
        "possible causes one at a time and found this one.)",
        "",
        "| Parameter | Values tried | Fixed in advance |",
        "|---|---|:---:|",
        *[f"| `{k}` | {', '.join(str(v) for v in vals)} | {DEFAULT[k]} |" for k, vals in GRID.items()],
        "",
        "## Search results (validation set)",
        "",
        t.to_markdown(),
        "",
        f"The setting fixed in advance ranked **{rank} of {len(trials)}** (validation AUPRC {d['val_auprc']:.4f}; "
        f"best {b['val_auprc']:.4f}). The chosen setting changes {', '.join(changed)}: fewer features per tree and a "
        "much stronger L2 penalty, i.e. more regularization.",
        "",
        "## Test results",
        "",
        "**Internal test**",
        "",
        *table("internal"),
        "",
        *diffs("internal"),
        "",
        "**Hospital B (trained on A)**",
        "",
        *table("external"),
        "",
        *diffs("external"),
        "",
        "## Findings",
        "",
        f"1. **The setting fixed in advance was not the best on validation data, but the gap is small** "
        f"(AUPRC {d['val_auprc']:.4f} vs. {b['val_auprc']:.4f}, rank {rank} of {len(trials)}).",
        "2. **Under the same training conditions, tuning helped a little on the internal test set.** Tuned − "
        f"retrained fixed: complete records {ci('internal', 'complete', 'tuned', 'fixed_rerun')}; first {HORIZON} h "
        f"{ci('internal', h48, 'tuned', 'fixed_rerun')}. Test AUPRC, the criterion the search optimized, rose as well "
        f"({ri['complete']['fixed']['auprc']:.3f} → {ri['complete']['tuned']['auprc']:.3f}). "
        "Neither utility difference stays significant after the correction for multiple comparisons in report 20.",
        "3. **But retraining alone moved utility as much as tuning did.** The same fixed setting, retrained with "
        f"bins from another sample of rows, stopped at {ri['trees']['fixed_rerun']} trees instead of {ri['trees']['fixed']} and scored "
        f"{ci('internal', 'complete', 'fixed_rerun', 'fixed')} (complete) and {ci('internal', h48, 'fixed_rerun', 'fixed')} "
        f"(first {HORIZON} h) against the saved main model. So the tuned model is not better than the main model "
        f"(complete {ci('internal', 'complete', 'tuned', 'fixed')}; first {HORIZON} h {ci('internal', h48, 'tuned', 'fixed')}). "
        "Differences of a few hundredths in utility between single training runs should not be read as real.",
        "4. **On hospital B the settings made no difference; the training run did.** Tuned − retrained fixed on B's "
        f"first {HORIZON} hours {ci('external', h48, 'tuned', 'fixed_rerun')}, but both retrained models scored "
        f"{rb[h48]['tuned']['utility']:.3f} against the main model's {rb[h48]['fixed']['utility']:.3f} "
        f"({ci('external', h48, 'fixed_rerun', 'fixed')}). Against the SIRS rule there: main model "
        f"{ci('external', h48, 'fixed', 'sirs')}; tuned {ci('external', h48, 'tuned', 'sirs')}. Transfer to B's first "
        f"{HORIZON} hours stays close to the clinical rule; whether a given run lands just at or just above it is "
        "within run-to-run variation (stage 10: 0.027 ± 0.024 over three seeds for the same model; SIRS 0.023).",
        f"5. **The main conclusions hold for every setting.** The score roughly halves on the first {HORIZON} hours "
        f"(tuned: {ri['complete']['tuned']['utility']:.3f} → {ri[h48]['tuned']['utility']:.3f}), and B's first "
        f"{HORIZON} hours stay far below the internal test set ({rb[h48]['tuned']['utility']:.3f} vs. "
        f"{ri[h48]['tuned']['utility']:.3f}) and below what fine-tuning with B data reached in stage 11 (0.134 with "
        "5,000 B patients, 0.173 with 10,000; measured on half of B, so only roughly comparable). The main model is "
        "kept unchanged.",
        "",
        "## Limits",
        "",
        f"- A bounded random search ({len(trials)} settings, one seed, learning rate fixed), not an exhaustive one; "
        "it can show whether tuning changes the conclusions, not that no better setting exists.",
        "- The choice was made on internal validation AUPRC, the same criterion as early stopping; a choice by "
        "validation utility could pick differently.",
        "- Each model was trained once (one seed). Finding 3 shows how much a single run can vary; report 21 "
        "measures it over ten seeds for the main settings.",
        "",
    ]
    (REPORTS_DIR / "19_model_tuning.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
