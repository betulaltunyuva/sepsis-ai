"""Per-unit alarm thresholds: does a separate threshold for each ICU type balance the alarm burden, and raise utility?

Stage 12 showed that on hospital B medical-ICU patients get many more false alarms at the same AUROC; stage 13 that
removing the unit fields from the model does not close this gap. The remaining explanation is that a single alarm
threshold is applied to all units. This stage tries different threshold rules on the scores of the same model (the
main LightGBM, 194 features):

  global   one threshold, the one that maximizes utility (today's situation)
  unit     a separate threshold per unit (medical, surgical, not recorded) that maximizes utility
           (raw utility adds up over groups, so this also maximizes total utility)
  equal    per unit, the threshold that sets the false-alarm rate of non-septic patients to the overall rate of
           the single threshold (targets equal alarm burden, not utility)

Data the threshold is chosen on:
  internal   internal validation set (both hospitals) → internal test set
  A → B      _A: A's validation set (no data from B)
             _B: N patients from B's adaptation pool (stage 11's split and the same samples; N = 1,000, 2,500, 5,000
                 × 5 repeats, 10,000 = the whole pool); evaluated on B's held-out test half (10,000 patients)

The model does not change; only the threshold does. Everything on full records (the unit gap of stages 12 and 13
was measured on full records). Repeated with 3 seeds (42, 7, 123). With seed 42 and N = 10,000 the strategies are
compared with a patient-level paired bootstrap; the unit gap (best − worst unit) is tested with the difference of
independent group bootstraps.

Output: reports/results/14_unit_thresholds.json   (report: scripts/31_report_unit_thresholds.py)
Run:  python scripts/30_unit_thresholds.py   (~15 min)
"""

import json
import time

import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, ROOT, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_rates, best_threshold
from sepsisai.modeling import fit_lgbm, load_lgbm
from sepsisai.stats import bootstrap_utility, compare, summarize
from sepsisai.subgroups import apply_thresholds, equal_alarm_thresholds, group_thresholds, patient_table

RESULTS_DIR = REPORTS_DIR / "results"
B_SPLIT_CSV = ROOT / "splits" / "hospital_b_adaptation.csv"
SEEDS = [SEED, 7, 123]
UNITS = ["micu", "sicu", "unknown"]
SAMPLE_SIZES = [1000, 2500, 5000, 10000]
REPEATS = 5
N_BOOT = 1000
GRID_Q = np.linspace(0.50, 0.999, 200)  # the default grid of best_threshold
PAIRS = {"internal": [("unit", "global"), ("equal", "global")],
         "external": [("unit_A", "global_A"), ("global_B", "global_A"), ("unit_B", "global_B"),
                      ("equal_B", "global_B"), ("unit_B", "global_A")]}


def grid(score: np.ndarray) -> np.ndarray:
    return np.unique(np.quantile(score, GRID_Q))


def choose(frame: pd.DataFrame, score: np.ndarray, groups: np.ndarray, suffix: str) -> dict[str, dict]:
    """The three threshold rules; each a unit → threshold dict."""
    g = grid(score)
    th, _ = best_threshold(frame.assign(s=score), "s", thresholds=g)
    target = alarm_rates(UtilityScorer(frame), score >= th)["false_alarm_%"]
    return {f"global{suffix}": {u: float(th) for u in UNITS},
            f"unit{suffix}": group_thresholds(frame, score, groups, g, fallback=th),
            f"equal{suffix}": equal_alarm_thresholds(frame, score, groups, g, target=target)}


def evaluate(scorers: dict, score: np.ndarray, groups: np.ndarray, th: dict) -> tuple[dict, np.ndarray]:
    pred = apply_thresholds(score, groups, th)
    row = {"utility": scorers["all"](pred), **alarm_rates(scorers["all"], pred)}
    for u in UNITS:
        m = groups == u
        r = alarm_rates(scorers[u], pred[m])
        row |= {f"utility_{u}": scorers[u](pred[m]), f"false_alarm_{u}": r["false_alarm_%"],
                f"timely_{u}": r["timely_%"], f"threshold_{u}": th[u]}
    fa = [row[f"false_alarm_{u}"] for u in UNITS]
    ut = [row[f"utility_{u}"] for u in UNITS]
    row |= {"false_alarm_spread": max(fa) - min(fa), "utility_spread": max(ut) - min(ut)}
    return row, pred


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    split = data["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    roles = pd.read_csv(B_SPLIT_CSV, index_col="patient_id")["role"]
    role = data["patient_id"].map(roles).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    unit = patient_table(data)["unit"]
    cols = load_lgbm("lgbm_internal").feature_name()

    masks = {"int_tr": split == "train", "int_va": split == "val", "int_te": split == "test",
             "ext_tr": (hosp == "A") & (split == "train"), "ext_va": (hosp == "A") & (split == "val"),
             "b_pool": role == "pool", "b_test": role == "test"}
    frames = {k: data.loc[m, ["patient_id", LABEL]].reset_index(drop=True) for k, m in masks.items()
              if not k.endswith("_tr")}
    groups = {k: f["patient_id"].map(unit).to_numpy() for k, f in frames.items()}
    test_key = {"internal": "int_te", "external": "b_test"}
    scorers = {t: {"all": UtilityScorer(frames[k]),
                   **{u: UtilityScorer(frames[k][groups[k] == u].reset_index(drop=True)) for u in UNITS}}
               for t, k in test_key.items()}
    pool_ids = roles.index[roles == "pool"].to_numpy()
    pool_pid = frames["b_pool"]["patient_id"].to_numpy()
    print(f"B test: {frames['b_test']['patient_id'].nunique():,} patients, pool {len(pool_ids):,}", flush=True)

    rows, preds42 = [], {"internal": {}, "external": {}}

    def record(setup, seed, n, rep, name, th, score):
        test = test_key[setup]
        row, pred = evaluate(scorers[setup], score, groups[test], th)
        rows.append({"setup": setup, "seed": seed, "n": n, "repeat": rep, "strategy": name, **row})
        if seed == SEED and (n is None or n == SAMPLE_SIZES[-1]):
            preds42[setup][name] = pred

    for seed in SEEDS:
        t0 = time.time()
        s = {}
        for setup, (tr, va, keys) in {"internal": ("int_tr", "int_va", ["int_va", "int_te"]),
                                      "external": ("ext_tr", "ext_va", ["ext_va", "b_pool", "b_test"])}.items():
            if seed == SEED:  # the stage-4 models
                booster = load_lgbm(f"lgbm_{setup}")
            else:
                booster = fit_lgbm(data.loc[masks[tr], cols], data.loc[masks[tr], LABEL],
                                   data.loc[masks[va], cols], data.loc[masks[va], LABEL], seed=seed, log_every=0)
            it = booster.best_iteration if booster.best_iteration > 0 else None
            for k in keys:
                s[k] = booster.predict(data.loc[masks[k], cols], num_iteration=it)

        for name, th in choose(frames["int_va"], s["int_va"], groups["int_va"], "").items():
            record("internal", seed, None, 0, name, th, s["int_te"])
        for name, th in choose(frames["ext_va"], s["ext_va"], groups["ext_va"], "_A").items():
            record("external", seed, None, 0, name, th, s["b_test"])
        for n in SAMPLE_SIZES:
            for rep in range(1 if n >= len(pool_ids) else REPEATS):
                rng = np.random.default_rng(SEED + 1000 * rep + n)  # the same samples as stage 11
                ids = rng.choice(pool_ids, size=min(n, len(pool_ids)), replace=False)
                m = np.isin(pool_pid, ids)
                f = frames["b_pool"][m].reset_index(drop=True)
                for name, th in choose(f, s["b_pool"][m], groups["b_pool"][m], "_B").items():
                    record("external", seed, n, rep, name, th, s["b_test"])

        last = pd.DataFrame([r for r in rows if r["seed"] == seed and r["n"] in (None, SAMPLE_SIZES[-1])])
        print(f"seed {seed:3d} ({time.time() - t0:.0f} s): "
              + "  ".join(f"{r.strategy}={r.utility:.3f} (FA {r.false_alarm_micu:.0f}/{r.false_alarm_sicu:.0f}/"
                          f"{r.false_alarm_unknown:.0f})" for r in last.itertuples()), flush=True)

    # Seed 42: paired bootstrap for overall utility; independent bootstraps per unit and the unit gap
    intervals, comparisons, unit_ci, unit_gaps = [], [], [], []
    for setup, preds in preds42.items():
        sc = scorers[setup]
        boot = bootstrap_utility(sc["all"], preds, n_boot=N_BOOT)
        summ = summarize(boot, {k: sc["all"](p) for k, p in preds.items()})
        intervals += [{"setup": setup, "strategy": k, **r} for k, r in summ.to_dict("index").items()]
        comparisons += [{"setup": setup, "a": a, "b": b, **compare(boot, a, b)} for a, b in PAIRS[setup]]

        g = groups[test_key[setup]]
        group_boot, point = {}, {}
        for gi, u in enumerate(UNITS):
            m = g == u
            gp = {k: p[m] for k, p in preds.items()}
            group_boot[u] = bootstrap_utility(sc[u], gp, n_boot=N_BOOT, seed=SEED + 17 * gi)
            point[u] = {k: sc[u](p) for k, p in gp.items()}
            gsum = summarize(group_boot[u], point[u])
            unit_ci += [{"setup": setup, "unit": u, "strategy": k, **r} for k, r in gsum.to_dict("index").items()]
        for k in preds:
            pu = {u: point[u][k] for u in UNITS}
            best, worst = max(pu, key=pu.get), min(pu, key=pu.get)
            d = group_boot[best][k] - group_boot[worst][k]
            unit_gaps.append({"setup": setup, "strategy": k, "best": best, "worst": worst,
                              "diff": pu[best] - pu[worst], "lo": float(d.quantile(0.025)),
                              "hi": float(d.quantile(0.975))})
        print(f"bootstrap {setup} tamam", flush=True)

    out = {"rows": rows, "intervals": intervals, "comparisons": comparisons, "unit_intervals": unit_ci,
           "unit_gaps": unit_gaps, "seeds": SEEDS, "sample_sizes": SAMPLE_SIZES, "repeats": REPEATS,
           "n_boot": N_BOOT, "units": UNITS,
           "test_patients": {t: int(frames[k]["patient_id"].nunique()) for t, k in test_key.items()},
           "unit_patients": {t: {u: int(pd.unique(frames[k]["patient_id"][groups[k] == u]).size) for u in UNITS}
                             for t, k in test_key.items()}}
    path = RESULTS_DIR / "14_unit_thresholds.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Bitti ({(time.time() - start) / 60:.1f} dk): {path}")


if __name__ == "__main__":
    main()
