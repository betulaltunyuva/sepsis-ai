"""Training without the ICU unit fields: is "unit not recorded" a record-keeping signal?

Stage 12 showed that on hospital B the utility of medical-ICU (MICU) patients is clearly lower than that of patients
with no unit recorded, and that with the same AUROC the gap comes from false alarms. The unit fields (Unit1 = medical,
Unit2 = surgical) are model inputs and are not recorded at all for ~47% of the patients in hospital A.
This stage compares two LightGBMs:
  lgbm           194 features (current model)
  lgbm_no_unit   the same model without Unit1 and Unit2 (192 features)

Both with 3 seeds (42, 7, 123), in two setups (internal test; train on A → A test and B). Measures: utility and
AUROC on the full record and in the first 48 hours; utility, false alarms, on-time detection and E/O by unit group.
The seed-42 models are compared with a patient-level paired bootstrap; the gap between unit groups is tested for each
model with the difference of independent bootstraps.

Output: reports/results/13_no_unit.json, models/lgbm_no_unit_{internal,external}.txt (seed 42)
        (report and figure: scripts/29_report_no_unit.py)
Run:  python scripts/28_no_unit_features.py   (~10 min)
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import fit_lgbm, load_lgbm
from sepsisai.stats import bootstrap_utility, compare, summarize
from sepsisai.subgroups import UNIT_COLS, patient_table

RESULTS_DIR = REPORTS_DIR / "results"
SEEDS = [SEED, 7, 123]
HORIZON = 48
VARIANTS = ["lgbm", "lgbm_no_unit"]
UNITS = ["micu", "sicu", "unknown"]
N_BOOT = 1000


def within(df: pd.DataFrame, h) -> np.ndarray:
    return np.ones(len(df), bool) if h is None else (df["hour"] < h).to_numpy()


def unit_rows(frame: pd.DataFrame, score: np.ndarray, alarm: np.ndarray, unit: pd.Series) -> list[dict]:
    """Full-record utility, alarm burden and E/O in the first 48 hours, by unit group."""
    out = []
    u = frame["patient_id"].map(unit).to_numpy()
    for g in UNITS:
        m = u == g
        f = frame[m].reset_index(drop=True)
        a, s = alarm[m], score[m]
        al = alarm_summary(f.assign(_a=a), "_a")
        m48 = within(f, HORIZON)
        out.append({"unit": g, "utility": UtilityScorer(f)(a), "false_alarm_%": al["false_alarm_%"],
                    "timely_%": al["timely_%"], "e_o48": float(s[m48].mean() / f.loc[m48, LABEL].mean()),
                    "auroc48": float(roc_auc_score(f.loc[m48, LABEL], s[m48]))})
    return out


def main() -> None:
    start = time.time()
    data = pd.read_parquet(FEATURES_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    split = data["patient_id"].map(splits).to_numpy()
    hosp = data["hospital"].astype(str).to_numpy()
    unit = patient_table(data)["unit"]
    all_cols = load_lgbm("lgbm_internal").feature_name()
    cols = {"lgbm": all_cols, "lgbm_no_unit": [c for c in all_cols if c not in UNIT_COLS]}

    setups = {
        "internal": (split == "train", split == "val", {"internal": split == "test"}),
        "external": ((hosp == "A") & (split == "train"), (hosp == "A") & (split == "val"),
                     {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }
    rows, unit_results, intervals, comparisons, unit_ci, unit_gaps = [], [], [], [], [], []
    for setup, (tr, va, tests) in setups.items():
        frames = {k: data.loc[m, ["patient_id", "hour", LABEL]].reset_index(drop=True)
                  for k, m in {"va": va, **tests}.items()}
        preds42 = {test: {} for test in tests}
        for variant in VARIANTS:
            c = cols[variant]
            for seed in SEEDS:
                t0 = time.time()
                if variant == "lgbm" and seed == SEED:  # the stage-4 model
                    booster = load_lgbm(f"lgbm_{setup}")
                else:
                    booster = fit_lgbm(data.loc[tr, c], data.loc[tr, LABEL], data.loc[va, c], data.loc[va, LABEL],
                                       seed=seed, log_every=0)
                    if seed == SEED:
                        text = booster.model_to_string(num_iteration=booster.best_iteration)
                        (MODELS_DIR / f"{variant}_{setup}.txt").write_text(text, encoding="utf-8")
                it = booster.best_iteration if booster.best_iteration > 0 else None
                s = {k: booster.predict(data.loc[m, c], num_iteration=it) for k, m in {"va": va, **tests}.items()}

                th_full, _ = best_threshold(frames["va"].assign(s=s["va"]), "s")
                mv = within(frames["va"], HORIZON)
                th48, _ = best_threshold(frames["va"][mv].reset_index(drop=True).assign(s=s["va"][mv]), "s")
                for test in tests:
                    f, sc = frames[test], s[test]
                    mt = within(f, HORIZON)
                    f48 = f[mt].reset_index(drop=True)
                    alarm = sc >= th_full
                    rows.append({"setup": setup, "test": test, "variant": variant, "seed": seed,
                                 "utility_full": UtilityScorer(f)(alarm), "utility_48": UtilityScorer(f48)(sc[mt] >= th48),
                                 "auroc_full": float(roc_auc_score(f[LABEL], sc)),
                                 "auroc_48": float(roc_auc_score(f48[LABEL], sc[mt]))})
                    unit_results += [{"test": test, "variant": variant, "seed": seed, **r}
                                     for r in unit_rows(f, sc, alarm, unit)]
                    if seed == SEED:
                        preds42[test][variant] = alarm
                last = [r for r in rows if r["setup"] == setup and r["variant"] == variant and r["seed"] == seed]
                print(f"{setup:9s} {variant:13s} seed {seed:3d}: "
                      + "  ".join(f"{r['test']}: full={r['utility_full']:.3f} 48h={r['utility_48']:.3f}" for r in last)
                      + f"  ({time.time() - t0:.0f} s)", flush=True)

        # Seed 42: paired bootstrap for overall utility; each model's confidence interval by unit group
        for test in tests:
            f = frames[test]
            scorer = UtilityScorer(f)
            boot = bootstrap_utility(scorer, preds42[test], n_boot=N_BOOT)
            summ = summarize(boot, {k: scorer(p) for k, p in preds42[test].items()})
            intervals += [{"test": test, "variant": k, **r} for k, r in summ.to_dict("index").items()]
            comparisons.append({"test": test, "a": "lgbm_no_unit", "b": "lgbm", **compare(boot, "lgbm_no_unit", "lgbm")})

            u = f["patient_id"].map(unit).to_numpy()
            group_boot = {}
            for gi, g in enumerate(UNITS):
                m = u == g
                gs = UtilityScorer(f[m].reset_index(drop=True))
                gp = {k: p[m] for k, p in preds42[test].items()}
                gb = bootstrap_utility(gs, gp, n_boot=N_BOOT, seed=SEED + 17 * gi)
                group_boot[g] = gb
                gsum = summarize(gb, {k: gs(p) for k, p in gp.items()})
                unit_ci += [{"test": test, "unit": g, "variant": k, **r} for k, r in gsum.to_dict("index").items()]
                unit_ci.append({"test": test, "unit": g, "variant": "diff",
                                **compare(gb, "lgbm_no_unit", "lgbm")})
            for variant in VARIANTS:  # gap between the worst and the best unit (independent groups)
                point = {g: UtilityScorer(f[u == g].reset_index(drop=True))(preds42[test][variant][u == g])
                         for g in UNITS}
                best, worst = max(point, key=point.get), min(point, key=point.get)
                d = group_boot[best][variant] - group_boot[worst][variant]
                unit_gaps.append({"test": test, "variant": variant, "best": best, "worst": worst,
                                  "diff": point[best] - point[worst], "lo": float(d.quantile(0.025)),
                                  "hi": float(d.quantile(0.975))})
            print(f"bootstrap {test} done", flush=True)

    out = {"rows": rows, "units": unit_results, "intervals": intervals, "comparisons": comparisons,
           "unit_intervals": unit_ci, "unit_gaps": unit_gaps, "seeds": SEEDS, "horizon": HORIZON, "n_boot": N_BOOT,
           "n_features": {k: len(v) for k, v in cols.items()}}
    path = RESULTS_DIR / "13_no_unit.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Done ({(time.time() - start) / 60:.1f} min): {path}")


if __name__ == "__main__":
    main()
