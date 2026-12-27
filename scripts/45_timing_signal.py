"""Do the records say how close sepsis is? A small trial before training any time-to-onset model.

Report 24 showed that the alarms mark sicker patients, not approaching sepsis. A model that predicts the time to onset
could fix that only if the vital signs and lab values change as onset approaches. This trial asks for that signal
directly: a small LightGBM model sees ONLY patients who will develop sepsis and learns to tell the hours within 12 hours
of onset ("near") from the earlier ones ("far"). Being sicker in general does not help it, because everyone here
becomes septic.

Models: 5 seeds, averaged; no hours in ICU and no measurement counts; first 48 ICU hours, before onset; patients whose
label is already on in their first hour are left out, because their onset time is not known. Smaller trees than the main
model, because there are few patients. Early stopping on validation patients.

Measure: AUROC of near against far AT THE SAME ICU HOUR (pairs are formed within an hour, then pooled), so counting
hours cannot help. 0.5 = no information about timing.

Control: the same model with only what is fixed at admission (STATIC). Patients who become septic early may simply be a
different kind of patient; if the control scores as high as the timing model, the signal is not about time.

Decided before looking at the test patients:
  main comparison 1   internal test: AUROC of the timing model, and its difference from the current risk score
  main comparison 2   internal test: too-early first alarms when an alarm also needs a high timing score, minus a higher
                      threshold; both may lose 5 points of "caught on time" on validation, exactly as in report 24
  a full time-to-onset model is worth training only if the AUROC in comparison 1 is at least 0.60 and its interval lies
  above the current risk score's value and above the control's
A -> B (trained on hospital A, tested on B) is secondary.

Output: reports/25_timing_signal.md, reports/figures/timing_signal.png, reports/results/25_timing_signal.json
Run:  python scripts/45_timing_signal.py [--select-only | --report-only]   (~3 min; after step 44)
"""

import argparse
import importlib.util
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.modeling import LGBM_PARAMS, load_lgbm

RESULTS_JSON = REPORTS_DIR / "results" / "25_timing_signal.json"


def load_step(name: str):
    spec = importlib.util.spec_from_file_location(name, REPORTS_DIR.parent / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s41, s44 = load_step("41_seed_ensemble"), load_step("44_early_alarms")
SETUPS = s44.SETUPS
SEEDS = [42, 7, 123, 1, 2]
PARAMS = {**LGBM_PARAMS, "metric": "auc", "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 100}
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
NEAR = 12                                        # hours before onset
BANDS = {"0–6 h before": (-6, 0), "6–12 h before": (-12, -6)}
MAX_HOUR = 48
TIMING_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
N_BOOT = 1000


def add_onset(meta: pd.DataFrame) -> pd.DataFrame:
    """Adds icu_hour (0, 1, ...), dt (hours to onset, negative before it, NaN if never septic) and known_onset."""
    icu_hour = meta.groupby("patient_id", sort=False, observed=True).cumcount()
    first = icu_hour.where(meta[LABEL] == 1).groupby(meta["patient_id"], sort=False, observed=True).transform("min")
    return meta.assign(icu_hour=icu_hour.to_numpy(), dt=(icu_hour - (first + 6)).to_numpy(), known_onset=(first > 0).to_numpy())


def trial_rows(meta: pd.DataFrame) -> np.ndarray:
    """Hours of future sepsis patients that the trial uses: before onset, first 48 ICU hours, onset time known."""
    return (meta["known_onset"] & (meta["dt"] < 0) & (meta["icu_hour"] < MAX_HOUR)).to_numpy()


def same_hour_auroc(score: np.ndarray, near: np.ndarray, hour: np.ndarray, patients: np.ndarray,
                    n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, np.ndarray]:
    """AUROC over near-far pairs from the same ICU hour, and its patient-level bootstrap draws."""
    codes, ids = pd.factorize(patients)
    rng = np.random.default_rng(seed)
    n = len(ids)
    weights = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(n_boot)])
    wins, pairs = np.zeros(n_boot + 1), np.zeros(n_boot + 1)
    for h in np.unique(hour):
        a, b = np.flatnonzero((hour == h) & near), np.flatnonzero((hour == h) & ~near)
        if len(a) and len(b):
            d = score[a][:, None] - score[b][None, :]
            wa, wb = weights[:, codes[a]], weights[:, codes[b]]
            wins += ((wa @ ((d > 0) + 0.5 * (d == 0))) * wb).sum(1)
            pairs += wa.sum(1) * wb.sum(1)
    return float(wins[0] / pairs[0]), wins[1:] / pairs[1:]


def interval(point: float, draws: np.ndarray) -> dict:
    return {"value": point, "lower_95": float(np.quantile(draws, 0.025)), "upper_95": float(np.quantile(draws, 0.975))}


def timing_results(rows: pd.DataFrame) -> dict:
    """rows: hours of the trial with the columns timing (seed average), timing_s*, static, risk."""
    near, hour, pid = (rows["dt"] >= -NEAR).to_numpy(), rows["icu_hour"].to_numpy(), rows["patient_id"].to_numpy()
    timing, t_draws = same_hour_auroc(rows["timing"].to_numpy(), near, hour, pid)
    risk, r_draws = same_hour_auroc(rows["risk"].to_numpy(), near, hour, pid)
    static, s_draws = same_hour_auroc(rows["static"].to_numpy(), near, hour, pid)
    out = {"patients": int(rows["patient_id"].nunique()), "near_hours": int(near.sum()), "far_hours": int((~near).sum()),
           "timing": interval(timing, t_draws), "risk": interval(risk, r_draws),
           "timing_minus_risk": interval(timing - risk, t_draws - r_draws),
           "static": interval(static, s_draws), "timing_minus_static": interval(timing - static, t_draws - s_draws),
           "seeds": [same_hour_auroc(rows[f"timing_s{s}"].to_numpy(), near, hour, pid, 0)[0] for s in SEEDS], "bands": {}}
    for name, (lo, hi) in BANDS.items():
        keep = (~near) | ((rows["dt"] >= lo) & (rows["dt"] < hi)).to_numpy()
        out["bands"][name] = {k: interval(*same_hour_auroc(rows[k].to_numpy()[keep], near[keep], hour[keep], pid[keep]))
                              for k in ("timing", "risk")}
    return out


def timed_scores(risk: np.ndarray, timing: np.ndarray, cuts: list[float]) -> dict[str, np.ndarray]:
    """The alarm needs risk >= threshold and timing >= cut."""
    return {f"timed_{i}": np.where(timing >= c, risk, 0.0) for i, c in enumerate(cuts)}


def choose_timed(val: pd.DataFrame, cuts: list[float], target: float) -> dict:
    cohort, options = s44.Cohort(val), []
    for name, score in timed_scores(val["risk"].to_numpy(), val["timing"].to_numpy(), cuts).items():
        for th in np.unique(np.quantile(val["risk"], np.linspace(0.5, 0.999, 200))):
            r = cohort.rates(score >= th)
            if r["timely_%"] >= target:
                options.append((r["too_early_%"], r["false_alarm_%"], name, float(th), r))
    _, _, name, th, r = min(options, key=lambda o: o[:2])
    return {"cut": cuts[int(name.split("_")[1])], "threshold": th, "validation": r}


def alarm_results(test: pd.DataFrame, timed: dict, threshold: float) -> dict:
    cohort = s44.Cohort(test)
    risk = test["risk"].to_numpy()
    alarms = {"threshold": risk >= threshold, "timed": (risk >= timed["threshold"]) & (test["timing"].to_numpy() >= timed["cut"])}
    out = {name: cohort.rates(a) | {"utility": cohort.scorer(a)} for name, a in alarms.items()}
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, cohort.n, cohort.n), minlength=cohort.n) for _ in range(N_BOOT)])
    base, new = cohort.flags(alarms["threshold"]), cohort.flags(alarms["timed"])
    out["timed_minus_threshold"] = {}
    for key in base:
        who = ~cohort.septic if key == "false_alarm" else cohort.septic
        d = 100 * (new[key][who].astype(float) - base[key][who])
        out["timed_minus_threshold"][f"{key}_%"] = interval(float(d.mean()), weights[:, who] @ d / weights[:, who].sum(1))
    return out


def report(out: dict) -> None:
    """Written after the results."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="train, look at validation patients, and stop")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        return report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
    cols = load_lgbm("lgbm_internal").feature_name()
    X = s41.matrix(cols)
    names = [c for c in cols if c != "ICULOS" and not c.endswith("_n")]
    meta = add_onset(pd.read_parquet(FEATURES_PARQUET, columns=["patient_id", "hospital", "hour", LABEL]))
    split = meta["patient_id"].map(pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]).to_numpy()
    in_a = meta["hospital"].astype(str).to_numpy() == "A"
    use, near = trial_rows(meta), (meta["dt"] >= -NEAR).to_numpy()
    sets = {"internal": (split == "train", split == "val", split == "test"),
            "external": (in_a & (split == "train"), in_a & (split == "val"), ~in_a)}
    chosen24 = json.loads(s44.RESULTS_JSON.read_text(encoding="utf-8"))
    out = {}

    def train(rows_tr, rows_va, features) -> list[lgb.Booster]:
        use_cols = [cols.index(c) for c in features]
        X_tr, X_va = (pd.DataFrame(np.asarray(X[r])[:, use_cols], columns=features) for r in (rows_tr, rows_va))
        models = []
        for seed in SEEDS:
            data = lgb.Dataset(X_tr, near[rows_tr])
            check = lgb.Dataset(X_va, near[rows_va], reference=data)
            models.append(lgb.train({**PARAMS, "seed": seed}, data, 1000, valid_sets=[check],
                                    callbacks=[lgb.early_stopping(100, verbose=False)]))
        return models

    def frame(rows, risk, timing_models, static_models) -> pd.DataFrame:
        """Scores for the given rows, computed in batches so that memory stays small."""
        parts = []
        for r in np.array_split(rows, max(1, len(rows) // 50_000)):
            block = np.asarray(X[r])
            parts.append(np.column_stack([m.predict(block[:, [cols.index(c) for c in m.feature_name()]])
                                          for m in timing_models + static_models]))
        p, k = np.vstack(parts), len(timing_models)
        return meta.iloc[rows].reset_index(drop=True).assign(
            risk=risk, timing=p[:, :k].mean(1), static=p[:, k:].mean(1),
            **{f"timing_s{s}": p[:, i] for i, s in enumerate(SEEDS)})

    for setup, (tr, va, te) in sets.items():
        a, b = np.flatnonzero(tr & use), np.flatnonzero(va & use)
        models, static = train(a, b, names), train(a, b, STATIC)
        gain = pd.Series(np.mean([m.feature_importance("gain") for m in models], axis=0), index=names)
        out[setup] = {"train_patients": int(meta["patient_id"][a].nunique()), "trees": [m.best_iteration for m in models],
                      "top_features": (gain / gain.sum()).nlargest(8).round(4).to_dict()}

        booster, rows = load_lgbm(f"lgbm_{setup}"), np.flatnonzero(va)
        val = frame(rows, np.concatenate([booster.predict(np.asarray(X[r])) for r in np.array_split(rows, 5)]), models, static)
        cuts = [float(c) for c in np.quantile(val.loc[trial_rows(val), "timing"], TIMING_QUANTILES)]
        chosen = chosen24[setup]["lgbm"]["chosen"]
        out[setup]["timed"] = choose_timed(val, cuts, chosen["target_timely_%"])
        out[setup]["validation"] = timing_results(val[trial_rows(val)])
        print(setup, out[setup]["train_patients"], "patients, trees", out[setup]["trees"])
        print("  validation", {k: v for k, v in out[setup]["validation"].items()})
        print("  timed", out[setup]["timed"], "| higher threshold", chosen["rules"]["threshold"]["validation"])
        if args.select_only:
            continue
        saved = pd.read_parquet(REPORTS_DIR / "results" / f"06_predictions_{setup}.parquet")
        test = frame(np.flatnonzero(te), saved["score_lgbm"].to_numpy(), models, static)
        assert (test["patient_id"].astype(str).to_numpy() == saved["patient_id"].astype(str).to_numpy()).all()
        out[setup]["test"] = timing_results(test[trial_rows(test)])
        out[setup]["alarms"] = alarm_results(test, out[setup]["timed"], chosen["rules"]["threshold"]["threshold"])
    if not args.select_only:
        RESULTS_JSON.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        report(out)


if __name__ == "__main__":
    main()
