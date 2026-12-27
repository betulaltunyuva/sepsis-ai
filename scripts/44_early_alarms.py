"""Alarms that come too early: what are they, and can a rule remove them?

Report 7 found that for 57% of septic patients the first alarm comes more than 12 hours before onset, and that simple
smoothing hardly changes this. Two questions, with the existing models (nothing is trained):

1. What are these alarms? Among septic patients, the share of hours with an alarm more than 12 hours before onset is
   compared with patients who never develop sepsis AT THE SAME HOUR in the ICU, so the record-length shortcut cannot
   make the difference. A ratio of 1 means they are ordinary false alarms that happen to fall on a patient who
   becomes septic later; a ratio well above 1 means the model already sees something in these patients.
2. Can a rule remove them? Raising the alarm threshold always removes some, at the price of missed patients. A rule is
   only useful if it does better than that. So every rule may lose the same number of patients: on the validation
   patients, among all settings that still catch on time at least (share caught by the current alarm - 5 points), the
   one with the fewest too-early first alarms is kept, and the kept settings are compared on the test patients.

Rules:
  threshold    risk >= threshold (the reference: the current alarm with a higher threshold)
  avg3, avg6   mean risk of the last 3 / 6 hours >= threshold
  consec3      risk >= threshold for 3 hours in a row
  rise         risk >= threshold and risk >= r x the patient's own mean risk up to 3 hours ago (r = 1.25, 1.5, 2, 3);
               in the first 3 hours, when there is no such mean, the threshold alone decides

A threshold that depends on the hour in the ICU is left out on purpose: it would work here by using the shortcut.

Decided before looking at the test patients:
  main comparison 1   main model, internal test: ratio of alarm hours more than 12 h before onset
  main comparison 2   main model, internal test: too-early first alarms, rise minus threshold; it counts as useful only
                      if the share caught on time is not clearly lower at the same time
Everything else (model without time features, A -> B, other rules) is secondary. Known from report 7 before this plan:
the test results of the current alarm, of avg3 and of consec3 at their utility-optimal thresholds.

Output: reports/24_early_alarms.md, reports/figures/early_alarms.png, reports/results/24_early_alarms.json
Run:  python scripts/44_early_alarms.py [--select-only | --report-only]   (~2 min; after step 13)
"""

import argparse
import json

import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import DT_EARLY, UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import load_lgbm

RESULTS_DIR = REPORTS_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "24_early_alarms.json"
MODELS = {"lgbm": "Main model", "lgbm_no_time": "Without time features"}
SETUPS = {"internal": "Internal test", "external": "A → B"}
RULES = {"threshold": "Higher threshold", "avg3": "3-hour average", "avg6": "6-hour average",
         "consec3": "3 hours in a row", "rise": "Rise over own average"}
RATIOS = [1.25, 1.5, 2.0, 3.0]
MAX_LOSS = 5.0                       # points of "caught on time" every rule may give up, on validation
LEADS = {"12-24 h before": (-24, -12), "24-48 h before": (-48, -24), "over 48 h before": (-np.inf, -48)}
N_BOOT = 1000


def rule_scores(risk: np.ndarray, pid: np.ndarray) -> dict[str, np.ndarray]:
    """Score per rule setting; the alarm is score >= threshold. Uses the current and past hours only."""
    s = pd.Series(risk)
    g = s.groupby(pid, sort=False)

    def rolling(k, how, least):
        return getattr(g.rolling(k, min_periods=least), how)().reset_index(level=0, drop=True).sort_index()

    out = {"threshold": risk, "avg3": rolling(3, "mean", 1).to_numpy(), "avg6": rolling(6, "mean", 1).to_numpy(),
           "consec3": rolling(3, "min", 3).fillna(0).to_numpy()}
    before = g.shift(3)              # the patient's risk up to 3 hours ago
    known = before.groupby(pid, sort=False)
    own = (known.cumsum() / known.cumcount().sub(2)).to_numpy()
    for r in RATIOS:
        out[f"rise_{r:g}"] = np.where(np.isnan(own) | (risk >= r * own), risk, 0.0)
    return out


class Cohort:
    """Per-patient outcomes of an alarm, fast enough for a threshold sweep."""

    def __init__(self, frame: pd.DataFrame):
        self.frame, self.scorer = frame.reset_index(drop=True), UtilityScorer(frame)
        self.codes, self.n = self.scorer.codes, len(self.scorer.patient_ids)
        self.septic = self._any(self.scorer.septic)
        dt = self.scorer.dt
        self.window = self.scorer.septic & (dt >= DT_EARLY) & (dt <= 3)
        self.early = self.scorer.septic & (dt < DT_EARLY)

    def _any(self, rows):
        return np.bincount(self.codes, weights=rows, minlength=self.n) > 0

    def flags(self, alarm: np.ndarray) -> dict[str, np.ndarray]:
        """timely and too_early for septic patients, false_alarm for the others (one value per patient)."""
        return {"timely": self._any(alarm & self.window), "too_early": self._any(alarm & self.early),
                "false_alarm": self._any(alarm) & ~self.septic}

    def rates(self, alarm: np.ndarray) -> dict[str, float]:
        f = self.flags(alarm)
        return {"timely_%": 100 * f["timely"][self.septic].mean(), "too_early_%": 100 * f["too_early"][self.septic].mean(),
                "false_alarm_%": 100 * f["false_alarm"][~self.septic].mean()}


def validation_risk(setup: str) -> pd.DataFrame:
    """Validation patients with the risk of both models (the test risks were saved by step 13)."""
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    ids = splits.index[splits["split"] == "val"]
    data = pd.read_parquet(FEATURES_PARQUET, filters=[("patient_id", "in", list(ids))])
    if setup == "external":
        data = data[data["hospital"] == "A"]
    out = data[["patient_id", "hour", LABEL]].reset_index(drop=True)
    for model in MODELS:
        booster = load_lgbm(f"{model}_{setup}")
        out[f"score_{model}"] = booster.predict(data[booster.feature_name()])
    return out


def choose(val: pd.DataFrame, model: str) -> dict:
    """The setting of every rule, from validation patients only."""
    cohort = Cohort(val)
    scores = rule_scores(val[f"score_{model}"].to_numpy(), val["patient_id"].to_numpy())
    current, _ = best_threshold(val.assign(s=scores["threshold"]), "s")
    target = cohort.rates(scores["threshold"] >= current)["timely_%"] - MAX_LOSS
    picked = {"current": {"score": "threshold", "threshold": current,
                          "validation": cohort.rates(scores["threshold"] >= current)}}
    for rule in RULES:
        options = []
        for name in [k for k in scores if k.split("_")[0] == rule]:
            for th in np.unique(np.quantile(scores[name], np.linspace(0.5, 0.999, 200))):
                r = cohort.rates(scores[name] >= th)
                if r["timely_%"] >= target:
                    options.append((r["too_early_%"], r["false_alarm_%"], name, float(th), r))
        _, _, name, th, r = min(options, key=lambda o: o[:2])
        picked[rule] = {"score": name, "threshold": th, "validation": r}
    return {"target_timely_%": target, "rules": picked}


def early_ratio(cohort: Cohort, alarm: np.ndarray, rng: np.random.Generator) -> dict:
    """Alarm hours of septic patients long before onset vs. never-septic patients at the same ICU hours."""
    hour = cohort.frame.groupby("patient_id", sort=False).cumcount().to_numpy()
    dt, septic, codes = cohort.scorer.dt, cohort.scorer.septic, cohort.codes
    n_hours = hour.max() + 1
    groups = {"all": septic & (dt < DT_EARLY)}
    groups |= {name: septic & (dt >= lo) & (dt < hi) for name, (lo, hi) in LEADS.items()}

    def estimate(weight):
        def by_hour(rows):
            w = weight[codes[rows]]
            return (np.bincount(hour[rows], weights=w, minlength=n_hours),
                    np.bincount(hour[rows], weights=w * alarm[rows], minlength=n_hours))
        n0, a0 = by_hour(~septic)
        rate0 = np.divide(a0, n0, out=np.full(n_hours, np.nan), where=n0 > 0)
        out = {}
        for name, rows in groups.items():
            n1, a1 = by_hour(rows)
            ok = (n0 > 0) & (n1 > 0)
            out[name] = (a1[ok].sum() / n1[ok].sum(), (n1[ok] * rate0[ok]).sum() / n1[ok].sum())
        return out

    point = estimate(np.ones(cohort.n))
    draws = [estimate(np.bincount(rng.integers(0, cohort.n, cohort.n), minlength=cohort.n)) for _ in range(N_BOOT // 2)]
    result = {}
    for name in groups:
        ratios = np.array([d[name][0] / d[name][1] for d in draws])
        result[name] = {"septic_%": 100 * point[name][0], "never_septic_same_hours_%": 100 * point[name][1],
                        "ratio": point[name][0] / point[name][1],
                        "lower_95": float(np.quantile(ratios, 0.025)), "upper_95": float(np.quantile(ratios, 0.975)),
                        "patients": int(len(np.unique(codes[groups[name]])))}
    return result


def evaluate(test: pd.DataFrame, model: str, chosen: dict) -> dict:
    cohort = Cohort(test)
    scores = rule_scores(test[f"score_{model}"].to_numpy(), test["patient_id"].to_numpy())
    alarms = {rule: scores[c["score"]] >= c["threshold"] for rule, c in chosen["rules"].items()}
    result = {"rules": {}, "minus_threshold": {}}
    for rule, alarm in alarms.items():
        extra = alarm_summary(test.assign(p=alarm), "p")
        result["rules"][rule] = cohort.rates(alarm) | {"utility": cohort.scorer(alarm),
                                                       "new_alarms_per_day": extra["new_alarms_per_day"]}
    rng = np.random.default_rng(SEED)
    weights = np.stack([np.bincount(rng.integers(0, cohort.n, cohort.n), minlength=cohort.n) for _ in range(N_BOOT)])
    base = cohort.flags(alarms["threshold"])
    for rule in [r for r in alarms if r != "threshold"]:
        result["minus_threshold"][rule] = {}
        for key, value in cohort.flags(alarms[rule]).items():
            who = ~cohort.septic if key == "false_alarm" else cohort.septic
            d = 100 * (value[who].astype(float) - base[key][who])
            draws = weights[:, who] @ d / weights[:, who].sum(1)
            result["minus_threshold"][rule][f"{key}_%"] = {
                "diff": float(d.mean()), "lower_95": float(np.quantile(draws, 0.025)),
                "upper_95": float(np.quantile(draws, 0.975))}
    result["early_ratio"] = early_ratio(cohort, alarms["current"], np.random.default_rng(SEED))
    return result


def report(out: dict) -> None:
    """Written after the results."""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true", help="choose the settings on validation patients and stop")
    parser.add_argument("--report-only", action="store_true", help="rebuild the report from the saved results")
    args = parser.parse_args()
    if args.report_only:
        report(json.loads(RESULTS_JSON.read_text(encoding="utf-8")))
        return
    out = {}
    for setup in SETUPS:
        val = validation_risk(setup)
        out[setup] = {model: {"chosen": choose(val, model)} for model in MODELS}
        for model in MODELS:
            print(setup, model, f"target {out[setup][model]['chosen']['target_timely_%']:.1f}")
            for rule, c in out[setup][model]["chosen"]["rules"].items():
                print(f"  {rule:10s} {c['score']:10s} {c['threshold']:.4f}", {k: round(v, 1) for k, v in c["validation"].items()})
    if args.select_only:
        return
    for setup in SETUPS:
        test = pd.read_parquet(RESULTS_DIR / f"06_predictions_{setup}.parquet")
        for model in MODELS:
            out[setup][model] |= evaluate(test, model, out[setup][model]["chosen"])
    RESULTS_JSON.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    report(out)


if __name__ == "__main__":
    main()
