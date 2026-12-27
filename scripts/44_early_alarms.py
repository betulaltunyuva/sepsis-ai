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

Added after seeing the results: main comparison 1 turned out to be diluted by the shortcut after all. From hour 60 on the
model alarms on almost everyone still recorded, septic or not, which pulls the ratio towards 1. The report therefore also
gives the ratio on the first 48 ICU hours (FIRST), marked as added later, and the alarm share by ICU hour (BANDS).

Output: reports/24_early_alarms.md, reports/figures/early_alarms.png, reports/results/24_early_alarms.json
Run:  python scripts/44_early_alarms.py [--select-only | --report-only]   (~2 min; after step 13)
"""

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.metrics import DT_EARLY, UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import load_lgbm
from sepsisai.stats import holm, interval_p

RESULTS_DIR = REPORTS_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "24_early_alarms.json"
MODELS = {"lgbm": "Main model", "lgbm_no_time": "Without time features"}
SETUPS = {"internal": "Internal test", "external": "A → B"}
RULES = {"threshold": "Higher threshold", "avg3": "3-hour average", "avg6": "6-hour average",
         "consec3": "3 hours in a row", "rise": "Rise over own average"}
RATIOS = [1.25, 1.5, 2.0, 3.0]
MAX_LOSS = 5.0                       # points of "caught on time" every rule may give up, on validation
LEADS = {"12-24 h before": (-24, -12), "24-48 h before": (-48, -24), "over 48 h before": (-np.inf, -48)}
FIRST = 48                           # ICU hours of the check added after the results
BANDS = {"0–23": (0, 24), "24–47": (24, 48), "48–59": (48, 60), "60 and later": (60, np.inf)}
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
        self.hour = self.frame.groupby("patient_id", sort=False).cumcount().to_numpy()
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


def early_ratio(cohort: Cohort, alarm: np.ndarray, rng: np.random.Generator, max_hour: float = np.inf) -> dict:
    """Alarm hours of septic patients long before onset vs. never-septic patients at the same ICU hours (< max_hour)."""
    keep = cohort.hour < max_hour
    hour, alarm, codes = cohort.hour[keep], alarm[keep], cohort.codes[keep]
    dt, septic = cohort.scorer.dt[keep], cohort.scorer.septic[keep]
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


def by_icu_hour(cohort: Cohort, alarm: np.ndarray) -> dict:
    """Alarm shares by ICU hour, and when the too-early first alarms begin."""
    first = pd.Series(np.where(alarm & cohort.early, cohort.hour, np.nan)).groupby(cohort.codes).min().dropna()
    out = {}
    for name, (lo, hi) in BANDS.items():
        rows = (cohort.hour >= lo) & (cohort.hour < hi)
        never = rows & ~cohort.scorer.septic
        out[name] = {"will_develop_sepsis_%": 100 * alarm[rows & cohort.early].mean(),
                     "never_septic_%": 100 * alarm[never].mean(),
                     "never_septic_patients": int(len(np.unique(cohort.codes[never]))),
                     "too_early_first_alarms_%": 100 * float(((first >= lo) & (first < hi)).mean())}
    return out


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
    result["early_ratio_first_48h"] = early_ratio(cohort, alarms["current"], np.random.default_rng(SEED), FIRST)
    result["by_icu_hour"] = by_icu_hour(cohort, alarms["current"])
    return result


def figure(out: dict) -> None:
    surface, ink, muted, orange = "#fcfcfb", "#0b0b0b", "#52514e", "#eb6834"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), facecolor=surface, width_ratios=[1, 1, 1.25])
    axes[1].sharey(axes[0])
    titles = {"internal": "Hospitals it learned from", "external": "New hospital (A → B)"}
    order = list(LEADS)[::-1]
    for ax, (setup, title) in zip(axes, titles.items()):
        ratio = out[setup]["lgbm"]["early_ratio_first_48h"]
        for key, color, label in [("never_septic_same_hours_%", muted, "never septic, same ICU hours"),
                                  ("septic_%", orange, "will develop sepsis")]:
            ax.plot(range(3), [ratio[k][key] for k in order], color=color, marker="o", ms=7, lw=2, label=label)
        ax.set_xticks(range(3), ["over 48", "24–48", "12–24"])
        ax.set_xlabel("hours before sepsis", color=muted)
        ax.set_xlim(-0.3, 2.3)
        ax.set_ylim(0, 36)
        ax.set_title(f"{title}: {ratio['all']['ratio']:.2f}×", loc="left", fontsize=11, color=ink)
        ax.grid(axis="y", color="#e6e6e3")
    axes[0].set_ylabel("hours with an alarm (%), first 48 ICU hours", color=muted)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, 0.62))
    ax, rules = axes[2], [r for r in RULES if r != "threshold"][::-1]
    for y, rule in enumerate(rules):
        d = out["internal"]["lgbm"]["minus_threshold"][rule]["too_early_%"]
        ax.plot([d["lower_95"], d["upper_95"]], [y, y], color=ink, lw=2)
        ax.scatter(d["diff"], y, color=ink, s=45, zorder=3)
    ax.axvline(0, color=muted, lw=1)
    ax.set_yticks(range(len(rules)), [RULES[r] for r in rules])
    ax.set_ylim(-0.6, len(rules) - 0.4)
    ax.set_xlabel("too-early first alarms vs. a higher threshold (points)\n← fewer · more →", color=muted)
    ax.set_title("Rules, hospitals it learned from", loc="left", fontsize=11, color=ink)
    ax.grid(axis="x", color="#e6e6e3")
    for ax in axes:
        ax.set_facecolor(surface)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIGURES_DIR / "early_alarms.png", dpi=150, facecolor=surface)
    plt.close(fig)


def adjusted_p(out: dict) -> dict:
    """Holm over the overall ratios (on the log scale) and all rule differences of this report."""
    rows = {}
    for setup in SETUPS:
        for model in MODELS:
            for kind in ("early_ratio", "early_ratio_first_48h"):
                r = out[setup][model][kind]["all"]
                rows[setup, model, kind] = [float(np.log(r[k])) for k in ("ratio", "lower_95", "upper_95")]
            for rule, by_metric in out[setup][model]["minus_threshold"].items():
                if rule != "current":
                    for metric, d in by_metric.items():
                        rows[setup, model, rule, metric] = [d[k] for k in ("diff", "lower_95", "upper_95")]
    return dict(zip(rows, holm(interval_p(*zip(*rows.values())))))


def report(out: dict) -> None:
    p = adjusted_p(out)

    def show_p(key):
        return "adjusted p " + ("<0.001" if p[key] < 0.001 else f"{p[key]:.3f}")

    def ratio(setup, model, kind="early_ratio_first_48h"):
        r = out[setup][model][kind]["all"]
        return f"{r['ratio']:.2f} [{r['lower_95']:.2f}, {r['upper_95']:.2f}]"

    def diff(setup, model, rule, metric):
        d = out[setup][model]["minus_threshold"][rule][metric]
        return f"{d['diff']:+.1f} [{d['lower_95']:+.1f}, {d['upper_95']:+.1f}]"

    ratios = ["| Test set | Model | All hours (planned) | First 48 ICU hours (added later) | " + " | ".join(LEADS) + " |",
              "|---|---|:---:|:---:|" + ":---:|" * len(LEADS)]
    bands = ["| Test set | ICU hour | Will develop sepsis: hours with an alarm | Never septic: hours with an alarm | "
             "Never-septic patients still there | Too-early first alarms that begin here |", "|---|---|:---:|:---:|:---:|:---:|"]
    for setup, setup_name in SETUPS.items():
        for band, b in out[setup]["lgbm"]["by_icu_hour"].items():
            bands.append(f"| {setup_name} | {band} | {b['will_develop_sepsis_%']:.0f}% | {b['never_septic_%']:.0f}% | "
                         f"{b['never_septic_patients']:,} | {b['too_early_first_alarms_%']:.0f}% |")
    rates = ["| Test set | Model | Rule | Caught on time | First alarm too early | False alarm | New alarms per day | Utility |",
             "|---|---|---|:---:|:---:|:---:|:---:|:---:|"]
    diffs = ["| Test set | Model | Rule | Caught on time | First alarm too early | False alarm |", "|---|---|---|:---:|:---:|:---:|"]
    for setup, setup_name in SETUPS.items():
        for model, model_name in MODELS.items():
            res = out[setup][model]
            ratios.append(f"| {setup_name} | {model_name} | {ratio(setup, model, 'early_ratio')} | **{ratio(setup, model)}** | "
                          + " | ".join(f"{res['early_ratio_first_48h'][k]['ratio']:.2f}" for k in LEADS) + " |")
            for rule, name in ({"current": "Current alarm"} | RULES).items():
                r = res["rules"][rule]
                rates.append(f"| {setup_name} | {model_name} | {name} | {r['timely_%']:.0f}% | {r['too_early_%']:.0f}% | "
                             f"{r['false_alarm_%']:.0f}% | {r['new_alarms_per_day']:.2f} | {r['utility']:.3f} |")
                if rule not in ("current", "threshold"):
                    diffs.append(f"| {setup_name} | {model_name} | {name} | " + " | ".join(
                        diff(setup, model, rule, m) + ("\\*" if p[setup, model, rule, m] < 0.05 else "")
                        for m in ("timely_%", "too_early_%", "false_alarm_%")) + " |")
    home, new = (out[s]["lgbm"]["early_ratio_first_48h"] for s in SETUPS)
    late, late_new = (out[s]["lgbm"]["by_icu_hour"]["60 and later"] for s in SETUPS)
    first_day = [out[s]["lgbm"]["by_icu_hour"]["0–23"]["too_early_first_alarms_%"] for s in SETUPS]
    base, high = (out["internal"]["lgbm"]["rules"][r] for r in ("current", "threshold"))
    leads = [r[k]["ratio"] for r in (home, new) for k in LEADS]
    # The sentences below must still be true if the numbers change
    assert all(p[s, m, "early_ratio_first_48h"] < 0.001 for s in SETUPS for m in MODELS)
    assert max(leads[:3]) / min(leads[:3]) < 1.15 and leads[3] < leads[5] and p["internal", "lgbm", "rise", "too_early_%"] > 0.05
    assert all(p[s, m, "rise", "too_early_%"] < 0.05 and out[s][m]["minus_threshold"]["rise"]["too_early_%"]["diff"] > 0
               for s in SETUPS for m in MODELS if (s, m) != ("internal", "lgbm"))
    assert out["internal"]["lgbm"]["minus_threshold"]["rise"]["too_early_%"]["lower_95"] > 0
    consec = [out[s][m]["minus_threshold"]["consec3"]["too_early_%"]["diff"] for s in SETUPS for m in MODELS]
    assert max(consec) < 0

    lines = [
        "# 24. Alarms That Come Too Early",
        "",
        "## Question",
        "",
        "For 57% of septic patients the first alarm comes more than 12 hours before onset (report 7). What are these alarms, "
        "and can a rule remove them better than simply raising the alarm threshold?",
        "",
        "## Method",
        "",
        "- **Models:** the main model and the model without time features, as they are. Nothing was trained.",
        "- **What they are:** among patients who will develop sepsis, the share of hours with an alarm more than 12 hours "
        "before onset, compared with patients who never develop sepsis **at the same hour in the ICU**. A ratio of 1 means "
        "ordinary false alarms.",
        f"- **Rules:** every rule was allowed to lose up to {MAX_LOSS:.0f} points of \"caught on time\" on the validation "
        "patients, and the setting with the fewest too-early first alarms was kept. The reference is the current alarm with a "
        "higher threshold, which got the same allowance.",
        "- **Decided in advance:** the plan and the two main comparisons were committed before the test patients were "
        "scored (commit `a7d946a`): the ratio, and the \"rise\" rule against the higher threshold, both for the main model on "
        "the internal test set.",
        f"- **Added after the results:** the same ratio on the first {FIRST} ICU hours. The planned ratio over all hours was "
        "diluted by the record-length shortcut (see below), which we had not foreseen.",
        f"- **Statistics:** patient-level bootstrap; Holm's correction over all {len(p)} comparisons here.",
        "",
        "![Early alarms compared with never-septic patients, and the rules](figures/early_alarms.png)",
        "",
        "## What are the early alarms?",
        "",
        "How many times as often patients who will develop sepsis are in alarm, more than 12 hours before onset, as "
        "never-septic patients at the same ICU hour (95% interval). The last three columns split the first 48 ICU hours by "
        "time to onset.",
        "",
        *ratios,
        "",
        "Why the two columns differ: from hour 60 on the main model alarms on almost everyone who is still recorded.",
        "",
        *bands,
        "",
        "## Can a rule remove them?",
        "",
        *rates,
        "",
        "### Difference from the higher threshold (points, 95% interval; \\* holds after correction)",
        "",
        *diffs,
        "",
        "## Findings",
        "",
        f"1. **Early alarms are mostly not random.** In the first 48 ICU hours, patients who will develop sepsis are in alarm "
        f"{home['all']['septic_%']:.0f}% of the hours, never-septic patients {home['all']['never_septic_same_hours_%']:.0f}% at "
        f"the same hours: {ratio('internal', 'lgbm')} times as often. In a new hospital the signal is weaker but still there: "
        f"{ratio('external', 'lgbm')} times. Both hold after correction.",
        f"2. **But they do not announce that sepsis is near.** A warning would grow stronger as onset approaches. At home the "
        f"ratio is about the same 12–24 hours before onset ({home['12-24 h before']['ratio']:.1f}) and more than 48 hours "
        f"before ({home['over 48 h before']['ratio']:.1f}); in the new hospital it is even slightly lower "
        f"({new['12-24 h before']['ratio']:.1f} and {new['over 48 h before']['ratio']:.1f}). The model seems to recognize "
        "patients who are sicker in general, not the coming event. In line with this, most too-early first alarms begin on the "
        f"first day in the ICU ({first_day[0]:.0f}% at home, {first_day[1]:.0f}% in the new hospital). (Descriptive; not one of "
        "the planned comparisons.)",
        f"3. **After hour 60 the alarm says almost nothing.** It is on in {late['will_develop_sepsis_%']:.0f}% of the hours of patients "
        f"who will develop sepsis and in {late['never_septic_%']:.0f}% of those who never will; in the new hospital "
        f"{late_new['will_develop_sepsis_%']:.0f}% and {late_new['never_septic_%']:.0f}%. This is the record-length shortcut. It "
        f"pulled the planned ratio down to {ratio('internal', 'lgbm', 'early_ratio')} at home and "
        f"{ratio('external', 'lgbm', 'early_ratio')} in the new hospital; read alone, these would wrongly suggest that early "
        "alarms are nearly random.",
        f"4. **The planned rule failed.** Asking for a rise over the patient's own average does not give fewer too-early first "
        f"alarms than a higher threshold ({diff('internal', 'lgbm', 'rise', 'too_early_%')} points, "
        f"{show_p(('internal', 'lgbm', 'rise', 'too_early_%'))}). In the other three comparisons it gives more, also after "
        "correction. This fits finding 2: there is no rise to wait for.",
        f"5. **No rule changes the picture.** \"3 hours in a row\" does best, "
        f"{abs(max(consec)):.0f}–{abs(min(consec)):.0f} points fewer than the higher threshold, but on hospital B it also "
        f"misses more patients ({diff('external', 'lgbm', 'consec3', 'timely_%')} points). Even the higher threshold only moves "
        f"too-early first alarms from {base['too_early_%']:.0f}% to {high['too_early_%']:.0f}%, while patients caught on time "
        f"fall from {base['timely_%']:.0f}% to {high['timely_%']:.0f}%.",
        "",
        "**In practice:** an alarm of this model should be read as \"this patient is at higher risk\", not as \"sepsis will "
        "start within hours\". A rule on top of the model does not improve the timing, and a small trial found only a weak timing "
        "signal in the records themselves ([report 25](25_timing_signal.md)).",
        "",
        "## Limits",
        "",
        "- Patients who develop sepsis later are, by definition, still in the ICU for at least 12 more hours, and long stays "
        "go with severe illness. The comparison holds the hour fixed, not the severity, the hospital or the type of ICU.",
        "- The first-48-hours ratio was added after the planned one had been seen. It uses the project's usual limit against the "
        "shortcut (report 9), not one chosen for this result.",
        "- Different patients contribute to each time-to-onset column, so the columns are not a course over time.",
        "- \"Too early\" follows the challenge's 12-hour window. Whether an earlier alarm could help was not studied.",
        "- Sepsis onset was derived from the records afterwards; an infection may have started earlier than its label.",
        "- The rules were compared at one level of missed patients (5 points); other levels may differ.",
        "",
    ]
    (REPORTS_DIR / "24_early_alarms.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)), encoding="utf-8")
    figure(out)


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
