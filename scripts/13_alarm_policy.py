"""Alarm burden: can the same risk score give fewer and more meaningful alarms?

Alarm rules (all use past hours only):
  ham          risk >= threshold                                   (raw score)
  ort3         mean risk of the last 3 hours >= threshold          (smooths one-hour spikes)
  ust_uste2    risk >= threshold for 2 hours in a row
  ust_uste3    risk >= threshold for 3 hours in a row

For each rule the threshold is chosen on the validation set by utility. Operating points chosen on the validation
set as "at most X% of non-septic patients get a false alarm" are reported too.

Models: lgbm (all features) and lgbm_no_time (no ICULOS and no measurement counts; see 06_explainability.md)

The rule keys (ham, ort3, ...) and metric keys in the result files are kept as they are, because the dashboard and
later scripts read them; the report shows English names.

Output: reports/07_alarm_burden.md, reports/figures/alarm_tradeoff.png, reports/results/06_alarm_policies.json,
        reports/results/06_predictions_{internal,external}.parquet (test predictions of both models, for the dashboard)
Run:  python scripts/13_alarm_policy.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import UtilityScorer, alarm_summary, best_threshold
from sepsisai.modeling import load_lgbm

RESULTS_DIR = REPORTS_DIR / "results"
MODELS = {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)"}
POLICIES = {"raw": "Raw score", "avg3": "3-hour average", "consec2": "2 hours in a row",
            "consec3": "3 hours in a row"}
SETUPS = {"internal": "Internal test", "external": "A → B"}
FALSE_ALARM_TARGETS = [10, 20]
# Metric keys in the result file -> report
METRICS = {"utility": "utility", "timely_%": "caught_on_time_%",
           "too_early_%": "first_alarm_too_early_%", "false_alarm_%": "false_alarm_patients_%",
           "new_alarms_per_day": "new_alarms_per_day", "alarm_hours_per_day": "alarm_hours_per_day"}


def policy_scores(score: pd.Series, pid: pd.Series) -> dict[str, np.ndarray]:
    g = score.groupby(pid.to_numpy(), sort=False)
    roll = lambda k, how, mp: getattr(g.rolling(k, min_periods=mp), how)().reset_index(level=0, drop=True)  # noqa: E731
    return {
        "raw": score.to_numpy(),
        "avg3": roll(3, "mean", 1).sort_index().to_numpy(),
        "consec2": roll(2, "min", 2).sort_index().fillna(0).to_numpy(),
        "consec3": roll(3, "min", 3).sort_index().fillna(0).to_numpy(),
    }


def threshold_for_false_alarms(df: pd.DataFrame, score: np.ndarray, target: float) -> float:
    """On the validation set, the lowest threshold that keeps the share of patients with a false alarm below the target."""
    for th in np.quantile(score, np.linspace(0.80, 0.9995, 120)):
        m = alarm_summary(df.assign(p=score >= th), "p")
        if m["false_alarm_%"] <= target:
            return float(th)
    return float(score.max())


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    data = pd.read_parquet(FEATURES_PARQUET)
    split = data["patient_id"].map(splits["split"])
    hosp = data["hospital"]
    rows = {
        "internal": (split == "val", split == "test"),
        "external": ((hosp == "A") & (split == "val"), hosp == "B"),
    }

    results, curves = [], {}
    for setup, (va, te) in rows.items():
        val = data.loc[va, ["patient_id", LABEL]].reset_index(drop=True)
        test = data.loc[te, ["patient_id", LABEL]].reset_index(drop=True)
        test_scorer = UtilityScorer(test)
        saved = data.loc[te, ["patient_id", "hour", LABEL]].reset_index(drop=True)
        for model in MODELS:
            booster = load_lgbm(f"{model}_{setup}")
            cols = booster.feature_name()
            s_val = policy_scores(pd.Series(booster.predict(data.loc[va, cols])), val["patient_id"])
            s_test = policy_scores(pd.Series(booster.predict(data.loc[te, cols])), test["patient_id"])

            def record(policy, rule, th, s_test=s_test, setup=setup, model=model, test=test, test_scorer=test_scorer):
                pred = s_test[policy] >= th
                results.append({"setup": setup, "model": model, "policy": policy, "rule": rule, "threshold": th,
                                "utility": test_scorer(pred), **alarm_summary(test.assign(p=pred), "p")})

            for policy in POLICIES:
                th, _ = best_threshold(val.assign(s=s_val[policy]), "s")
                record(policy, "best_utility", th)
                if policy == "raw":  # for the dashboard
                    saved[f"score_{model}"], saved[f"threshold_{model}"] = s_test["raw"], th
            for target in FALSE_ALARM_TARGETS:
                record("raw", f"false_alarm<={target}%", threshold_for_false_alarms(val, s_val["raw"], target))

            if setup == "internal":  # descriptive curve: threshold sweep on the test set
                pts = []
                for th in np.quantile(s_test["raw"], np.linspace(0.5, 0.999, 40)):
                    pred = s_test["raw"] >= th
                    m = alarm_summary(test.assign(p=pred), "p")
                    pts.append((m["false_alarm_%"], m["timely_%"], test_scorer(pred)))
                curves[model] = np.array(pts)
            print(f"{setup} {model} done", flush=True)
        saved.to_parquet(RESULTS_DIR / f"06_predictions_{setup}.parquet", index=False)

    res = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "06_alarm_policies.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")

    # Curve: % of patients with a false alarm → % of septic patients caught on time
    fig, ax = plt.subplots(figsize=(7, 5))
    for (model, pts), color in zip(curves.items(), ["#2980b9", "#c0392b"]):
        ax.plot(pts[:, 0], pts[:, 1], color=color, label=MODELS[model])
        best = res.query("setup == 'internal' and model == @model and policy == 'raw' and rule == 'best_utility'")
        ax.scatter(best["false_alarm_%"], best["timely_%"], color=color, s=60, zorder=3,
                   edgecolor="black", label=f"{MODELS[model]}: threshold chosen by utility")
    ax.set(xlabel="Patients with a false alarm (of non-septic patients, %)",
           ylabel="Septic patients caught on time (%)",
           title="Alarm trade-off (internal test): each point is a different threshold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "alarm_tradeoff.png", dpi=130)
    plt.close(fig)

    def policy_table(setup: str) -> str:
        t = res.query("setup == @setup and rule == 'best_utility'").copy()
        t["rule"] = t["model"].map(MODELS) + " · " + t["policy"].map(POLICIES)
        return t.set_index("rule")[list(METRICS)].rename(columns=METRICS).round(3).to_markdown()

    def op_table(setup: str) -> str:
        t = res.query("setup == @setup and policy == 'raw'").copy()
        t["operating point"] = t["model"].map(MODELS) + " · " + t["rule"].map(
            lambda r: "by utility" if r == "best_utility" else r.replace("false_alarm<=", "false alarms ≤ "))
        return t.set_index("operating point")[list(METRICS)].rename(columns=METRICS).round(3).to_markdown()

    q = lambda setup, model, policy, rule="best_utility": res.query(  # noqa: E731
        "setup == @setup and model == @model and policy == @policy and rule == @rule").iloc[0]
    base, p3, avg3 = q("internal", "lgbm", "raw"), q("internal", "lgbm", "consec3"), q("internal", "lgbm", "avg3")
    ext, ext_nt = q("external", "lgbm", "raw"), q("external", "lgbm_no_time", "raw")
    ext_fa10 = q("external", "lgbm", "raw", "false_alarm<=10%")
    fa10 = q("internal", "lgbm", "raw", "false_alarm<=10%")
    nt = q("internal", "lgbm_no_time", "raw")

    lines = [
        "# 7. Alarm Burden",
        "",
        "The utility score counts every hour separately and barely penalizes false alarms. In the clinic what "
        "matters is **how many patients are caught on time** and **how many times an alarm goes off for nothing**. "
        "Metrics:",
        "",
        "- `caught_on_time_%`: septic patients with at least one alarm in the ideal window (12 h before sepsis → "
        "3 h after)",
        "- `first_alarm_too_early_%`: septic patients whose first alarm comes more than 12 hours early",
        "- `false_alarm_patients_%`: non-septic patients with at least one alarm",
        "- `new_alarms_per_day`: newly starting alarms per patient-day (the number of alarms a nurse hears)",
        "- `alarm_hours_per_day`: hours spent in alarm per patient-day",
        "",
        "## Alarm rules (threshold: by utility on the validation set)",
        "",
        "### Internal test",
        "",
        policy_table("internal"),
        "",
        "### A → B",
        "",
        policy_table("external"),
        "",
        "## Operating points: limiting false alarms",
        "",
        "The threshold was chosen on the validation set so that \"at most 10% / 20% of non-septic patients get a "
        "false alarm\".",
        "",
        "### Internal test",
        "",
        op_table("internal"),
        "",
        "### A → B",
        "",
        op_table("external"),
        "",
        "![](figures/alarm_tradeoff.png)",
        "",
        "## Interpretation",
        "",
        f"1. **The threshold chosen by utility gives many alarms.** With the full model "
        f"{base['false_alarm_%']:.0f}% of non-septic patients get at least one false alarm; "
        f"{base['new_alarms_per_day']:.1f} new alarms go off per patient-day.",
        f"2. **The best balance is the \"3-hour average\" rule.** New alarms (per patient-day) "
        f"{base['new_alarms_per_day']:.2f} → {avg3['new_alarms_per_day']:.2f} "
        f"({100 * (1 - avg3['new_alarms_per_day'] / base['new_alarms_per_day']):.0f}% fewer), with almost the same "
        f"utility ({base['utility']:.3f} → {avg3['utility']:.3f}). \"3 hours in a row\" cuts alarms a little more "
        f"({p3['new_alarms_per_day']:.2f}) but costs more utility ({p3['utility']:.3f}). Smoothing one-hour spikes "
        "merges alarms that would otherwise switch on and off.",
        f"3. **For more than half of septic patients the first alarm is very early** "
        f"({base['too_early_%']:.0f}%: more than 12 hours before sepsis). Some of these patients may "
        "already be seriously ill, but in the clinic \"an alarm 12+ hours early\" rarely leads to action. No simple "
        "rule fixes this; better timing needs improvements in the model itself. [Report 24](24_early_alarms.md) looks at these "
        "alarms in detail.",
        f"4. **Thresholds shift again on hospital B.** The threshold chosen on A as \"false alarms ≤ 10%\" gives "
        f"{ext_fa10['false_alarm_%']:.1f}% false alarms on B, but on-time detection falls to "
        f"{ext_fa10['timely_%']:.0f}%. The model without time features gives fewer false alarms on B "
        f"({ext_nt['false_alarm_%']:.0f}%; full model {ext['false_alarm_%']:.0f}%). In real use the "
        "threshold has to be re-tuned in every hospital.",
        f"5. **Limiting false alarms to 10%:** septic patients caught on time "
        f"{base['timely_%']:.0f}% → {fa10['timely_%']:.0f}%, utility "
        f"{fa10['utility']:.3f}. Which point to pick is a clinical decision: the cost of a missed sepsis against "
        "the cost of alarm fatigue.",
        f"6. **The model without time features** catches {nt['timely_%']:.0f}% on time and gives "
        f"{nt['false_alarm_%']:.0f}% false alarms at the threshold chosen by utility. Because its alarm "
        "reasons are clinically more meaningful (see 06_explainability.md), the dashboard shows both models.",
        "",
    ]
    (REPORTS_DIR / "07_alarm_burden.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
