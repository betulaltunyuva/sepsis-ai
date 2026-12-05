"""Final report: brings together the results of all earlier stages with confidence intervals.

Output: reports/08_results.md
Run:  python scripts/15_final_report.py   (after 14_robustness.py)
"""

import json

import pandas as pd

from sepsisai.config import REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"lgbm": "LightGBM", "lgbm_no_time": "LightGBM (no time features)", "gru": "GRU",
         "transformer": "Causal Transformer", "sirs": "SIRS (clinical rule)", "logreg": "Logistic regression"}
TESTS = {"internal": "Internal", "same_hospital": "A → A", "external": "A → B"}
# Column names in the result files (sepsisai.stats) -> report
COLS = {"diff": "difference", "lower_95": "lower_95%", "upper_95": "upper_95%", "P(diff<=0)": "P(diff<=0)"}


def ci(row) -> str:
    return f"{row['utility']:.3f} [{row['lower_95']:.3f}, {row['upper_95']:.3f}]"


def verdict(c: dict) -> str:
    if c["lower_95"] > 0:
        return "significantly better"
    if c["upper_95"] < 0:
        return "significantly worse"
    return "not distinguishable (interval includes 0)"


def main() -> None:
    rob = json.loads((RESULTS_DIR / "08_robustness.json").read_text(encoding="utf-8"))
    iv = pd.DataFrame(rob["intervals"])
    cmp_ = pd.DataFrame(rob["comparisons"])
    seeds = pd.DataFrame(rob["seeds"])
    drops = pd.DataFrame(rob["hospital_drop"]).set_index("model")
    drop_cmp = pd.DataFrame(rob["hospital_drop_compare"])
    base = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))

    # Main table: utility [95% CI]
    main_tbl = iv.assign(value=iv.apply(ci, axis=1)).pivot(index="model", columns="test", values="value")
    main_tbl = main_tbl.reindex(index=["lgbm", "lgbm_no_time", "transformer", "gru"], columns=list(TESTS))
    ref = base[base["model"].isin(["sirs", "logreg"])].pivot(index="model", columns="setup", values="utility")
    ref = ref.reindex(columns=list(TESTS)).map(lambda v: f"{v:.3f}")
    main_tbl = pd.concat([main_tbl, ref.reindex(["logreg", "sirs"])])
    main_tbl.index = [NAMES[m] for m in main_tbl.index]
    main_tbl.columns = [TESTS[c] for c in main_tbl.columns]

    # Comparisons
    c = cmp_.copy()
    c["comparison"] = c["a"].map(NAMES) + " − " + c["b"].map(NAMES)
    c["test"] = c["test"].map(TESTS)
    c["result"] = c.apply(lambda r: verdict(r), axis=1)
    keep = [("lgbm", "lgbm_no_time"), ("transformer", "lgbm"), ("transformer", "gru")]
    c = c[[(a, b) in keep for a, b in zip(cmp_["a"], cmp_["b"])]]
    cmp_tbl = c[["test", "comparison", "diff", "lower_95", "upper_95", "P(diff<=0)", "result"]].rename(columns=COLS)

    # Seed variability
    sd = seeds[seeds["test"].isin(["same_hospital", "external"])]
    seed_tbl = sd.groupby(["test", "model"])["utility"].agg(["count", "mean", "std", "min", "max"])
    seed_tbl = seed_tbl.rename(columns={"count": "seeds"}).reset_index()
    seed_tbl["test"] = seed_tbl["test"].map(TESTS)
    seed_tbl["model"] = seed_tbl["model"].map(NAMES)
    seed_tbl = seed_tbl.sort_values(["test", "mean"], ascending=[True, False]).round(3)

    drop_tbl = drops.rename(index=NAMES).rename(columns={"drop": "drop", **COLS}).round(3)
    dc = drop_cmp.assign(comparison=drop_cmp["a"].map(NAMES) + " − " + drop_cmp["b"].map(NAMES))
    dc["result"] = dc.apply(lambda r: "significant" if r["lower_95"] > 0 or r["upper_95"] < 0 else "not distinguishable",
                            axis=1)
    dc_tbl = dc.set_index("comparison")[["diff", "lower_95", "upper_95", "P(diff<=0)", "result"]].rename(columns=COLS)
    dc_tbl = dc_tbl.round(3)

    get = lambda t, a, b: cmp_.query("test == @t and a == @a and b == @b").iloc[0]  # noqa: E731
    seed_stats = seeds.query("test == 'external'").groupby("model")["utility"].agg(["mean", "std"])
    tl_b, tl_a = get("external", "transformer", "lgbm"), get("same_hospital", "transformer", "lgbm")
    nt_int = get("internal", "lgbm", "lgbm_no_time")
    u = lambda t, m: iv.query("test == @t and model == @m")["utility"].iloc[0]  # noqa: E731
    sb = lambda m: seeds.query("test == 'external' and model == @m")["utility"]  # noqa: E731
    dlt = dc.query("a == 'lgbm' and b == 'transformer'").iloc[0]
    sirs_int = base.query("setup == 'internal' and model == 'sirs'")["utility"].iloc[0]

    lines = [
        "# 8. Results",
        "",
        "## Summary",
        "",
        "Models that predict sepsis hours before the clinical diagnosis were built on ~40,000 ICU patients from the "
        "PhysioNet 2019 data and evaluated with the challenge's official *utility* score on patient-level splits. "
        f"On test patients from the same hospitals the best model is LightGBM (utility {u('internal', 'lgbm'):.3f}); "
        f"the SIRS clinical rule scores {sirs_int:.3f}. "
        "When the model is trained on hospital A only and tested on hospital B, the score drops sharply "
        f"(LightGBM {u('same_hospital', 'lgbm'):.3f} → {u('external', 'lgbm'):.3f}).",
        "",
        "## Main results: utility [95% confidence interval]",
        "",
        f"Confidence intervals come from {rob['n_boot']} patient-level bootstrap samples (seed-42 models). "
        "Logistic regression and SIRS are given as point estimates only.",
        "",
        main_tbl.fillna("–").to_markdown(),
        "",
        "## Model comparisons (paired bootstrap)",
        "",
        "Difference > 0: the first model is better. `P(diff<=0)`: share of bootstrap samples in which the first "
        "model is not better.",
        "",
        cmp_tbl.round(3).to_markdown(index=False),
        "",
        "## Loss when the hospital changes (A → A minus A → B)",
        "",
        drop_tbl.to_markdown(),
        "",
        "Difference between the losses:",
        "",
        dc_tbl.to_markdown(),
        "",
        "## Seed variability",
        "",
        "The models trained on hospital A were retrained with different random seeds (GRU with seed 42 only):",
        "",
        seed_tbl.to_markdown(index=False),
        "",
        "## Key findings",
        "",
        f"1. **LightGBM is the best model in the same hospitals.** {u('internal', 'lgbm'):.3f} on the internal test, "
        f"clearly better than the deep models (Transformer {u('internal', 'transformer'):.3f}, "
        f"GRU {u('internal', 'gru'):.3f}) and the clinical rules. Hand-crafted features are still very valuable "
        "at this data size.",
        f"2. **Is the Transformer better than LightGBM on hospital B?** Difference {tl_b['diff']:+.3f} "
        f"[{tl_b['lower_95']:+.3f}, {tl_b['upper_95']:+.3f}]: **{verdict(tl_b)}**. Across seeds on B the Transformer "
        f"scores {sb('transformer').min():.3f}–{sb('transformer').max():.3f} and LightGBM "
        f"{sb('lgbm').min():.3f}–{sb('lgbm').max():.3f}; seed means are Transformer "
        f"{seed_stats.loc['transformer', 'mean']:.3f} and LightGBM {seed_stats.loc['lgbm', 'mean']:.3f}. "
        "The stage-5 impression that \"the Transformer leads on B\" (0.272 vs. 0.262) was the noise of a single "
        f"seed. On the A test set the difference is {tl_a['diff']:+.3f} ({verdict(tl_a)}).",
        f"3. **The Transformer is more robust to the hospital change and more stable.** Loss when the hospital "
        f"changes: LightGBM {drops.loc['lgbm', 'drop']:.3f}, Transformer {drops.loc['transformer', 'drop']:.3f}; "
        f"difference between the losses {dlt['diff']:+.3f} [{dlt['lower_95']:+.3f}, {dlt['upper_95']:+.3f}] "
        f"({dlt['result']}). But the smaller loss comes from the Transformer starting lower on A: on B the two are "
        "equal. So the Transformer transfers better, but it does not end up beating LightGBM. It is also more "
        f"stable across seeds (std on B {seed_stats.loc['transformer', 'std']:.3f}; "
        f"LightGBM {seed_stats.loc['lgbm', 'std']:.3f}).",
        f"4. **What time features add:** on the internal test, LightGBM − LightGBM without time features = "
        f"{nt_int['diff']:+.3f} [{nt_int['lower_95']:+.3f}, {nt_int['upper_95']:+.3f}] ({verdict(nt_int)}). Part of "
        "this comes from the structure of the dataset: septic patients' records end ~3 hours after onset, and most "
        "patients still in the ICU at late hours are septic (see 06_explainability.md).",
        "5. **Alarm burden:** at the utility-optimal threshold, ~30% of non-septic patients get at least one false "
        "alarm, and more than half of septic patients get their first alarm more than 12 hours early. The "
        "\"3-hour average\" rule cuts new alarms by ~30% at the same score (see 07_alarm_burden.md).",
        "",
        "## Limitations",
        "",
        "- **Two hospitals.** External validation used a single hospital (B); the challenge's hidden third "
        "hospital (C) is not public.",
        "- **Dataset structure.** Because septic patients' records are cut short, features such as hours in the "
        "ICU look more informative than they really are; scores may be optimistic.",
        "- **Label definition.** SepsisLabel was derived by applying the Sepsis-3 criteria retrospectively; the "
        "true clinical time of diagnosis may differ.",
        "- **Limited hyperparameter search.** Models were trained with reasonable defaults; a systematic search "
        "(e.g. Optuna) could raise the scores somewhat.",
        "- **Not prospective.** The model was not tested in a real-time ICU with clinicians.",
        "",
        "## Future work",
        "",
        "- Hospital-specific threshold tuning / calibration and domain adaptation",
        "- An evaluation that is not affected by record truncation (e.g. a fixed observation window)",
        "- A loss function that targets alarm timing directly (to reduce very early alarms)",
        "- External validation on other datasets such as MIMIC-IV / eICU",
        "",
        "## Report index",
        "",
        "| Stage | Report |",
        "|---|---|",
        "| 1 | [Exploratory analysis](01_exploratory_analysis.md) |",
        "| 2 | [Evaluation setup and clinical rules](02_evaluation.md) |",
        "| 3 | [Feature engineering](03_features.md) |",
        "| 4 | [LightGBM and logistic regression](04_models.md) |",
        "| 5 | [GRU and Transformer](05_deep_learning.md) |",
        "| 6 | [Explainability (SHAP)](06_explainability.md) |",
        "| 7 | [Alarm burden](07_alarm_burden.md) |",
        "| 8 | Results (this report) |",
        "",
        "⚠️ This project is for research and teaching only; it must not be used for clinical decisions.",
        "",
    ]
    out = REPORTS_DIR / "08_results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
