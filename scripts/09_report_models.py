"""Builds the stage-4 report from the outputs of 08_train_models.py (without retraining).

Output: reports/04_models.md + reports/figures/feature_importance.png
Run:  python scripts/09_report_models.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {
    "sirs": "SIRS (clinical rule)",
    "logreg": "Logistic regression",
    "lgbm": "LightGBM",
    "lgbm_no_time": "LightGBM (no time features)",
}
# Column names in the result file -> report
COLS = {"utility": "utility", "auroc": "auroc", "auprc": "auprc", "alarm_rate_%": "alarm_rate_%",
        "alarm_hours_per_patient_day": "alarm_hours_per_patient_day", "threshold": "threshold"}


def table(results: pd.DataFrame, setup: str) -> str:
    t = results[results["setup"] == setup].set_index("model").loc[list(NAMES), list(COLS)].rename(columns=COLS)
    t.index = [NAMES[m] for m in t.index]
    return t.round(3).to_markdown()


def main() -> None:
    results = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    imp = pd.read_csv(RESULTS_DIR / "04_importance.csv", index_col=0)

    gain = imp["lgbm_internal"].sort_values(ascending=False)
    share = (gain / gain.sum() * 100).round(1)
    top = share.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index[::-1], top.values[::-1], color="#2980b9")
    ax.set(xlabel="Share of total gain (%)", title="LightGBM: the 20 most important features (internal setup)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    time_share = share[[c for c in share.index if c == "ICULOS" or c.endswith("_n")]].sum()
    r = results.set_index(["setup", "model"])
    u = lambda s, m: r.loc[(s, m), "utility"]  # noqa: E731
    alarm = r.loc[("internal", "lgbm"), "alarm_rate_%"]
    alarm_day = r.loc[("internal", "lgbm"), "alarm_hours_per_patient_day"]
    hospital_drop = u("same_hospital", "lgbm") - u("external", "lgbm")
    data_drop = u("internal", "lgbm") - u("same_hospital", "lgbm")

    lines = [
        "# 4. First Models: Logistic Regression and LightGBM",
        "",
        "Thresholds were chosen on the validation set to maximize utility; the tables show results on test sets "
        "that were never touched.",
        "",
        "## Internal test set (both hospitals mixed)",
        "",
        table(results, "internal"),
        "",
        "## Same hospital: train on A, test on A's test patients",
        "",
        table(results, "same_hospital"),
        "",
        "## External validation: train on A, test on hospital B",
        "",
        "This setup uses **the same models** as the previous one; only the test hospital differs.",
        "",
        table(results, "external"),
        "",
        "## Feature importance (LightGBM, internal setup)",
        "",
        "![](figures/feature_importance.png)",
        "",
        f"Share of total gain taken by the features that encode length of stay (ICULOS and the `_n` measurement "
        f"counts): **{time_share:.1f}%**.",
        "",
        top.rename("share_%").to_markdown(),
        "",
        "## Interpretation",
        "",
        f"1. **LightGBM beats the clinical rule by a wide margin.** Internal test utility {u('internal', 'sirs'):.3f} "
        f"→ {u('internal', 'lgbm'):.3f}. Logistic regression scores {u('internal', 'logreg'):.3f}; the gap shows that "
        "non-linear relations and missing-data patterns matter.",
        "2. **The score is high but must be read honestly.** The winning challenge score (~0.36) came from a hidden "
        "test set that also contained a third hospital never seen in training. Our internal test comes from "
        "hospitals seen in training, so a higher score is expected. External validation is the real measure.",
        f"3. **The main cause of the drop is the hospital change.** The same A model scores "
        f"{u('same_hospital', 'lgbm'):.3f} on A's test patients and {u('external', 'lgbm'):.3f} on B: a loss of "
        f"**{hospital_drop:.2f}** points when the hospital changes. Training on half the data seems to matter much "
        f"less ({u('internal', 'lgbm'):.3f} → {u('same_hospital', 'lgbm'):.3f}, {data_drop:.2f} points; a rough "
        "estimate, since the test sets differ). Measurement habits differ between hospitals (e.g. EtCO2 was never "
        "measured in A, only in B).",
        f"4. **Length of stay is the single most important feature, but the model does not depend on it.** ICULOS "
        f"takes {share['ICULOS']:.1f}% of the total gain; removing the time features lowers utility only from "
        f"{u('internal', 'lgbm'):.3f} to {u('internal', 'lgbm_no_time'):.3f}. The model can recover most of the "
        "same information from other features.",
        f"5. **The alarm burden is high.** At the chosen threshold LightGBM alarms in {alarm:.0f}% of hours "
        f"(~{alarm_day:.1f} alarm hours per patient-day). The utility score barely penalizes false alarms; in a "
        "real ICU this would cause alarm fatigue. The threshold / alarm trade-off is studied in stage 7 "
        "(07_alarm_burden.md).",
        "",
    ]
    out = REPORTS_DIR / "04_models.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
