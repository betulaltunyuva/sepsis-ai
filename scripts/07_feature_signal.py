"""Measures how much signal each feature carries on its own (train set only).

Measure: AUROC, direction-free (max(auc, 1 - auc)). 0.5 = no information.
Hours in which a feature is empty are left out of that feature's calculation; coverage is reported separately.

Output: reports/03_features.md
Run:  python scripts/07_feature_signal.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, LABS, REPORTS_DIR, SPLITS_CSV
from sepsisai.features import feature_group


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    data = pd.read_parquet(FEATURES_PARQUET)
    train = data[data["patient_id"].map(splits) == "train"]
    y = train[LABEL]
    features = [c for c in data.columns if c not in ("patient_id", "hospital", "hour", LABEL)]

    rows = []
    for c in features:
        x = train[c]
        ok = x.notna()
        auc = roc_auc_score(y[ok], x[ok]) if ok.any() and y[ok].nunique() == 2 and x[ok].nunique() > 1 else 0.5
        rows.append({"feature": c, "group": feature_group(c), "auroc": max(auc, 1 - auc),
                     "direction": "↑ risk" if auc >= 0.5 else "↓ risk", "coverage_%": 100 * ok.mean()})
    res = pd.DataFrame(rows).sort_values("auroc", ascending=False).set_index("feature")

    groups = res.groupby("group").agg(n_features=("auroc", "size"), best_auroc=("auroc", "max"),
                                     mean_auroc=("auroc", "mean")).sort_values("best_auroc", ascending=False)

    # Is the lab test's value more informative, or how often it is ordered?
    # The measurement count grows with length of stay, so the real comparison is with the rate (_rate).
    hour_auc = max(roc_auc_score(y, train["hour"]), 1 - roc_auc_score(y, train["hour"]))
    compare = pd.DataFrame({
        "value_auroc": [res.loc[c, "auroc"] for c in LABS],
        "count_auroc": [res.loc[f"{c}_n", "auroc"] for c in LABS],
        "rate_auroc": [res.loc[f"{c}_rate", "auroc"] for c in LABS],
    }, index=LABS)
    rate_wins = (compare["rate_auroc"] > compare["value_auroc"]).sum()
    strong_rate = compare.index[compare["rate_auroc"] >= 0.6].tolist()

    top = res.head(25)
    fig, ax = plt.subplots(figsize=(8, 8))
    palette = {"Value": "#2980b9", "Measurement history": "#e67e22", "Vital trend": "#27ae60",
               "Lab change": "#8e44ad", "Clinical score": "#c0392b", "Admission": "#7f8c8d"}
    ax.barh(top.index[::-1], top["auroc"][::-1], color=[palette[g] for g in top["group"][::-1]])
    ax.set_xlim(0.5, top["auroc"].max() + 0.02)
    ax.set(xlabel="AUROC on its own", title="The 25 most informative features (color = group)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in palette.values()]
    ax.legend(handles, palette.keys(), loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_signal.png", dpi=120)
    plt.close(fig)

    fmt = lambda df: df.round(3).to_markdown()  # noqa: E731
    lines = [
        "# 3. Feature Engineering",
        "",
        f"**{len(features)} features** in total, each computed only from data up to that hour "
        "(`tests/test_features.py` checks that nothing leaks from the future or from other patients).",
        "",
        "## Groups",
        "",
        fmt(groups),
        "",
        "## The 25 most informative features (train set, on their own)",
        "",
        "![](figures/feature_signal.png)",
        "",
        fmt(top),
        "",
        "## The lab value, or how often the test is ordered?",
        "",
        "At first sight the strongest features are measurement counts (`_n`). But careful: a count grows with "
        f"the length of stay, and **the hour alone gives an AUROC of {hour_auc:.3f}**. So much of the `_n` signal "
        "just says \"this patient has been in the ICU for a long time\".",
        "",
        "To separate the two, the measurement **rate** (`_rate` = number of measurements / hours elapsed) was "
        f"added. Looking at the rate, it is still more informative than the value for {rate_wins} of the 26 lab "
        f"tests, but the ones that stay truly strong (AUROC ≥ 0.60) are: **{', '.join(strong_rate) or 'none'}**. "
        "These carry a real \"the doctor was worried / the patient got worse\" signal: pH and PaCO2 are blood gas "
        "tests, FiO2 is respiratory support, and lactate is the test ordered when sepsis is suspected. Frequent "
        "blood gases suggest the patient's breathing is getting worse.",
        "",
        "**What this means for the model:** the hour and the measurement counts are strong but partly encode the "
        "length of stay. A model that leans on them too much could learn a crude rule such as \"long stay = "
        "risky\"; this is checked with SHAP in stage 6 (06_explainability.md).",
        "",
        fmt(compare.sort_values("rate_auroc", ascending=False)),
        "",
        "## All features",
        "",
        fmt(res),
        "",
    ]
    out = REPORTS_DIR / "03_features.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(fmt(groups))
    print()
    print(fmt(top))
    print(f"\nHour AUROC: {hour_auc:.3f}; rate beats value: {rate_wins}/26; strong rates: {strong_rate}")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
