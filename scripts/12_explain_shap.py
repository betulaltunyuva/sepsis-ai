"""Explains LightGBM with SHAP: what does the model look at overall, and what does it rely on when it alarms?

A SHAP value shows how far a feature pushes that hour's prediction up (raising the risk) or down (lowering it).
LightGBM's own TreeSHAP computation is used (exact values).

Outputs:
  reports/06_explainability.md
  reports/figures/shap_*.png
Run:  python scripts/12_explain_shap.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FEATURES_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.features import feature_group, feature_label
from sepsisai.modeling import load_lgbm, shap_values

RESULTS_DIR = REPORTS_DIR / "results"
SAMPLE = 60_000
GROUP_COLORS = {"Value": "#2980b9", "Measurement history": "#e67e22", "Vital trend": "#27ae60",
                "Lab change": "#8e44ad", "Clinical score": "#c0392b", "Admission": "#7f8c8d"}


def beeswarm(shap: pd.DataFrame, X: pd.DataFrame, features: list[str], path) -> None:
    """Each dot is one hour: horizontal position = SHAP, color = the feature's value in that hour (low blue → high red)."""
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(features) + 1.5))
    for i, f in enumerate(features[::-1]):
        s, v = shap[f].to_numpy(), X[f]
        color = v.rank(pct=True).to_numpy()
        y = i + rng.uniform(-0.3, 0.3, len(s))
        missing = np.isnan(color)
        ax.scatter(s[missing], y[missing], s=2, color="#bbbbbb", alpha=0.4, rasterized=True)
        ax.scatter(s[~missing], y[~missing], s=2, c=color[~missing], cmap="coolwarm", alpha=0.5,
                   vmin=0, vmax=1, rasterized=True)
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(range(len(features)), [feature_label(f) for f in features[::-1]], fontsize=8)
    ax.set_xlabel("SHAP value (← lowers the risk | raises the risk →)")
    ax.set_title("How do feature values affect the prediction? (color: low blue → high red, grey: not measured)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def dependence(shap: pd.DataFrame, X: pd.DataFrame, features: list[str], path) -> None:
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.4))
    for ax, f in zip(axes, features):
        v = X[f]
        ok = v.notna()
        lo, hi = v[ok].quantile([0.01, 0.99])
        keep = ok & v.between(lo, hi)
        ax.scatter(v[keep], shap.loc[keep, f], s=2, alpha=0.25, color="#2980b9", rasterized=True)
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set(xlabel=feature_label(f), ylabel="SHAP")
    fig.suptitle("How does a feature's contribution to the risk change with its value?")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def alarm_reasons(booster, rows: pd.DataFrame, threshold: float) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """The feature that raises the risk most in each alarm hour: (feature shares, group shares, alarm SHAP values)."""
    score = booster.predict(rows[booster.feature_name()])
    alarm_rows = rows[score >= threshold]
    shap, _ = shap_values(booster, alarm_rows)
    top1 = shap.idxmax(axis=1)
    return (100 * top1.value_counts(normalize=True),
            (100 * top1.map(feature_group).value_counts(normalize=True)).round(1), shap.assign(
                patient_id=alarm_rows["patient_id"].to_numpy()))


def stay_artifact(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Dataset structure: do septic patients' records end shortly after t_sepsis?"""
    g = data.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "sepsis": g[LABEL].max().astype(bool)})
    p["t_sepsis"] = data[data[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    after = (p.loc[p["sepsis"], "n"] - 1 - p.loc[p["sepsis"], "t_sepsis"]).value_counts(normalize=True)
    rows = []
    for h in [0, 24, 48, 72, 96, 144]:
        still = p[p["n"] > h]
        rows.append({"hour": h, "patients_still_recorded": len(still), "of_which_septic_%": 100 * still["sepsis"].mean()})
    return pd.DataFrame(rows), (100 * after).round(1)


def main() -> None:
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")["split"]
    booster = load_lgbm("lgbm_internal")
    cols = ["patient_id", "hour", LABEL] + booster.feature_name()
    data = pd.read_parquet(FEATURES_PARQUET, columns=cols)
    test = data[data["patient_id"].map(splits) == "test"]
    preds = pd.read_parquet(RESULTS_DIR / "04_predictions_internal.parquet")
    threshold = float(preds["threshold"].iloc[0])

    # Random hours for the overall picture; all alarm hours for the alarm reasons
    sample = test.sample(min(SAMPLE, len(test)), random_state=SEED)
    shap, _ = shap_values(booster, sample)
    mean_abs = shap.abs().mean().sort_values(ascending=False)
    share = 100 * mean_abs / mean_abs.sum()

    groups = share.groupby(share.index.map(feature_group)).sum().sort_values(ascending=False)
    time_feats = [c for c in share.index if c == "ICULOS" or c.endswith("_n")]

    top = mean_abs.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh([feature_label(f) for f in top.index[::-1]], share[top.index][::-1],
            color=[GROUP_COLORS[feature_group(f)] for f in top.index[::-1]])
    ax.set(xlabel="Share of mean |SHAP| (%)", title="What does the model look at most? (SHAP, internal test)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLORS.values()]
    ax.legend(handles, GROUP_COLORS.keys(), fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_importance.png", dpi=130)
    plt.close(fig)

    beeswarm(shap, sample, mean_abs.head(15).index.tolist(), FIGURES_DIR / "shap_beeswarm.png")
    dep_feats = [f for f in ["ICULOS", "Temp_max6", "FiO2_hs", "HR_mean6"] if f in shap]
    dependence(shap, sample, dep_feats, FIGURES_DIR / "shap_dependence.png")

    # Alarm reasons: the feature that raises the risk most in each alarm hour
    reasons, reason_groups, alarm_shap = alarm_reasons(booster, test, threshold)
    reasons = reasons.head(15)
    reasons_tbl = pd.DataFrame({"feature": [feature_label(f) for f in reasons.index],
                                "group": [feature_group(f) for f in reasons.index],
                                "share_of_alarms_%": reasons.round(1).values})

    # Do true sepsis alarms and false alarms rest on different reasons?
    septic_patient = alarm_shap.pop("patient_id").map(test.groupby("patient_id")[LABEL].max()).astype(bool)
    true_mean = alarm_shap[septic_patient.to_numpy()].mean()
    false_mean = alarm_shap[~septic_patient.to_numpy()].mean()

    # Dataset structure, and the alarm reasons of the model without time features
    stay_tbl, after = stay_artifact(data)
    metrics = pd.DataFrame(json.loads((RESULTS_DIR / "04_metrics.json").read_text(encoding="utf-8")))
    nt_threshold = metrics.query("setup == 'internal' and model == 'lgbm_no_time'")["threshold"].iloc[0]
    nt_booster = load_lgbm("lgbm_no_time_internal")
    nt_rows = pd.read_parquet(FEATURES_PARQUET, columns=["patient_id"] + nt_booster.feature_name())
    nt_rows = nt_rows[nt_rows["patient_id"].map(splits) == "test"]
    nt_reasons, nt_groups, _ = alarm_reasons(nt_booster, nt_rows, nt_threshold)
    nt_tbl = pd.DataFrame({"feature": [feature_label(f) for f in nt_reasons.head(10).index],
                           "group": [feature_group(f) for f in nt_reasons.head(10).index],
                           "share_of_alarms_%": nt_reasons.head(10).round(1).values})
    diff = (true_mean - false_mean).sort_values()
    contrast = pd.DataFrame({
        "feature": [feature_label(f) for f in diff.index],
        "septic_patient_alarm": true_mean[diff.index].round(3).values,
        "false_alarm": false_mean[diff.index].round(3).values,
    })
    contrast = pd.concat([contrast.head(6), contrast.tail(6)])

    fmt = lambda df: df.to_markdown(index=False)  # noqa: E731
    lines = [
        "# 6. Explainability: What Does the Model Look At?",
        "",
        f"Exact TreeSHAP values of LightGBM on {len(sample):,} random hours of the internal test set and on all "
        f"{len(alarm_shap):,} alarm hours.",
        "",
        "## What does the model look at overall?",
        "",
        "![](figures/shap_importance.png)",
        "",
        "Share of the total effect by feature group:",
        "",
        groups.round(1).rename("share_%").to_markdown(),
        "",
        f"Share of the features that encode length of stay (ICULOS and measurement counts): "
        f"**{share[time_feats].sum():.1f}%** (ICULOS alone: {share.get('ICULOS', 0):.1f}%).",
        "",
        "## How do values affect the prediction?",
        "",
        "![](figures/shap_beeswarm.png)",
        "",
        "![](figures/shap_dependence.png)",
        "",
        "## What does it rely on most when it alarms?",
        "",
        "In each alarm hour, the feature that **raises the risk most** was counted:",
        "",
        fmt(reasons_tbl),
        "",
        "By group:",
        "",
        reason_groups.rename("share_of_alarms_%").to_markdown(),
        "",
        "## Difference between true sepsis alarms and false alarms",
        "",
        "Mean SHAP values. Top: features that drive false alarms more; bottom: features that stand out more in the "
        "alarms of septic patients.",
        "",
        fmt(contrast),
        "",
        "## ⚠️ A shortcut that comes from the structure of the dataset",
        "",
        "For most alarms the strongest reason is \"hours in the ICU\". The cause is how the dataset was built:",
        "",
        f"- Septic patients' records are **cut off** at most a few hours after clinical sepsis onset "
        f"(exactly 3 hours after: {after.get(3.0, 0):.0f}% of patients; 2 hours after: {after.get(2.0, 0):.0f}%). "
        "This is where the challenge's scoring window (t_sepsis + 3 h) ends.",
        "- The records of non-septic patients are mostly shorter than 2 days. So most of the patients still "
        "recorded at late ICU hours are septic:",
        "",
        stay_tbl.round(1).to_markdown(index=False),
        "",
        "The model cannot see when the record will end, so this is **not a leak**. But the relation \"recorded for "
        "a long time = sepsis\" belongs to the structure of this dataset more than to the physiology of a real ICU; "
        "it would not work the same way in another hospital or in real use.",
        "",
        "### Alarm reasons of the model without time features",
        "",
        "What does stage 4's `lgbm_no_time` model (no ICULOS and no measurement counts) rely on when it alarms?",
        "",
        fmt(nt_tbl),
        "",
        "By group:",
        "",
        nt_groups.rename("share_of_alarms_%").to_markdown(),
        "",
        "## Interpretation",
        "",
        f"1. **{reason_groups.get('Admission', 0):.0f}% of the full model's alarms rest on admission information** "
        "(mostly ICULOS). Although the time features look like a small contribution to the overall score "
        "(stage 4: 0.451 → 0.419), looking at individual alarms shows the model leans on this shortcut clearly.",
        "2. **The shortcut comes partly from the structure of the dataset** (table above). So for clinically "
        "defensible alarms the model without time features is a more trustworthy candidate; the score cost is "
        "~0.03.",
        "3. **When FiO2 and lactate were measured** is among the strongest signals for both models: a recent "
        "measurement (blue dots) raises the risk. In other words, \"the patient is on oxygen / lactate is being "
        "checked\", that is, the clinician's suspicion, is an important input to the model.",
        "4. **False alarms are clinically understandable:** fever, shock index, FiO2 and lactate checks are high in "
        "false alarms too. Patients who get a false alarm mostly look genuinely ill.",
        "",
    ]
    (REPORTS_DIR / "06_explainability.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
