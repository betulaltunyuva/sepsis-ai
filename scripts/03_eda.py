"""Exploratory analysis: how large is the data, how much is missing, how common is sepsis?

Output:
  reports/01_exploratory_analysis.md   summary tables
  reports/figures/*.png                figures

Run:  python scripts/03_eda.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sepsisai.config import (
    DATASET_PARQUET,
    DEMOGRAPHICS,
    FIGURES_DIR,
    LABEL,
    LABS,
    REPORTS_DIR,
    VITALS,
)

sns.set_theme(style="whitegrid")


def save(fig: plt.Figure, name: str) -> str:
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=120)
    plt.close(fig)
    return f"figures/{name}"


def patient_summary(data: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: hospital, age, length of stay, whether septic, and onset hour."""
    g = data.groupby("patient_id", sort=False)
    patients = pd.DataFrame({
        "hospital": g["hospital"].first(),
        "age": g["Age"].first(),
        "gender": g["Gender"].first(),
        "hours": g.size(),
        "sepsis": g[LABEL].max().astype(bool),
    })
    # SepsisLabel turns 1 six hours before clinical sepsis onset (t_sepsis):
    # the first hour with label 1, plus 6, is t_sepsis
    first_pos = data[data[LABEL] == 1].groupby("patient_id")["hour"].min()
    patients["t_sepsis"] = first_pos + 6
    return patients


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(DATASET_PARQUET)
    patients = patient_summary(data)
    septic = patients[patients["sepsis"]]
    lines = ["# 1. Exploratory Analysis", ""]

    # --- Size ---
    by_hosp = patients.groupby("hospital", observed=True).agg(
        patients=("hours", "size"),
        hours=("hours", "sum"),
        septic_patients=("sepsis", "sum"),
        sepsis_rate=("sepsis", "mean"),
        median_stay_h=("hours", "median"),
        median_age=("age", "median"),
    )
    total = pd.DataFrame({
        "patients": [len(patients)],
        "hours": [len(data)],
        "septic_patients": [patients["sepsis"].sum()],
        "sepsis_rate": [patients["sepsis"].mean()],
        "median_stay_h": [patients["hours"].median()],
        "median_age": [patients["age"].median()],
    }, index=["Total"])
    overview = pd.concat([by_hosp, total])
    overview["sepsis_rate"] = (overview["sepsis_rate"] * 100).round(1).astype(str) + "%"
    lines += ["## Size", "", overview.to_markdown(), ""]

    pos_hours = data[LABEL].mean() * 100
    lines += [
        f"- Share of hours with a positive label: **{pos_hours:.2f}%** "
        "(a strong class imbalance for training).",
        "",
    ]

    # --- Sepsis onset ---
    early = (septic["t_sepsis"] <= 6).mean() * 100
    lines += [
        "## When does sepsis start?",
        "",
        f"- Median t_sepsis of septic patients: **hour {septic['t_sepsis'].median():.0f}**",
        f"- In **{early:.1f}%** of septic patients sepsis starts within the first 6 hours "
        "(little history is available for an early warning).",
        "",
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(septic["t_sepsis"].clip(upper=200), bins=50, color="#c0392b")
    ax.set(xlabel="Hours from ICU admission to sepsis onset", ylabel="Patients",
           title="Distribution of sepsis onset time")
    lines += [f"![]({save(fig, 'sepsis_onset.png')})", ""]

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(data=patients, x=patients["hours"].clip(upper=200), hue="sepsis",
                 bins=50, stat="density", common_norm=False, ax=ax)
    ax.set(xlabel="ICU stay (hours, clipped at 200)", title="Length of stay: septic vs. not")
    lines += [f"![]({save(fig, 'length_of_stay.png')})", ""]

    # --- Missing data ---
    features = VITALS + LABS + DEMOGRAPHICS
    missing = (data[features].isna().mean() * 100).sort_values()
    groups = {**{c: "Vital" for c in VITALS}, **{c: "Lab" for c in LABS}, **{c: "Demographic" for c in DEMOGRAPHICS}}
    miss_table = pd.DataFrame({"group": missing.index.map(groups), "missing_%": missing.round(1)})
    lines += [
        "## Missing data",
        "",
        "Share of all hours in which each variable is **empty**:",
        "",
        miss_table.to_markdown(),
        "",
    ]
    fig, ax = plt.subplots(figsize=(8, 10))
    palette = {"Vital": "#2980b9", "Lab": "#e67e22", "Demographic": "#7f8c8d"}
    colors = [palette[groups[c]] for c in missing.index]
    ax.barh(missing.index, missing.values, color=colors)
    ax.set(xlabel="Share of hours missing (%)", title="Missing data by variable (blue = vital, orange = lab)")
    lines += [f"![]({save(fig, 'missing_data.png')})", ""]

    # --- Hours before sepsis vs. other hours ---
    compare_cols = ["HR", "Temp", "Resp", "MAP", "SBP", "O2Sat", "Lactate", "WBC", "Creatinine", "Platelets"]
    comp = data.groupby(LABEL)[compare_cols].median().T
    comp.columns = ["Label=0 (median)", "Label=1 (median)"]
    lines += [
        "## Values in positive and negative hours",
        "",
        comp.round(2).to_markdown(),
        "",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    sample = data.sample(300_000, random_state=0)
    for ax, col in zip(axes.flat, ["HR", "Temp", "Resp", "MAP", "Lactate", "WBC"]):
        sns.kdeplot(data=sample, x=col, hue=LABEL,
                    common_norm=False, fill=True, ax=ax, warn_singular=False)
        ax.set_xlim(sample[col].quantile([0.01, 0.99]).to_list())  # keep outliers from squashing the axis
        ax.set_title(col)
    fig.suptitle("Value distributions in hours before sepsis (1) and other hours (0)")
    lines += [f"![]({save(fig, 'value_distributions.png')})", ""]

    report = REPORTS_DIR / "01_exploratory_analysis.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
