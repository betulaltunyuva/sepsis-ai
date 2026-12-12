"""Reference scores from clinical rules, without machine learning.

They set the bar every model has to clear:
  - Never alarm             (utility is 0 by definition)
  - Alarm every hour
  - SIRS criteria           (the classic sepsis screening rule, 0-4 points)
  - qSOFA-like score        (respiratory rate >= 22, systolic BP <= 100; no mental-status data)
  - Shock index             (heart rate / systolic BP)

The rules only use values measured up to that hour (the last value is carried forward), so no information leaks
from the future. Thresholds are chosen on the tuning set and reported on the test set.

Output: reports/02_evaluation.md
Run:  python scripts/05_baselines.py
"""

import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, LABEL, REPORTS_DIR, SPLITS_CSV
from sepsisai.metrics import best_threshold, evaluate

METRIC_NAMES = {"alarm_rate_%": "alarm_rate_%", "alarm_hours_per_patient_day": "alarm_hours_per_patient_day"}
RULE_COLS = ["HR", "Temp", "Resp", "PaCO2", "WBC", "SBP"]


def add_rule_scores(data: pd.DataFrame) -> pd.DataFrame:
    # Carry the last measured value forward (within the same patient, from past to present)
    v = data.groupby("patient_id", sort=False)[RULE_COLS].ffill()

    sirs = (
        (v["HR"] > 90).astype(int)
        + ((v["Temp"] > 38) | (v["Temp"] < 36)).astype(int)
        + ((v["Resp"] > 20) | (v["PaCO2"] < 32)).astype(int)
        + ((v["WBC"] > 12) | (v["WBC"] < 4)).astype(int)
    )
    qsofa = (v["Resp"] >= 22).astype(int) + (v["SBP"] <= 100).astype(int)
    shock = (v["HR"] / v["SBP"]).fillna(0)

    return data.assign(
        never_alarm=0.0, always_alarm=1.0,
        sirs=sirs.astype(float), qsofa=qsofa.astype(float), shock_index=shock,
    )


BASELINES = {
    "Never alarm": ("never_alarm", [0.5]),
    "Alarm every hour": ("always_alarm", [0.5]),
    "SIRS": ("sirs", [1, 2, 3, 4]),
    "qSOFA (2 components)": ("qsofa", [1, 2]),
    "Shock index": ("shock_index", None),
}


def run(tune: pd.DataFrame, report: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (col, thresholds) in BASELINES.items():
        th, tune_u = best_threshold(tune, col, thresholds=thresholds)
        m = evaluate(report, col, th)
        m = {METRIC_NAMES.get(k, k): round(v, 3) for k, v in m.items()}
        rows.append({"method": name, "threshold": round(th, 3), "tuning_utility": round(tune_u, 3), **m})
    return pd.DataFrame(rows).set_index("method")


def main() -> None:
    data = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hospital", "hour", LABEL] + RULE_COLS)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    data["split"] = data["patient_id"].map(splits["split"])
    data["external"] = data["patient_id"].map(splits["external"])
    data = add_rule_scores(data)

    print("Internal evaluation (tuned on val, reported on test)...")
    internal = run(data[data["split"] == "val"], data[data["split"] == "test"])
    print(internal.to_string())

    print("\nSame hospital (tuned on A's validation set, reported on A's test set)...")
    a = data[data["hospital"] == "A"]
    same = run(a[a["split"] == "val"], a[a["split"] == "test"])
    print(same.to_string())

    print("\nExternal evaluation (tuned on A, reported on B)...")
    external = run(data[data["external"] == "train"], data[data["external"] == "external_test"])
    print(external.to_string())

    lines = [
        "# 2. Evaluation Setup and Reference Scores",
        "",
        "## Setup",
        "",
        "- **Patient-level splits:** all hours of a patient are in a single split "
        "(`splits/patient_splits.csv`). Train 70%, validation 15%, test 15%, stratified by sepsis status and hospital.",
        "- **External validation:** tune on hospital A, measure on the unseen hospital B.",
        "- **Main metric:** the official PhysioNet 2019 *normalized utility* score. "
        "1 = perfect timing, 0 = never alarm, negative = worse than never alarming. "
        "Implemented in `src/sepsisai/metrics.py` and checked against the official code in `tests/test_metrics.py`.",
        "- **Secondary metrics:** AUROC, AUPRC (more honest under class imbalance), alarm rate.",
        "- **Threshold selection:** only on the tuning set, never by looking at the test set.",
        "",
        "## Internal test set",
        "",
        internal.to_markdown(),
        "",
        "## Same hospital: tuned on A's validation set, reported on A's test set (A → A)",
        "",
        same.to_markdown(),
        "",
        "## External validation: hospital B",
        "",
        external.to_markdown(),
        "",
        "## Interpretation",
        "",
        "1. **Clinical rules are weak.** The best rule is SIRS: utility ~0.08 and AUROC ~0.64 on the internal test. "
        "The best teams in the challenge scored about 0.36 on the hidden test set. The bar for our models: beat "
        "SIRS first, then reach the 0.3 range.",
        "2. **Thresholds do not transfer between hospitals.** The SIRS ≥ 2 threshold chosen on A alarms in ~26% of "
        "hours on B and utility turns negative. The same risk applies to ML models: external validation and "
        "threshold/calibration tuning will be an important part of the project.",
        "3. **The baseline of AUPRC is the share of positive hours** (~0.018 internal, ~0.014 on B). "
        "AUPRC must be read against this baseline; AUROC alone can look misleadingly good.",
        "4. **Normalized utility depends on the hospital's sepsis rate.** \"Alarm every hour\" scores ~-0.31 on A "
        "and ~-1.06 on B. Keep this in mind when comparing scores across hospitals.",
        "",
    ]
    out = REPORTS_DIR / "02_evaluation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport: {out}")


if __name__ == "__main__":
    main()
