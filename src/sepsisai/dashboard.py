"""Shared logic for the dashboard and the demo bundle: alarm rules, per-unit thresholds, patient summaries, metrics.

The dashboard (app/panel.py) uses the same functions with the full data and with the small demo bundle (demo/),
so the numbers in the demo follow exactly the same definitions as the reports.
"""

import numpy as np
import pandas as pd

from sepsisai.config import LABEL, ROOT

DEMO_DIR = ROOT / "demo"

CATEGORIES = [  # septic patients are classified by the timing of their first alarm
    "First alarm on time (0-12 h before sepsis)",
    "First alarm too early (12+ h before sepsis)",
    "First alarm late (after sepsis)",
    "Missed (no alarm)",
    "False alarm (not septic)",
    "Correctly silent (not septic, no alarm)",
]
UNITS = {"micu": "Medical ICU", "sicu": "Surgical ICU", "unknown": "Unit not recorded"}


def apply_policy(pred: pd.DataFrame, model: str, policy: str, threshold) -> pd.DataFrame:
    """Apply an alarm rule to hourly predictions: the raw score ("raw") or the patient's 3-hour mean ("avg3").

    threshold can be a single number or one threshold per row (for per-unit thresholds).
    """
    df = pred[["patient_id", "hour", LABEL]].assign(raw=pred[f"score_{model}"].to_numpy())
    if policy == "avg3":
        roll = df.groupby("patient_id", sort=False)["raw"].rolling(3, min_periods=1).mean()
        df["score"] = roll.reset_index(level=0, drop=True).sort_index()
    else:
        df["score"] = df["raw"]
    df["threshold"] = threshold
    df["alarm"] = df["score"] >= df["threshold"]
    return df


def threshold_for(policies: pd.DataFrame, setup: str, model: str, policy: str) -> float:
    """The single threshold that maximized utility on validation data (scripts/13)."""
    row = policies[(policies["setup"] == setup) & (policies["model"] == model) & (policies["policy"] == policy)
                   & (policies["rule"] == "best_utility")]
    return float(row["threshold"].iloc[0])


def patient_units(raw: pd.DataFrame) -> pd.Series:
    """Patient -> ICU unit (micu: Unit1 = 1, sicu: Unit2 = 1, otherwise unknown), from the first recorded value."""
    first = raw.groupby("patient_id", sort=False)[["Unit1", "Unit2"]].first()
    return pd.Series(np.select([first["Unit1"] == 1, first["Unit2"] == 1], ["micu", "sicu"], "unknown"),
                     index=first.index, name="unit")


def unit_thresholds_for(table: pd.DataFrame, setup: str, model: str, policy: str) -> dict[str, float]:
    """Per-unit thresholds (scripts/32): {"micu": ..., "sicu": ..., "unknown": ...}."""
    rows = table[(table["setup"] == setup) & (table["model"] == model) & (table["policy"] == policy)]
    return dict(zip(rows["unit"], rows["threshold"].astype(float)))


def row_thresholds(pred: pd.DataFrame, units: pd.Series, thresholds: dict[str, float]) -> np.ndarray:
    """The threshold of each row's patient's unit."""
    unit = pred["patient_id"].map(units).fillna("unknown")
    return unit.map(thresholds).to_numpy(dtype=float)


def patient_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient: stay length, sepsis onset, first alarm, alarm counts and outcome category."""
    g = df.groupby("patient_id", sort=False)
    s = pd.DataFrame({"hours": g.size(), "sepsis": g[LABEL].max().astype(bool), "max_risk": g["score"].max()})
    s["t_sepsis"] = df[df[LABEL] == 1].groupby("patient_id")["hour"].min() + 6
    s["first_alarm"] = df[df["alarm"]].groupby("patient_id")["hour"].min()
    # Same definition as the reports: at least one alarm in the ideal window (12 h before to 3 h after onset)
    dt = df["hour"] - df["patient_id"].map(s["t_sepsis"])
    s["alarm_in_window"] = (df["alarm"] & dt.between(-12, 3)).groupby(df["patient_id"], sort=False).any()
    s["alarm_hours"] = g["alarm"].sum()
    onsets = df["alarm"] & ~g["alarm"].shift(fill_value=False)
    s["new_alarms"] = onsets.groupby(df["patient_id"], sort=False).sum()
    lead = s["t_sepsis"] - s["first_alarm"]
    s["lead_hours"] = lead
    s["category"] = np.select(
        [
            s["sepsis"] & (lead >= 0) & (lead <= 12),
            s["sepsis"] & (lead > 12),
            s["sepsis"] & (lead < 0),
            s["sepsis"] & lead.isna(),
            ~s["sepsis"] & (s["alarm_hours"] > 0),
        ],
        CATEGORIES[:5],
        default=CATEGORIES[5],
    )
    return s


def overview_metrics(summary: pd.DataFrame, units: pd.Series | None = None) -> dict:
    """The five headline metrics (patients, caught on time, too early, false alarms, alarms per day).

    With units, the share of non-septic patients with a false alarm is added per ICU unit ("false_alarm_by_unit").
    """
    septic, non = summary[summary["sepsis"]], summary[~summary["sepsis"]]
    extra = {}
    if units is not None:
        u = non.index.map(units).fillna("unknown")
        alarmed = (non["alarm_hours"] > 0).groupby(u).mean()
        extra["false_alarm_by_unit"] = {k: float(alarmed[k]) for k in UNITS if k in alarmed.index}
    return {
        "patients": int(len(summary)),
        "septic": int(len(septic)),
        "on_time": float(septic["alarm_in_window"].mean()),
        "too_early": float(septic["category"].eq(CATEGORIES[1]).mean()),
        "false_alarm": float((non["alarm_hours"] > 0).mean()),
        "alarms_per_day": float(summary["new_alarms"].sum() / (summary["hours"].sum() / 24)),
        **extra,
    }
