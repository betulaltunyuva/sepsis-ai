"""Shared dashboard logic: per-unit thresholds and false alarms by unit."""

import numpy as np
import pandas as pd
import pytest

from sepsisai.dashboard import apply_policy, overview_metrics, patient_summary, patient_units, row_thresholds


def test_patient_units_uses_first_recorded_value():
    raw = pd.DataFrame({"patient_id": ["a", "a", "b", "b", "c"], "Unit1": [np.nan, 1, 0, 0, np.nan],
                        "Unit2": [np.nan, 0, 1, 1, np.nan]})
    assert patient_units(raw).to_dict() == {"a": "micu", "b": "sicu", "c": "unknown"}


def test_per_unit_thresholds_and_unit_false_alarms():
    # Two non-septic patients with the same scores; only the unit thresholds differ
    pred = pd.DataFrame({"patient_id": ["a"] * 3 + ["b"] * 3, "hour": [0, 1, 2] * 2, "SepsisLabel": 0,
                         "score_m": [0.1, 0.5, 0.2] * 2})
    units = pd.Series({"a": "micu", "b": "sicu"})
    th = row_thresholds(pred, units, {"micu": 0.4, "sicu": 0.6, "unknown": 0.5})
    df = apply_policy(pred, "m", "raw", th)
    assert df.groupby("patient_id")["alarm"].sum().to_dict() == {"a": 1, "b": 0}
    m = overview_metrics(patient_summary(df), units)
    assert m["false_alarm"] == pytest.approx(0.5)
    assert m["false_alarm_by_unit"] == {"micu": 1.0, "sicu": 0.0}
