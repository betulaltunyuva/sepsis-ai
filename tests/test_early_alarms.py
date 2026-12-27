"""Step 44: the alarm rules use past hours only, and the fast per-patient rates match alarm_summary."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from sepsisai.config import LABEL, ROOT
from sepsisai.metrics import alarm_summary

spec = importlib.util.spec_from_file_location("early_alarms", ROOT / "scripts" / "44_early_alarms.py")
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)

pytestmark = pytest.mark.filterwarnings("ignore:invalid value")    # time bands without patients
LENGTHS = [1, 2, 5, 9, 40, 60]
PID = np.repeat([f"p{i}" for i in range(len(LENGTHS))], LENGTHS)
RISK = np.random.default_rng(0).random(sum(LENGTHS))


def test_rules_match_a_plain_loop():
    out, start = step.rule_scores(RISK, PID), 0
    for n in LENGTHS:
        v = RISK[start:start + n]
        for t in range(n):
            own = v[:t - 2].mean() if t >= 3 else np.nan
            kept = np.isnan(own) or v[t] >= 1.5 * own
            assert out["rise_1.5"][start + t] == pytest.approx(v[t] if kept else 0)
            assert out["avg6"][start + t] == pytest.approx(v[max(0, t - 5):t + 1].mean())
            assert out["consec3"][start + t] == pytest.approx(v[t - 2:t + 1].min() if t >= 2 else 0)
        start += n


def frame():
    label = np.zeros(len(PID), dtype=int)
    label[-10:] = 1                    # the 60-hour patient becomes septic
    label[-60 - 5:-60] = 1             # and so does the 40-hour patient
    hour = np.concatenate([np.arange(n) for n in LENGTHS])
    return pd.DataFrame({"patient_id": PID, "hour": hour, LABEL: label})


def test_rates_match_alarm_summary():
    df = frame()
    for th in (0.5, 0.9, 0.97):
        want = alarm_summary(df.assign(p=RISK >= th), "p")
        got = step.Cohort(df).rates(RISK >= th)
        assert got == pytest.approx({k: want[k] for k in got})


def test_ratio_is_one_when_the_alarm_depends_only_on_the_hour(monkeypatch):
    """The comparison holds the hour fixed, so an alarm that only counts hours (the shortcut) must show no signal."""
    monkeypatch.setattr(step, "N_BOOT", 20)
    df = frame()
    result = step.early_ratio(step.Cohort(df), (df["hour"] % 3 == 0).to_numpy(), np.random.default_rng(0))
    assert result["all"]["ratio"] == pytest.approx(1)


def test_max_hour_leaves_out_later_hours(monkeypatch):
    monkeypatch.setattr(step, "N_BOOT", 20)
    df = frame()
    late = (df["hour"] >= 20).to_numpy()
    result = step.early_ratio(step.Cohort(df), ~late & (RISK > 0.3) | late, np.random.default_rng(0), max_hour=20)
    early = step.early_ratio(step.Cohort(df), ~late & (RISK > 0.3), np.random.default_rng(0), max_hour=20)
    assert result["all"] == pytest.approx(early["all"], nan_ok=True)
