"""Record-length shortcut check: flags a synthetic dataset with the pattern, passes a clean one, and the CLI writes its files."""

import json

import numpy as np
import pandas as pd

from sepsisai.shortcut_check import check, main


def synthetic(leaky: bool, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Hourly records. Positives (10%) get the event at a random hour. Leaky: their record stops 3 hours after it,
    while negatives stay 10-60 hours. Clean: everyone's length is drawn from the same distribution, independent of
    the outcome, and positives stay long after the event."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        positive = rng.random() < 0.10
        length = int(rng.integers(10, 61))
        onset = None
        if positive:
            if leaky:
                onset = int(rng.integers(5, 120))
                length = onset + 4
            else:
                onset = int(rng.integers(0, length // 2))
        label = [int(onset is not None and h >= onset) for h in range(length)]
        rows.append(pd.DataFrame({"pid": f"p{i}", "hour": range(length), "y": label}))
    return pd.concat(rows, ignore_index=True)


def test_leaky_dataset_is_flagged():
    r = check(synthetic(leaky=True), id_col="pid", label_col="y", time_col="hour", name="leaky")
    assert r.verdict == "likely"
    assert len(r.flags) == 3
    assert r.tail_p90 == 3
    assert r.max_enrichment > 5
    assert r.suggested_horizon is not None and r.suggested_horizon < 61


def test_clean_dataset_passes():
    r = check(synthetic(leaky=False), id_col="pid", label_col="y", time_col="hour", name="clean")
    assert r.verdict == "not detected", r.flags
    assert r.max_enrichment < 2
    assert r.suggested_horizon is None


def test_curve_counts_and_row_order():
    # p1: 3 steps, positive at the last one; p2: 5 steps, negative. Shuffled rows, so the time column sets the order.
    df = pd.DataFrame({"pid": ["p1"] * 3 + ["p2"] * 5, "hour": [0, 1, 2, 0, 1, 2, 3, 4],
                       "y": [0, 0, 1, 0, 0, 0, 0, 0]}).sample(frac=1, random_state=1)
    r = check(df, id_col="pid", label_col="y", time_col="hour", min_patients=1)
    c = r.curve.set_index("step")
    assert c.loc[2, "patients"] == 2 and c.loc[3, "patients"] == 1     # p1 has steps 0-2, so from step 3 only p2
    assert c.loc[0, "positive_%"] == 50 and c.loc[3, "positive_%"] == 0
    assert r.tail_median == 0                                           # p1's record ends at its first positive label
    assert (r.stay_positive, r.stay_negative) == (3, 5)


def test_command_line_writes_report(tmp_path):
    data = tmp_path / "records.csv"
    synthetic(leaky=True, n=600).to_csv(data, index=False)
    r = main([str(data), "--id", "pid", "--label", "y", "--time", "hour", "--out", str(tmp_path / "out")])
    summary = json.loads((tmp_path / "out" / "shortcut_check.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == r.verdict == "likely"
    assert "Verdict: likely" in (tmp_path / "out" / "shortcut_check.md").read_text(encoding="utf-8")
    assert (tmp_path / "out" / "shortcut_check.png").stat().st_size > 10_000
