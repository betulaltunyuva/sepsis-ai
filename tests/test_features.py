"""Checks that the features leak no information from the future or from other patients."""

import numpy as np
import pandas as pd
import pytest

from sepsisai.config import DEMOGRAPHICS, LABS, VITALS
from sepsisai.features import build_features


def synthetic_patient(rng, pid: str, n: int) -> pd.DataFrame:
    df = pd.DataFrame({"patient_id": pid, "hour": np.arange(n)})
    for c in VITALS + LABS:
        density = 0.9 if c in VITALS else 0.15  # realistic sparsity, with labs
        values = rng.normal(50, 20, n)
        values[rng.random(n) > density] = np.nan
        df[c] = values
    for c in DEMOGRAPHICS:
        df[c] = rng.normal(size=1)[0]
    df["ICULOS"] = np.arange(1, n + 1)
    return df


@pytest.fixture
def patients():
    rng = np.random.default_rng(0)
    return [synthetic_patient(rng, f"p{i}", n) for i, n in enumerate([40, 1, 7, 30])]


def test_no_future_leakage(patients):
    """The features at hour t must stay the same when the data is cut at hour t."""
    full_data = patients[0]
    full = build_features(full_data)
    for t in [0, 1, 5, 6, 7, 23, 24, 25, 39]:
        truncated = build_features(full_data.iloc[: t + 1])
        pd.testing.assert_series_equal(full.iloc[t], truncated.iloc[t], check_names=False)


def test_no_cross_patient_leakage(patients):
    """A patient's features must stay the same when other patients are present."""
    combined = pd.concat(patients, ignore_index=True)
    together = build_features(combined)
    start = 0
    for p in patients:
        alone = build_features(p)
        part = together.iloc[start: start + len(p)].reset_index(drop=True)
        pd.testing.assert_frame_equal(part, alone)
        start += len(p)


def test_hours_since_and_counts():
    df = pd.DataFrame({"patient_id": "p", "hour": range(5)})
    for c in VITALS + LABS + DEMOGRAPHICS:
        df[c] = np.nan
    df["Lactate"] = [np.nan, 2.0, np.nan, np.nan, 4.0]
    feats = build_features(df)
    assert feats["Lactate"].tolist()[1:] == [2.0, 2.0, 2.0, 4.0]
    assert feats["Lactate_hs"].tolist()[1:] == [0, 1, 2, 0]
    assert feats["Lactate_n"].tolist() == [0, 1, 1, 1, 2]
    assert feats["Lactate_delta"].tolist()[4] == 2.0
    assert np.isnan(feats["Lactate"].iloc[0]) and np.isnan(feats["Lactate_hs"].iloc[0])
