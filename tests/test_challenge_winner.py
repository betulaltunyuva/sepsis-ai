import numpy as np
import pandas as pd
import pytest

from sepsisai import challenge_winner as cw
from sepsisai.metrics import patient_utility


def _patient(pid: str, n: int, septic_from: int | None = None, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(100, 10, n) for c in cw.RAW})
    for c in ["BUN", "Creatinine", "Platelets", "SaO2", "FiO2", "Lactate"]:   # sparse labs
        df.loc[rng.random(n) < 0.7, c] = np.nan
    df["ICULOS"] = np.arange(1, n + 1)
    df.insert(0, "hour", np.arange(n))
    df.insert(0, "patient_id", pid)
    df["SepsisLabel"] = 0 if septic_from is None else (np.arange(n) >= septic_from).astype(int)
    return df


def test_leadlag_logsig_known_values():
    # path 0 -> 1: lead-lag (0,0) -> (1,0) -> (1,1); increments (1, 1), Levy area 1/2
    sig = cw.leadlag_logsig(np.array([[0.0, 1.0]]))
    assert sig[0, :3] == pytest.approx([1.0, 1.0, 0.5])
    # a constant window and an all-missing window give zeros
    assert np.allclose(cw.leadlag_logsig(np.array([[3.0] * 8, [np.nan] * 8])), 0.0)


def test_leadlag_logsig_drops_leading_missing_values():
    x = np.array([1.0, 4.0, 2.0, 5.0])
    padded = np.r_[np.nan, np.nan, x]
    assert np.allclose(cw.leadlag_logsig(padded[None]), cw.leadlag_logsig(x[None]))


def test_utility_target_matches_official_utility():
    raw = pd.concat([_patient("a", 30, septic_from=10), _patient("b", 20), _patient("c", 12, septic_from=0)],
                    ignore_index=True)
    target = cw.utility_target(raw)
    for _, g in raw.groupby("patient_id"):
        labels = g["SepsisLabel"].to_numpy()
        gain = patient_utility(labels, np.ones(len(g))) - patient_utility(labels, np.zeros(len(g)))
        assert target[g.index].sum() == pytest.approx(gain)


def test_features_shape_and_patient_isolation():
    one = _patient("a", 15, seed=1)
    two = pd.concat([_patient("z", 40, seed=2), one], ignore_index=True)
    X1, X2 = cw.build_features(one), cw.build_features(two)
    assert X1.shape == (15, 276) and list(X1.columns) == cw.feature_names()
    # a patient's features do not depend on the rows of another patient
    np.testing.assert_allclose(X2.iloc[40:].to_numpy(), X1.to_numpy(), equal_nan=True)
    # sampling-rate features are counts divided by hours in ICU
    assert X1["Temp_count"].iloc[-1] == pytest.approx(one["Temp"].notna().sum() / 15)
