"""Step 45: the same-hour AUROC and the choice of rows for the timing trial."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sepsisai.config import LABEL, ROOT

spec = importlib.util.spec_from_file_location("timing_signal", ROOT / "scripts" / "45_timing_signal.py")
step = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step)
RNG = np.random.default_rng(0)


def test_same_hour_auroc_matches_sklearn_within_one_hour():
    score, near = RNG.integers(0, 20, 300).astype(float), RNG.random(300) < 0.3      # with ties
    value, draws = step.same_hour_auroc(score, near, np.zeros(300), np.arange(300), n_boot=200)
    assert value == pytest.approx(roc_auc_score(near, score))
    assert draws.std() == pytest.approx(0.036, abs=0.01)


def test_counting_hours_gives_no_information():
    hour = np.tile(np.arange(40), 30)
    near = RNG.random(1200) < hour / 40                                              # near onset is a matter of time
    assert roc_auc_score(near, hour) > 0.7
    assert step.same_hour_auroc(hour.astype(float), near, hour, np.repeat(np.arange(30), 40), 0)[0] == 0.5


def test_trial_rows():
    label = [0] * 70 + [1] * 9 + [0] * 5 + [1] * 5 + [0] * 5       # onset at hour 76; label on from the start; never septic
    meta = step.add_onset(pd.DataFrame({"patient_id": ["a"] * 79 + ["b"] * 5 + ["c"] * 5 + ["d"] * 5, LABEL: label}))
    assert meta.loc[meta["patient_id"] == "a", "dt"].iloc[[0, 70, 76]].tolist() == [-76, -6, 0]
    kept = meta[step.trial_rows(meta)]
    assert set(kept["patient_id"]) == {"a"} and len(kept) == step.MAX_HOUR
