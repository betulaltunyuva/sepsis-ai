"""Checks that the bootstrap confidence intervals are consistent."""

import numpy as np
import pandas as pd
import pytest

from sepsisai.metrics import UtilityScorer
from sepsisai.stats import bootstrap_utility, compare, summarize
from test_metrics import random_patient


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    patients = [random_patient(rng) for _ in range(400)]
    df = pd.DataFrame({
        "patient_id": np.concatenate([[i] * len(lab) for i, (lab, _) in enumerate(patients)]),
        "SepsisLabel": np.concatenate([lab for lab, _ in patients]),
    })
    labels = df["SepsisLabel"].to_numpy(dtype=bool)
    good = labels | (rng.random(len(df)) < 0.02)   # prediction close to the label
    noisy = rng.random(len(df)) < 0.2               # random prediction
    return df, {"good": good, "noisy": noisy}


def test_patient_parts_sum_to_total(data):
    df, preds = data
    scorer = UtilityScorer(df)
    for p in preds.values():
        assert scorer.patient_raw(p).sum() == pytest.approx(scorer.score_raw(p))
    assert scorer.best_pp.sum() == pytest.approx(scorer.best)
    assert scorer.inaction_pp.sum() == pytest.approx(scorer.inaction)


def test_bootstrap_interval_contains_point_and_orders_models(data):
    df, preds = data
    scorer = UtilityScorer(df)
    boot = bootstrap_utility(scorer, preds, n_boot=300)
    point = {k: scorer(p) for k, p in preds.items()}
    s = summarize(boot, point)
    assert ((s["lower_95"] <= s["utility"]) & (s["utility"] <= s["upper_95"])).all()
    c = compare(boot, "good", "noisy")
    assert c["lower_95"] > 0 and c["P(diff<=0)"] == 0


def test_identical_models_have_zero_difference(data):
    df, preds = data
    boot = bootstrap_utility(UtilityScorer(df), {"a": preds["good"], "b": preds["good"]}, n_boot=50)
    assert compare(boot, "a", "b")["diff"] == pytest.approx(0)
