"""Checks that the vectorized utility gives exactly the same result as the official PhysioNet code."""

import numpy as np
import pandas as pd
import pytest

from sepsisai.metrics import UtilityScorer, alarm_rates, alarm_summary, normalized_utility, patient_utility


def reference_utility(labels, predictions, dt_early=-12, dt_optimal=-6, dt_late=3.0,
                      max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0):
    """The loop version of compute_prediction_utility from the official evaluate_sepsis_score.py."""
    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")

    m_1 = float(max_u_tp) / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    u = np.zeros(len(labels))
    for t in range(len(labels)):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return np.sum(u)


def random_patient(rng):
    n = int(rng.integers(1, 120))
    labels = np.zeros(n, dtype=int)
    if rng.random() < 0.5:
        labels[int(rng.integers(0, n)):] = 1  # once SepsisLabel becomes 1 it stays 1
    predictions = rng.random(n) < rng.random()
    return labels, predictions


@pytest.mark.parametrize("seed", range(5))
def test_patient_utility_matches_reference(seed):
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        labels, predictions = random_patient(rng)
        assert patient_utility(labels, predictions) == pytest.approx(reference_utility(labels, predictions))


def reference_normalized(patients):
    """The normalization of the official evaluate_sepsis_score.py, looping patient by patient."""
    observed = best = inaction = 0.0
    for labels, predictions in patients:
        n = len(labels)
        best_pred = np.zeros(n)
        if labels.any():
            t_sepsis = np.argmax(labels) + 6
            best_pred[max(0, t_sepsis - 12): min(t_sepsis + 3 + 1, n)] = 1
        observed += reference_utility(labels, predictions)
        best += reference_utility(labels, best_pred)
        inaction += reference_utility(labels, np.zeros(n))
    return (observed - inaction) / (best - inaction)


@pytest.mark.parametrize("seed", range(5))
def test_vectorized_normalized_matches_reference(seed):
    rng = np.random.default_rng(100 + seed)
    patients = [random_patient(rng) for _ in range(300)]
    df = pd.DataFrame({
        "patient_id": np.concatenate([[i] * len(lab) for i, (lab, _) in enumerate(patients)]),
        "SepsisLabel": np.concatenate([lab for lab, _ in patients]),
        "pred": np.concatenate([p for _, p in patients]),
    })
    assert normalized_utility(df, "pred") == pytest.approx(reference_normalized(patients))


def test_alarm_summary_counts():
    # Patient s: the label turns 1 at hour 10 -> t_sepsis = 16, ideal window 4..19
    # Patient n: not septic
    s_pred = np.zeros(30, dtype=bool)
    s_pred[[1, 2, 10, 11, 12]] = True   # 1-2: too early; 10-12: in the window
    n_pred = np.zeros(24, dtype=bool)
    n_pred[[5, 7]] = True                # two separate false alarms
    df = pd.DataFrame({
        "patient_id": ["s"] * 30 + ["n"] * 24,
        "SepsisLabel": [0] * 10 + [1] * 20 + [0] * 24,
        "pred": np.r_[s_pred, n_pred],
    })
    m = alarm_summary(df, "pred")
    assert m["timely_%"] == 100
    assert m["too_early_%"] == 100     # first alarm at hour 1, t_sepsis-15
    assert m["false_alarm_%"] == 100
    assert m["alarm_hours_per_day"] == pytest.approx(7 / (54 / 24))
    assert m["new_alarms_per_day"] == pytest.approx(4 / (54 / 24))  # 1-2, 10-12, 5, 7


def test_alarm_rates_match_alarm_summary():
    rng = np.random.default_rng(3)
    rows = []
    for pid in range(300):
        labels, preds = random_patient(rng)
        rows += [{"patient_id": pid, "SepsisLabel": lab, "pred": p} for lab, p in zip(labels, preds)]
    df = pd.DataFrame(rows)
    fast = alarm_rates(UtilityScorer(df), df["pred"].to_numpy())
    slow = alarm_summary(df, "pred")
    assert fast["timely_%"] == pytest.approx(slow["timely_%"])
    assert fast["false_alarm_%"] == pytest.approx(slow["false_alarm_%"])


def test_normalized_utility_bounds():
    rng = np.random.default_rng(42)
    rows = []
    for pid in range(200):
        labels, _ = random_patient(rng)
        rows += [{"patient_id": pid, "SepsisLabel": lab} for lab in labels]
    df = pd.DataFrame(rows)

    # Never alarming is 0 by definition
    assert normalized_utility(df.assign(p=False), "p") == pytest.approx(0.0)

    # A perfect prediction is 1 by definition: alarm from 12 hours before to 3 hours after t_sepsis
    df["hour"] = df.groupby("patient_id").cumcount()
    first = df[df["SepsisLabel"] == 1].groupby("patient_id")["hour"].min() + 6
    t_sep = df["patient_id"].map(first)
    df["best"] = (df["hour"] >= t_sep - 12) & (df["hour"] <= t_sep + 3)
    assert normalized_utility(df, "best") == pytest.approx(1.0)
