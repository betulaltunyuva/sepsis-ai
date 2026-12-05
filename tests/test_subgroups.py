import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.metrics import UtilityScorer, alarm_rates
from sepsisai.subgroups import (apply_thresholds, bootstrap_auroc, equal_alarm_thresholds, group_thresholds,
                                patient_table)


def test_patient_table_groups():
    rows = []
    for pid, (age, gender, u1, u2, sepsis) in {
        "p1": (30, 0, 1, 0, 0), "p2": (50, 1, 0, 1, 1), "p3": (70, 1, np.nan, np.nan, 0), "p4": (85, 0, np.nan, 0, 0),
    }.items():
        for h in range(3):
            rows.append({"patient_id": pid, "hospital": "A", "hour": h, "Age": age, "Gender": gender,
                         "Unit1": u1, "Unit2": u2,
                         "SepsisLabel": int(sepsis and h == 2)})
    p = patient_table(pd.DataFrame(rows))
    assert list(p["age_group"]) == ["<45", "45-64", "65-79", "80+"]
    assert list(p["sex"]) == ["female", "male", "male", "female"]
    assert list(p["unit"]) == ["micu", "sicu", "unknown", "unknown"]  # p4: Unit2 = 0, Unit1 not recorded
    assert list(p["sepsis"]) == [0, 1, 0, 0]
    assert list(p["stay"]) == [3, 3, 3, 3]


def test_bootstrap_auroc_centered_on_point_estimate():
    rng = np.random.default_rng(0)
    codes = np.repeat(np.arange(400), 10)
    y = rng.random(codes.size) < 0.1
    s = y * 0.5 + rng.random(codes.size)
    boot = bootstrap_auroc(y, s, codes, n_boot=50)
    assert len(boot) == 50
    assert abs(np.median(boot) - roc_auc_score(y, s)) < 0.01


def two_group_frame(seed: int = 0):
    """Two groups: in the 'noisy' group non-septic patients also score high, so a higher threshold is needed."""
    rng = np.random.default_rng(seed)
    rows, scores, groups = [], [], []
    for pid in range(600):
        g = "noisy" if pid % 2 else "clean"
        septic = rng.random() < 0.2
        n = 30
        noise = 0.1 * rng.random()  # fixed noise per patient: the false-alarm rate changes smoothly with the threshold
        onset = 20 if septic else n
        for h in range(n):
            label = int(septic and h >= onset - 6)
            rows.append({"patient_id": pid, "SepsisLabel": label})
            base = 0.4 if g == "noisy" else 0.0
            scores.append(base + 0.5 * (septic and h >= onset - 12) + noise + 0.01 * rng.random())
            groups.append(g)
    return pd.DataFrame(rows), np.array(scores), np.array(groups)


def test_group_thresholds_beat_single_threshold():
    f, s, g = two_group_frame()
    grid = np.quantile(s, np.linspace(0.3, 0.99, 100))
    th = group_thresholds(f, s, g, grid, fallback=0.5)
    assert th["noisy"] > th["clean"]
    scorer = UtilityScorer(f)
    best_single = max(scorer(s >= t) for t in grid)
    assert scorer(apply_thresholds(s, g, th)) >= best_single
    # A group with few septic patients gets the fallback threshold
    assert group_thresholds(f, s, g, grid, fallback=0.123, min_septic=10_000) == {"clean": 0.123, "noisy": 0.123}


def test_equal_alarm_thresholds_balance_false_alarms():
    f, s, g = two_group_frame(1)
    grid = np.quantile(s, np.linspace(0.0, 0.999, 300))
    th = equal_alarm_thresholds(f, s, g, grid, target=10.0)
    pred = apply_thresholds(s, g, th)
    for grp in ("clean", "noisy"):
        m = g == grp
        rate = alarm_rates(UtilityScorer(f[m].reset_index(drop=True)), pred[m])["false_alarm_%"]
        assert abs(rate - 10.0) < 3
