import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.subgroups import bootstrap_auroc, patient_table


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
    assert list(p["unit"]) == ["micu", "sicu", "unknown", "unknown"]  # p4: Unit2 = 0, Unit1 kayıtlı değil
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
