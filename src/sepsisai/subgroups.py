"""Shared pieces for subgroup analysis: patient table, groups, patient-level bootstrap AUROC and per-group thresholds.

Groups (from the PhysioNet 2019 fields, the patient's first non-empty value):
  age_group  <45, 45-64, 65-79, 80+
  sex        female (Gender = 0), male (Gender = 1)
  unit       micu (Unit1 = 1, medical ICU), sicu (Unit2 = 1, surgical ICU), unknown (neither recorded)
  hospital   A, B
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import LABEL, SEED
from sepsisai.metrics import UtilityScorer, alarm_rates, best_threshold

AGE_BINS, AGE_LABELS = [0, 45, 65, 80, 200], ["<45", "45-64", "65-79", "80+"]
UNIT_COLS = ["Unit1", "Unit2"]


def patient_table(data: pd.DataFrame) -> pd.DataFrame:
    """Demographics and groups per patient. data: patient_id, hospital, hour, Age, Gender, Unit1, Unit2, SepsisLabel."""
    p = data.groupby("patient_id", sort=False).agg(
        hospital=("hospital", "first"), age=("Age", "first"), gender=("Gender", "first"),
        unit1=("Unit1", "first"), unit2=("Unit2", "first"), sepsis=(LABEL, "max"), stay=("hour", "size"))
    p["hospital"] = p["hospital"].astype(str)
    p["age_group"] = pd.cut(p["age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    p["sex"] = np.where(p["gender"] == 1, "male", "female")
    p["unit"] = np.select([p["unit1"] == 1, p["unit2"] == 1], ["micu", "sicu"], "unknown")
    return p


def bootstrap_auroc(y, s, codes, n_boot: int = 200, seed: int = SEED) -> np.ndarray:
    """Patient-level bootstrap AUROC: the number of times a patient is drawn becomes the weight of their hours."""
    n = codes.max() + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        out.append(roc_auc_score(y, s, sample_weight=w))
    return np.array(out)


def group_thresholds(frame: pd.DataFrame, score: np.ndarray, groups: np.ndarray, grid, fallback: float,
                     min_septic: int = 10) -> dict[str, float]:
    """The threshold that maximizes utility in each group (frame: patient_id, SepsisLabel; rows in order within each patient).

    Because raw utility adds up over groups, making each group as good as possible also maximizes the total
    utility. Choosing a threshold in a group with fewer than min_septic septic patients is noisy; that group gets the fallback threshold.
    """
    out = {}
    for g in pd.unique(groups):
        m = groups == g
        f = frame[m].reset_index(drop=True)
        septic = f.groupby("patient_id", sort=False)[LABEL].max().sum()
        out[str(g)] = (float(best_threshold(f.assign(s=score[m]), "s", thresholds=grid)[0])
                       if septic >= min_septic else float(fallback))
    return out


def equal_alarm_thresholds(frame: pd.DataFrame, score: np.ndarray, groups: np.ndarray, grid,
                           target: float) -> dict[str, float]:
    """In each group, the threshold that brings the false-alarm rate (%) of non-septic patients closest to the target."""
    out = {}
    grid = np.unique(grid)
    for g in pd.unique(groups):
        m = groups == g
        scorer = UtilityScorer(frame[m].reset_index(drop=True))
        rates = np.array([alarm_rates(scorer, score[m] >= th)["false_alarm_%"] for th in grid])
        out[str(g)] = float(grid[np.argmin(np.abs(rates - target))])
    return out


def apply_thresholds(score: np.ndarray, groups: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Applies its group's threshold to every row."""
    th = pd.Series(groups).map(thresholds).to_numpy(dtype=float)
    return np.asarray(score) >= th
