"""Alt grup analizi için ortak parçalar: hasta tablosu, gruplar ve hasta bazlı bootstrap AUROC.

Gruplar (PhysioNet 2019 alanlarından, hastanın ilk dolu değeri):
  age_group  <45, 45-64, 65-79, 80+
  sex        female (Gender = 0), male (Gender = 1)
  unit       micu (Unit1 = 1, dahili YBÜ), sicu (Unit2 = 1, cerrahi YBÜ), unknown (ikisi de kayıtlı değil)
  hospital   A, B
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sepsisai.config import LABEL, SEED

AGE_BINS, AGE_LABELS = [0, 45, 65, 80, 200], ["<45", "45-64", "65-79", "80+"]
UNIT_COLS = ["Unit1", "Unit2"]


def patient_table(data: pd.DataFrame) -> pd.DataFrame:
    """Hasta başına demografi ve gruplar. data: patient_id, hospital, hour, Age, Gender, Unit1, Unit2, SepsisLabel."""
    p = data.groupby("patient_id", sort=False).agg(
        hospital=("hospital", "first"), age=("Age", "first"), gender=("Gender", "first"),
        unit1=("Unit1", "first"), unit2=("Unit2", "first"), sepsis=(LABEL, "max"), stay=("hour", "size"))
    p["hospital"] = p["hospital"].astype(str)
    p["age_group"] = pd.cut(p["age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str)
    p["sex"] = np.where(p["gender"] == 1, "male", "female")
    p["unit"] = np.select([p["unit1"] == 1, p["unit2"] == 1], ["micu", "sicu"], "unknown")
    return p


def bootstrap_auroc(y, s, codes, n_boot: int = 200, seed: int = SEED) -> np.ndarray:
    """Hasta bazlı bootstrap AUROC: hastaların çekilme sayısı, saatlerine ağırlık olarak verilir."""
    n = codes.max() + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        out.append(roc_auc_score(y, s, sample_weight=w))
    return np.array(out)
