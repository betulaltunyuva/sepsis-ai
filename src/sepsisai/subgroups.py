"""Alt grup analizi için ortak parçalar: hasta tablosu, gruplar, hasta bazlı bootstrap AUROC ve grup bazında eşik.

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
from sepsisai.metrics import UtilityScorer, alarm_rates, best_threshold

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


def group_thresholds(frame: pd.DataFrame, score: np.ndarray, groups: np.ndarray, grid, fallback: float,
                     min_septic: int = 10) -> dict[str, float]:
    """Her grup için utility'yi en yüksek yapan eşik (frame: patient_id, SepsisLabel; satırlar hasta içinde sıralı).

    Ham utility gruplar üzerinde toplanabildiği için, her grubu ayrı ayrı en iyi yapmak toplam utility'yi de en iyi
    yapar. Sepsis hastası min_septic'ten az olan grupta eşik seçmek gürültülü olur; o grup fallback eşiğini alır.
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
    """Her grupta, sepsis olmayan hastaların yanlış alarm oranını (%) hedefe en çok yaklaştıran eşik."""
    out = {}
    grid = np.unique(grid)
    for g in pd.unique(groups):
        m = groups == g
        scorer = UtilityScorer(frame[m].reset_index(drop=True))
        rates = np.array([alarm_rates(scorer, score[m] >= th)["false_alarm_%"] for th in grid])
        out[str(g)] = float(grid[np.argmin(np.abs(rates - target))])
    return out


def apply_thresholds(score: np.ndarray, groups: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    """Her satıra kendi grubunun eşiğini uygular."""
    th = pd.Series(groups).map(thresholds).to_numpy(dtype=float)
    return np.asarray(score) >= th
