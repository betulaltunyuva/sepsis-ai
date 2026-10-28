"""Hasta bazlı bootstrap ile utility güven aralıkları.

Neden hasta bazlı? Aynı hastanın saatleri birbirinden bağımsız değil; saatleri ayrı ayrı yeniden
örneklemek belirsizliği olduğundan küçük gösterir. Bu yüzden hastalar iadeli olarak yeniden çekilir
ve her çekilişte normalize utility yeniden hesaplanır.

Eşleştirilmiş (paired) karşılaştırma: iki model aynı çekilişte aynı hastalarla değerlendirilir;
böylece "A modeli B'den iyi mi?" sorusunun belirsizliği doğru ölçülür.
"""

import numpy as np
import pandas as pd

from sepsisai.config import SEED
from sepsisai.metrics import UtilityScorer


def bootstrap_utility(scorer: UtilityScorer, predictions: dict[str, np.ndarray],
                      n_boot: int = 1000, seed: int = SEED, chunk: int = 100) -> pd.DataFrame:
    """Her satır bir bootstrap çekilişi, her sütun bir model: normalize utility."""
    obs = np.stack([scorer.patient_raw(p) for p in predictions.values()])  # (model, hasta)
    best, inaction = scorer.best_pp, scorer.inaction_pp
    n = len(best)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(k)])  # (k, hasta)
        num = counts @ obs.T - (counts @ inaction)[:, None]
        den = (counts @ best - counts @ inaction)[:, None]
        out.append(num / den)
    return pd.DataFrame(np.vstack(out), columns=list(predictions))


def summarize(boot: pd.DataFrame, point: dict[str, float]) -> pd.DataFrame:
    """Nokta tahmini ve %95 güven aralığı."""
    return pd.DataFrame({
        "utility": pd.Series(point),
        "alt_%95": boot.quantile(0.025),
        "üst_%95": boot.quantile(0.975),
    })


def compare(boot: pd.DataFrame, a: str, b: str) -> dict:
    """a - b farkı: nokta tahmini (bootstrap ortalaması), %95 aralık, ve farkın <= 0 olma oranı."""
    diff = boot[a] - boot[b]
    return {
        "fark": float(diff.mean()),
        "alt_%95": float(diff.quantile(0.025)),
        "üst_%95": float(diff.quantile(0.975)),
        "P(fark<=0)": float((diff <= 0).mean()),
    }
