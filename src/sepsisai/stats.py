"""Utility confidence intervals with a patient-level bootstrap.

Why patient-level? The hours of one patient are not independent of each other; resampling hours one by one
makes the uncertainty look smaller than it is. So patients are drawn again with replacement, and the normalized
utility is recomputed for every draw.

Paired comparison: two models are evaluated on the same patients in the same draw, so the uncertainty of
"is model A better than model B?" is measured correctly.
"""

import numpy as np
import pandas as pd

from sepsisai.config import SEED
from sepsisai.metrics import UtilityScorer


def bootstrap_utility(scorer: UtilityScorer, predictions: dict[str, np.ndarray],
                      n_boot: int = 1000, seed: int = SEED, chunk: int = 100) -> pd.DataFrame:
    """Each row is one bootstrap draw, each column one model: normalized utility."""
    obs = np.stack([scorer.patient_raw(p) for p in predictions.values()])  # (model, patient)
    best, inaction = scorer.best_pp, scorer.inaction_pp
    n = len(best)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, n_boot, chunk):
        k = min(chunk, n_boot - start)
        counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(k)])  # (k, patient)
        num = counts @ obs.T - (counts @ inaction)[:, None]
        den = (counts @ best - counts @ inaction)[:, None]
        out.append(num / den)
    return pd.DataFrame(np.vstack(out), columns=list(predictions))


def summarize(boot: pd.DataFrame, point: dict[str, float]) -> pd.DataFrame:
    """Point estimate and 95% confidence interval."""
    return pd.DataFrame({
        "utility": pd.Series(point),
        "lower_95": boot.quantile(0.025),
        "upper_95": boot.quantile(0.975),
    })


def compare(boot: pd.DataFrame, a: str, b: str) -> dict:
    """The difference a - b: point estimate (bootstrap mean), 95% interval, and the share of draws with difference <= 0."""
    diff = boot[a] - boot[b]
    return {
        "diff": float(diff.mean()),
        "lower_95": float(diff.quantile(0.025)),
        "upper_95": float(diff.quantile(0.975)),
        "P(diff<=0)": float((diff <= 0).mean()),
    }
