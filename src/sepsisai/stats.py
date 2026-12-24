"""Utility confidence intervals with a patient-level bootstrap.

Why patient-level? The hours of one patient are not independent of each other; resampling hours one by one
makes the uncertainty look smaller than it is. So patients are drawn again with replacement, and the normalized
utility is recomputed for every draw.

Paired comparison: two models are evaluated on the same patients in the same draw, so the uncertainty of
"is model A better than model B?" is measured correctly.

Many comparisons: with 20 independent tests at the 5% level and no real difference, the chance of at least one
"significant" result is 64%. holm() keeps the chance of any false positive in a family of tests at or below 5%.
"""

from statistics import NormalDist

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


def patient_auprc_se(y: np.ndarray, score: np.ndarray, patients: np.ndarray, n_boot: int = 200, seed: int = SEED) -> float:
    """Standard error of the average precision over patient-level bootstrap resamples."""
    order = np.argsort(-score, kind="stable")
    y, ids = np.asarray(y, float)[order], pd.factorize(patients)[0][order]
    last = np.append(np.flatnonzero(np.diff(score[order])), len(y) - 1)   # rows with equal scores count together
    n = ids.max() + 1
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[ids]
        tp, seen = np.cumsum(w * y)[last], np.cumsum(w)[last]
        out.append(np.sum(np.diff(tp, prepend=0) * tp / np.maximum(seen, 1)) / max(tp[-1], 1))
    return float(np.std(out, ddof=1))


def interval_p(diff, lower_95, upper_95) -> np.ndarray:
    """Two-sided p-value from an estimate and its 95% interval, by the normal approximation.

    The share of bootstrap draws below zero cannot go under 1 / n_boot, which is too coarse for a correction over
    many tests; the width of the interval gives the standard error without that floor.
    """
    diff, lower_95, upper_95 = (np.asarray(x, dtype=float) for x in (diff, lower_95, upper_95))
    se = (upper_95 - lower_95) / (2 * NormalDist().inv_cdf(0.975))
    return np.vectorize(lambda z: 2 * NormalDist().cdf(-abs(z)), otypes=[float])(diff / se)


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values, in the input order. Valid for dependent tests (the same patients are reused)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    steps = p[order] * np.arange(len(p), 0, -1)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(steps))
    return out
