"""Calibration: how well does the risk the model gives match the rate actually seen?

Discrimination (AUROC) measures putting patients in the right order; calibration measures whether the number
itself is right: of the hours where the model says "10% risk", do ~10% really carry the sepsis label?

The measures of this module (all hourly; with optional weights, so that patients redrawn in a patient-level
bootstrap can be passed as weights):
  E/O         expected / observed: mean prediction ÷ true rate. 1 = right on average, >1 = overestimates the risk
  citl        "calibration-in-the-large": log-odds shift with the slope fixed at 1. 0 = right, <0 = overestimates
  slope       calibration slope: b in the logistic fit y ~ a + b·logit(p). 1 = right,
              <1 = predictions too extreme (highs too high, lows too low), >1 = too cautious
  brier       ortalama (p - y)²
  ece         expected calibration error: |mean prediction - observed rate| over bins with equal numbers of hours

Recalibration: Platt (a 2-parameter logistic on the logit) and isotonic regression. Neither changes the order of
the scores (isotonic can only create ties), so AUROC stays the same; only the meaning of the number changes.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

EPS = 1e-9


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x) -> np.ndarray:
    # the tanh form does not overflow and was ~3x faster than scipy.special.expit here
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def newton_steps(x, y, w, a: float, b: float, slope: bool = True, steps: int = 2) -> tuple[float, float]:
    """A few plain Newton steps from the given point (no step halving).

    For the bootstrap: every draw is very close to the solution found on all the data; two Newton steps from there
    agree with the full solution to within ~1e-5 (the confidence intervals are ~1e-2 wide), but are much faster.
    """
    for _ in range(steps):
        p = sigmoid(a + b * x)
        r, h = w * (y - p), w * p * (1 - p) + 1e-12
        if slope:
            hx = h * x
            hess = np.array([[h.sum(), hx.sum()], [hx.sum(), (hx * x).sum()]])
            da, db = np.linalg.lstsq(hess, np.array([r.sum(), (r * x).sum()]), rcond=None)[0]
            a, b = a + da, b + db
        else:
            a += r.sum() / h.sum()
    return float(a), float(b)


def logistic_fit(x, y, weight=None, slope: bool = True, iters: int = 50, tol: float = 1e-7,
                 start: tuple[float, float] = (0.0, 1.0)) -> tuple[float, float]:
    """Weighted logistic regression with Newton's method.

    slope=True:  y ~ a + b·x          returns (a, b)
    slope=False: y ~ a + x  (offset)  returns (a, 1.0)
    Start (0, 1): converges in a few steps if the predictions are well calibrated. In the bootstrap, starting
    from the point estimate (start) cuts the number of steps further.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(x) if weight is None else np.asarray(weight, dtype=float)

    def loglik(a, b):
        z = a + b * x
        return float((w * (y * z - np.logaddexp(0, z))).sum())

    a, b = (float(start[0]), 1.0) if not slope else (float(start[0]), float(start[1]))
    current = loglik(a, b)
    for _ in range(iters):
        p = sigmoid(a + b * x)
        r, h = w * (y - p), w * p * (1 - p) + 1e-12
        if slope:
            grad = np.array([r.sum(), (r * x).sum()])
            hess = np.array([[h.sum(), (h * x).sum()], [(h * x).sum(), (h * x * x).sum()]])
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        else:
            step = np.array([r.sum() / h.sum(), 0.0])
        if np.abs(step).max() < tol:  # converged; do not chase rounding noise
            a, b = a + step[0], b + step[1]
            break
        # Step halving: shrink the step if the likelihood does not rise (Newton can overshoot on extreme predictions)
        for _ in range(30):
            new = loglik(a + step[0], b + step[1])
            if new >= current - 1e-10 * abs(current):
                break
            step = step / 2
        a, b, current = a + step[0], b + step[1], new
        if np.abs(step).max() < tol:
            break
    return float(a), float(b)


def ece(y, p, weight=None, n_bins: int = 20) -> float:
    """Expected calibration error with bins (in prediction order) holding equal numbers of hours."""
    curve = reliability_curve(y, p, weight=weight, n_bins=n_bins)
    return float((curve["weight"] * (curve["mean_pred"] - curve["observed"]).abs()).sum() / curve["weight"].sum())


def reliability_curve(y, p, weight=None, n_bins: int = 20) -> pd.DataFrame:
    """n_bins bins in prediction order: mean prediction, observed rate and total weight in each bin."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones_like(p) if weight is None else np.asarray(weight, dtype=float)
    order = np.argsort(p, kind="stable")
    cum = np.cumsum(w[order])
    # The bin follows the hour's position in the weighted order; then back to the original order of the hours
    bins = _unsort(np.minimum(((cum - w[order] / 2) / cum[-1] * n_bins).astype(int), n_bins - 1), order)
    df = pd.DataFrame({"bin": bins, "w": w, "wp": w * p, "wy": w * y})
    g = df.groupby("bin").sum()
    g = g[g["w"] > 0]
    return pd.DataFrame({"mean_pred": g["wp"] / g["w"], "observed": g["wy"] / g["w"], "weight": g["w"]}).reset_index()


def _unsort(values_in_sorted_order: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.empty_like(values_in_sorted_order)
    out[order] = values_in_sorted_order
    return out


def calibration_stats(y, p, weight=None, n_bins: int = 20) -> dict:
    """All calibration measures for one set of predictions (see the module docstring)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones_like(p) if weight is None else np.asarray(weight, dtype=float)
    observed = float((w * y).sum() / w.sum())
    expected = float((w * p).sum() / w.sum())
    lp = logit(p)
    citl, _ = logistic_fit(lp, y, w, slope=False)
    intercept, slope = logistic_fit(lp, y, w, slope=True)
    return {
        "observed": observed,
        "expected": expected,
        "e_o": expected / observed,
        "citl": citl,
        "intercept": intercept,
        "slope": slope,
        "brier": float((w * (p - y) ** 2).sum() / w.sum()),
        "ece": ece(y, p, w, n_bins),
    }


def bootstrap_calibration(y, p, patient_codes, n_boot: int = 200, seed: int = 42,
                          keys=("e_o", "citl", "slope")) -> pd.DataFrame:
    """Patient-level bootstrap: patients are drawn with replacement, and the draw count becomes the weight of their hours.

    Returns: one row per draw, the requested measures as columns. (ECE and Brier are not computed; slow and not needed.)
    """
    y, lp = np.asarray(y, dtype=float), logit(p)
    p = np.asarray(p, dtype=float)
    codes = np.asarray(patient_codes)
    n = codes.max() + 1
    citl0 = logistic_fit(lp, y, slope=False) if "citl" in keys else None
    slope0 = logistic_fit(lp, y, slope=True) if "slope" in keys else None
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes].astype(float)
        row = {}
        if "e_o" in keys:
            row["e_o"] = (w * p).sum() / (w * y).sum()
        if "citl" in keys:
            row["citl"] = newton_steps(lp, y, w, *citl0, slope=False)[0]
        if "slope" in keys:
            row["slope"] = newton_steps(lp, y, w, *slope0, slope=True)[1]
        rows.append(row)
    return pd.DataFrame(rows)


class PlattCalibrator:
    """p' = sigmoid(a + b·logit(p)). Two parameters: stable even with little data."""

    def fit(self, p, y, weight=None) -> "PlattCalibrator":
        self.a, self.b = logistic_fit(logit(p), y, weight, slope=True)
        return self

    def transform(self, p) -> np.ndarray:
        return sigmoid(self.a + self.b * logit(p))


class IsotonicCalibrator:
    """A monotone, piecewise-constant mapping. Flexible, but step-like and unstable with little data."""

    def fit(self, p, y, weight=None) -> "IsotonicCalibrator":
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.model.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float), sample_weight=weight)
        return self

    def transform(self, p) -> np.ndarray:
        return self.model.predict(np.asarray(p, dtype=float))


CALIBRATORS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}
