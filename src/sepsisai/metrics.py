"""Evaluation metrics: the official PhysioNet 2019 utility score + AUROC/AUPRC.

Why does the utility score matter?
  On plain accuracy the "never alarm" strategy scores 98%. The utility score rewards
  timing instead: an alarm 12-6 hours before sepsis gets full credit, a late alarm
  less, a missed sepsis is penalized, and an unnecessary alarm gets a small penalty.
  Normalized score: 1 = perfect, 0 = never alarming, negative = worse than that.

Official definition: https://physionet.org/content/challenge-2019/1.0.0/ (evaluate_sepsis_score.py)
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# Official parameters (in hours, relative to t_sepsis)
DT_EARLY = -12     # an alarm before this is "too early" -> treated like a false alarm
DT_OPTIMAL = -6    # the most valuable moment for an alarm
DT_LATE = 3        # hours after this no longer count
MAX_U_TP = 1.0
MIN_U_FN = -2.0
U_FP = -0.05
U_TN = 0.0


def patient_utility(labels: np.ndarray, predictions: np.ndarray) -> float:
    """Utility sum of one patient (a vectorized version of the official compute_prediction_utility)."""
    labels = np.asarray(labels, dtype=bool)
    predictions = np.asarray(predictions, dtype=bool)
    t = np.arange(len(labels))

    if not labels.any():
        return float(np.sum(np.where(predictions, U_FP, U_TN)))

    t_sepsis = np.argmax(labels) - DT_OPTIMAL
    dt = t - t_sepsis

    # True alarm (TP): a line that rises in the early window and falls after the optimum
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    tp = np.where(dt <= DT_OPTIMAL, np.maximum(m1 * (dt - DT_EARLY), U_FP), m2 * (dt - DT_LATE))

    # Missed sepsis (FN): a penalty that grows after the optimal moment
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    fn = np.where(dt <= DT_OPTIMAL, 0.0, m3 * (dt - DT_OPTIMAL))

    u = np.where(predictions, tp, fn)
    u[dt > DT_LATE] = 0.0  # hours after t_sepsis + 3 do not count
    return float(u.sum())


class UtilityScorer:
    """Computes the normalized utility of a dataset quickly (all rows at once).

    Patient information (septic or not, distance to t_sepsis) is computed once; then the score of each
    prediction vector takes a single numpy operation. It can be called hundreds of times in a threshold search.
    The rows of df must be in hour order within each patient.
    """

    def __init__(self, df: pd.DataFrame, label_col: str = "SepsisLabel", patient_col: str = "patient_id"):
        pid = df[patient_col].to_numpy()
        labels = df[label_col].to_numpy(dtype=bool)
        t = df.groupby(patient_col, sort=False).cumcount().to_numpy()
        first_pos = pd.Series(np.where(labels, t, np.inf)).groupby(pid, sort=False).transform("min").to_numpy()
        self.septic = np.isfinite(first_pos)
        self.dt = np.where(self.septic, t - (first_pos - DT_OPTIMAL), 0.0)

        m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
        m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
        m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
        dt, counted = self.dt, self.dt <= DT_LATE
        tp = np.where(dt <= DT_OPTIMAL, np.maximum(m1 * (dt - DT_EARLY), U_FP), m2 * (dt - DT_LATE))
        fn = np.where(dt <= DT_OPTIMAL, 0.0, m3 * (dt - DT_OPTIMAL))
        # Utility earned per row "if it alarms" and "if it does not"
        self.u_alarm = np.where(self.septic, np.where(counted, tp, 0.0), U_FP)
        self.u_silent = np.where(self.septic, np.where(counted, fn, 0.0), U_TN)

        self.inaction = self.u_silent.sum()
        best = self.septic & (dt >= DT_EARLY) & (dt <= DT_LATE)
        self.best = self.score_raw(best)

        # Per-patient parts (for bootstrap confidence intervals)
        self.codes, self.patient_ids = pd.factorize(pid)
        self.inaction_pp = self.patient_raw(np.zeros(len(pid), dtype=bool))
        self.best_pp = self.patient_raw(best)

    def score_raw(self, predictions) -> float:
        predictions = np.asarray(predictions, dtype=bool)
        return float(np.where(predictions, self.u_alarm, self.u_silent).sum())

    def patient_raw(self, predictions) -> np.ndarray:
        """Raw utility sum of every patient (order: self.patient_ids)."""
        u = np.where(np.asarray(predictions, dtype=bool), self.u_alarm, self.u_silent)
        return np.bincount(self.codes, weights=u, minlength=len(self.patient_ids))

    def __call__(self, predictions) -> float:
        return (self.score_raw(predictions) - self.inaction) / (self.best - self.inaction)


def normalized_utility(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel",
                       patient_col: str = "patient_id") -> float:
    """Normalized utility over all patients. The rows of df must be in hour order within each patient."""
    return UtilityScorer(df, label_col, patient_col)(df[pred_col].to_numpy())


def best_threshold(df: pd.DataFrame, score_col: str, thresholds=None, **kwargs) -> tuple[float, float]:
    """Finds the threshold that maximizes utility. Use it on the validation set only!"""
    if thresholds is None:
        thresholds = np.quantile(df[score_col], np.linspace(0.50, 0.999, 200))
    scorer = UtilityScorer(df, **kwargs)
    scores = df[score_col].to_numpy()
    results = [(float(th), scorer(scores >= th)) for th in np.unique(thresholds)]
    return max(results, key=lambda r: r[1])


def alarm_summary(df: pd.DataFrame, pred_col: str, label_col: str = "SepsisLabel",
                  patient_col: str = "patient_id") -> dict:
    """Alarm burden from the clinical side: the patient-level picture that hour-by-hour utility does not show.

    timely_%              septic patients with at least one alarm in the ideal window (t_sepsis -12 .. +3 h)
    too_early_%           septic patients whose first alarm comes more than 12 hours before t_sepsis
    false_alarm_%         non-septic patients with at least one alarm
    new_alarms_per_day    newly starting alarms per patient-day (0 -> 1 switches; the alarms a nurse hears)
    """
    pid = df[patient_col].to_numpy()
    pred = df[pred_col].to_numpy(dtype=bool)
    labels = df[label_col].to_numpy(dtype=bool)
    t = df.groupby(patient_col, sort=False).cumcount().to_numpy()
    first_pos = pd.Series(np.where(labels, t, np.inf)).groupby(pid, sort=False).transform("min").to_numpy()
    septic = np.isfinite(first_pos)
    dt = np.where(septic, t - (first_pos - DT_OPTIMAL), np.nan)

    new_patient = np.r_[True, pid[1:] != pid[:-1]]
    prev = np.r_[False, pred[:-1]] & ~new_patient
    onsets = pred & ~prev

    per = pd.DataFrame({
        "pid": pid, "septic": septic, "alarm": pred,
        "in_window": pred & septic & (dt >= DT_EARLY) & (dt <= DT_LATE),
        "alarm_dt": np.where(pred, dt, np.nan),
    }).groupby("pid", sort=False).agg(septic=("septic", "first"), any_alarm=("alarm", "any"),
                                     in_window=("in_window", "any"), first_dt=("alarm_dt", "min"))
    s, n = per[per["septic"]], per[~per["septic"]]
    patient_days = len(df) / 24
    return {
        "timely_%": 100 * s["in_window"].mean(),
        "too_early_%": 100 * (s["first_dt"] < DT_EARLY).mean(),
        "false_alarm_%": 100 * n["any_alarm"].mean(),
        "alarm_hours_per_day": pred.sum() / patient_days,
        "new_alarms_per_day": onsets.sum() / patient_days,
    }


def alarm_rates(scorer: UtilityScorer, predictions) -> dict:
    """The two patient rates of alarm_summary, using a ready UtilityScorer (can be called hundreds of times in a threshold search).

    timely_%        septic patients with at least one alarm in the ideal window (t_sepsis -12 .. +3 h)
    false_alarm_%   non-septic patients with at least one alarm
    """
    pred = np.asarray(predictions, dtype=bool)
    n = len(scorer.patient_ids)
    septic = np.bincount(scorer.codes, weights=scorer.septic, minlength=n) > 0
    any_alarm = np.bincount(scorer.codes, weights=pred, minlength=n) > 0
    window = pred & scorer.septic & (scorer.dt >= DT_EARLY) & (scorer.dt <= DT_LATE)
    timely = np.bincount(scorer.codes, weights=window, minlength=n) > 0
    return {"timely_%": 100 * timely[septic].mean() if septic.any() else float("nan"),
            "false_alarm_%": 100 * any_alarm[~septic].mean() if (~septic).any() else float("nan")}


def evaluate(df: pd.DataFrame, score_col: str, threshold: float, label_col: str = "SepsisLabel") -> dict:
    """Returns all metrics for one score column."""
    y = df[label_col].to_numpy()
    s = df[score_col].to_numpy(dtype=float)
    pred = s >= threshold
    alarms_per_day = pred.sum() / (len(df) / 24)
    return {
        "utility": normalized_utility(df.assign(_pred=pred), "_pred", label_col=label_col),
        "auroc": roc_auc_score(y, s) if len(np.unique(s)) > 1 else 0.5,
        "auprc": average_precision_score(y, s),
        "alarm_rate_%": 100 * pred.mean(),
        "alarm_hours_per_patient_day": alarms_per_day,
    }
