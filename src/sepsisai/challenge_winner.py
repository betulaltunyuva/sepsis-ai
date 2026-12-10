"""A re-implementation of the PhysioNet/CinC 2019 winning entry ("Can I get your signature?", Morrill et al.).

The team's code is public (https://physionet.org/content/challenge-2019/1.0.0/sources/, CanIgetyoursignature.zip,
"physionet_submission_6"). It needs Python 3.6/3.7 and 2019 library versions (esig 0.6, LightGBM 2.2), so it is
re-written here with numpy, following their code and the configuration of their submitted model
(models/experiments/main/new_solution_6/1/config.json, model parameters read from the submitted model):

  * 40 raw columns, including ICULOS and HospAdmTime, carried forward within each patient
  * 28 measurement counts (Temp + 27 laboratory values) divided by ICULOS: "sampling rate"
  * derived values: ShockIndex, BUN/CR, SaO2/FiO2, SOFA, SOFA deterioration over 24 h
  * the number of measurements in the last 7 hours (28)
  * 2nd and 3rd moments of all 73 columns over an 8-hour window (146)
  * order-3 log-signatures of the lead-lag paths of SOFA, BUN/CR and SaO2/FiO2 over an 8-hour window (15)
  * max and min of the 7 vital signs over the last 5 hours (14)

  276 features in the order of the submitted model. The model is a LightGBM *regressor* trained on the per-hour
  utility gain of raising an alarm (utility_target); an alarm is raised when its output exceeds a threshold.

Windows are padded at the start with the patient's first row, as in their MakePaths(method="fixed").
"""

import warnings

import numpy as np
import pandas as pd

from sepsisai.metrics import DT_EARLY, DT_LATE, DT_OPTIMAL, MAX_U_TP, MIN_U_FN, U_FP

RAW = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2",
       "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose",
       "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
       "Fibrinogen", "Platelets", "Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
COUNTED = ["Temp", "EtCO2", "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos",
           "Calcium", "Chloride", "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate",
           "Potassium", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
DERIVED = ["ShockIndex", "BUN/CR", "SaO2/FiO2", "SOFA", "SOFA_deterioration"]
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
SIGNATURE_COLS = ["SOFA", "BUN/CR", "SaO2/FiO2"]
LOOKBACK = 7            # windows of LOOKBACK + 1 = 8 hours
MAX_MIN_LOOKBACK = 5
MOMENTS = [2, 3]

# Parameters of the submitted model (read from its saved LightGBM parameters); 1000 trees
LGBM_PARAMS = {
    "objective": "regression", "learning_rate": 0.013, "num_leaves": 41, "max_depth": 6,
    "min_data_in_leaf": 173, "min_sum_hessian_in_leaf": 35, "feature_fraction": 0.58847,
    "bagging_fraction": 0.477871, "bagging_freq": 0, "verbose": -1,
}
NUM_TREES = 1000


def feature_names() -> list[str]:
    base = RAW + [f"{c}_count" for c in COUNTED] + DERIVED
    return (base
            + [f"{c}_count_7h" for c in COUNTED]
            + [f"{c}_moment{m}" for m in MOMENTS for c in base]
            + [f"{c}_logsig{i}" for c in SIGNATURE_COLS for i in range(1, 6)]
            + [f"{c}_max5h" for c in VITALS] + [f"{c}_min5h" for c in VITALS])


def _positions(pid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row position within the patient and the index of the patient's first row (rows sorted by patient, hour)."""
    n = len(pid)
    new = np.r_[True, pid[1:] != pid[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    return np.arange(n) - start, start


def _lagged(values: np.ndarray, pos: np.ndarray, start: np.ndarray, k: int, pad: bool) -> np.ndarray:
    """values at k hours earlier; before the first row: the first row (pad) or NaN."""
    idx = start + np.maximum(pos - k, 0)
    out = values[idx]
    if not pad:
        out = out.astype(float, copy=True)
        out[pos < k] = np.nan
    return out


def sofa(df: pd.DataFrame) -> np.ndarray:
    """SOFA as in their DerivedFeatures.SOFA (platelets, bilirubin, MAP, creatinine; NaN counts as normal)."""
    s = np.zeros(len(df))
    p, b, m, c = (df[x].to_numpy() for x in ["Platelets", "Bilirubin_total", "MAP", "Creatinine"])
    with np.errstate(invalid="ignore"):
        s += ((100 <= p) & (p < 150)) * 1 + ((50 <= p) & (p < 100)) * 2 + ((20 <= p) & (p < 50)) * 3 + (p < 20) * 4
        s += ((1.2 <= b) & (b <= 1.9)) * 1 + ((1.9 < b) & (b <= 5.9)) * 2 + ((5.9 < b) & (b <= 11.9)) * 3 + (b > 11.9) * 4
        s += (m < 70) * 1
        s += ((1.2 <= c) & (c <= 1.9)) * 1 + ((1.9 < c) & (c <= 3.4)) * 2 + ((3.4 < c) & (c <= 4.9)) * 3 + (c > 4.9) * 4
    return s


def leadlag_logsig(windows: np.ndarray) -> np.ndarray:
    """Order-3 log-signature of the lead-lag path of each row of `windows` (n x T), in the Hall basis
    1, 2, [1,2], [1,[1,2]], [2,[1,2]] (as esig's stream2logsig). Leading NaNs (no measurement yet) are dropped,
    as their DropNa step does; an all-NaN window gives zeros."""
    n, T = windows.shape
    s1, s2, s3 = np.zeros((n, 2)), np.zeros((n, 2, 2)), np.zeros((n, 2, 2, 2))
    d_all = np.diff(windows, axis=1)
    d_all[~np.isfinite(d_all) & np.isnan(windows[:, :-1])] = 0.0   # path starts at the first measured value
    for k in range(T - 1):
        d = d_all[:, k]
        for a in (0, 1):                     # the lead coordinate moves first, then the lag coordinate
            s3[:, :, :, a] += s2 * d[:, None, None]
            s3[:, :, a, a] += s1 * (d ** 2 / 2)[:, None]
            s3[:, a, a, a] += d ** 3 / 6
            s2[:, :, a] += s1 * d[:, None]
            s2[:, a, a] += d ** 2 / 2
            s1[:, a] += d
    outer = np.einsum
    l2 = s2 - outer("ni,nj->nij", s1, s1) / 2
    l3 = (s3 - (outer("ni,njk->nijk", s1, s2) + outer("nij,nk->nijk", s2, s1)) / 2
          + outer("ni,nj,nk->nijk", s1, s1, s1) / 3)
    return np.column_stack([s1[:, 0], s1[:, 1], l2[:, 0, 1], l3[:, 0, 0, 1], -l3[:, 0, 1, 1]])


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """276 winner features for every row of `raw` (sorted by patient_id, hour; columns as in sepsis.parquet)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN windows give NaN, as in their code
        return _build_features(raw)


def _build_features(raw: pd.DataFrame) -> pd.DataFrame:
    pid = raw["patient_id"].to_numpy()
    pos, start = _positions(pid)
    groups = raw["patient_id"]

    counts = raw[COUNTED].notna().groupby(groups).cumsum().astype(float).to_numpy()
    df = raw[RAW].groupby(groups).ffill()
    df["ShockIndex"] = df["HR"] / df["SBP"]
    df["BUN/CR"] = df["BUN"] / df["Creatinine"]
    df["SaO2/FiO2"] = df["SaO2"] / df["FiO2"]
    s = sofa(df)
    prev_min = np.nanmin(np.column_stack([_lagged(s, pos, start, k, pad=False) for k in range(1, 24)]), axis=1)
    det = s - prev_min
    det[det < 0] = 0
    df["SOFA"], df["SOFA_deterioration"] = s, det

    base = np.column_stack([df[RAW].to_numpy(float), counts, df[DERIVED].to_numpy(float)])   # 73 columns
    base_names = RAW + [f"{c}_count" for c in COUNTED] + DERIVED
    window = [start + np.maximum(pos - k, 0) for k in range(LOOKBACK, -1, -1)]               # oldest -> newest

    first = base.astype(np.float32)
    first[:, len(RAW):len(RAW) + len(COUNTED)] = counts / df["ICULOS"].to_numpy(float)[:, None]
    out = [first]
    count_7h = counts - counts[window[0]]
    count_7h[pos < LOOKBACK] = np.nan
    out.append(count_7h.astype(np.float32))

    moments = {m: np.empty(base.shape, np.float32) for m in MOMENTS}
    for j in range(base.shape[1]):
        w = np.column_stack([base[idx, j] for idx in window])
        centred = w - w.mean(axis=1, keepdims=True)
        for m in MOMENTS:
            moments[m][:, j] = (centred ** m).sum(axis=1) / LOOKBACK
    out += [moments[m] for m in MOMENTS]

    for c in SIGNATURE_COLS:
        j = base_names.index(c)
        out.append(leadlag_logsig(np.column_stack([base[idx, j] for idx in window])).astype(np.float32))

    vit = df[VITALS].to_numpy(float)
    lagged = np.stack([_lagged(vit, pos, start, k, pad=False) for k in range(MAX_MIN_LOOKBACK)], axis=2)
    enough = (~np.isnan(lagged)).sum(axis=2) >= 2
    out.append(np.where(enough, np.nanmax(lagged, axis=2), np.nan).astype(np.float32))
    out.append(np.where(enough, np.nanmin(lagged, axis=2), np.nan).astype(np.float32))

    X = np.column_stack(out)
    return pd.DataFrame(X, columns=feature_names(), index=raw.index)


def utility_target(raw: pd.DataFrame, label_col: str = "SepsisLabel") -> np.ndarray:
    """Per-hour utility of an alarm minus the utility of no alarm: their regression target (LabelsToScores)."""
    pid = raw["patient_id"].to_numpy()
    pos, start = _positions(pid)
    y = raw[label_col].to_numpy().astype(bool)
    first = pd.Series(np.where(y, pos, np.inf)).groupby(pid).transform("min").to_numpy()
    septic = np.isfinite(first)
    dt = pos - (first - DT_OPTIMAL)
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    with np.errstate(invalid="ignore"):
        tp = np.where(dt <= DT_OPTIMAL, np.maximum(m1 * (dt - DT_EARLY), U_FP), m2 * (dt - DT_LATE))
        fn = np.where(dt <= DT_OPTIMAL, 0.0, m3 * (dt - DT_OPTIMAL))
    gain = np.where(dt <= DT_LATE, tp - fn, 0.0)
    return np.where(septic, gain, U_FP)
