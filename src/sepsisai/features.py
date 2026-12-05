"""Hourly feature engineering.

Core rule: every feature at hour t is computed ONLY from hours 0..t. In a real ICU the model cannot see the
future, and it cannot here either (tests/test_features.py checks this).

Feature groups:
  value        last measured value (carried forward)                   HR, Lactate, ...
  measurement  hours since last measured, number/rate of measurements  Lactate_hs, Lactate_n, Lactate_rate
  trend        6-hour mean/std/min/max of vitals, 6-hour change, deviation from the patient's own mean
  lab change   change between the last two values of key lab tests
  clinical     shock index, pulse pressure, BUN/creatinine, SIRS, qSOFA, SOFA-lite and 24-hour SOFA rise
  admission    age, sex, ICU unit, time from hospital to ICU admission, hours in ICU
"""

import numpy as np
import pandas as pd

from sepsisai.config import DEMOGRAPHICS, LABS, VITALS

WINDOW = 6
SOFA_WINDOW = 24
LAB_DELTAS = ["Lactate", "Creatinine", "Platelets", "WBC", "Bilirubin_total"]
CLINICAL = ["shock_index", "pulse_pressure", "bun_creatinine", "sirs", "qsofa", "sofa_lite", "sofa_rise24"]

# Readable names for reports, figures and the dashboard
VAR_LABELS = {
    "HR": "Heart rate", "O2Sat": "O₂ saturation", "Temp": "Temperature", "SBP": "Systolic BP",
    "MAP": "Mean arterial pressure", "DBP": "Diastolic BP", "Resp": "Respiratory rate", "EtCO2": "EtCO2",
    "BaseExcess": "Base excess", "HCO3": "Bicarbonate", "FiO2": "FiO2 (oxygen given)", "pH": "pH", "PaCO2": "PaCO2",
    "SaO2": "SaO2", "AST": "AST", "BUN": "BUN", "Alkalinephos": "ALP", "Calcium": "Calcium", "Chloride": "Chloride",
    "Creatinine": "Creatinine", "Bilirubin_direct": "Direct bilirubin", "Glucose": "Glucose", "Lactate": "Lactate",
    "Magnesium": "Magnesium", "Phosphate": "Phosphate", "Potassium": "Potassium",
    "Bilirubin_total": "Total bilirubin", "TroponinI": "Troponin I", "Hct": "Hematocrit", "Hgb": "Hemoglobin",
    "PTT": "PTT", "WBC": "White blood cells", "Fibrinogen": "Fibrinogen", "Platelets": "Platelets", "Age": "Age",
    "Gender": "Sex", "Unit1": "Medical ICU (MICU)", "Unit2": "Surgical ICU (SICU)",
    "HospAdmTime": "Time from hospital to ICU admission", "ICULOS": "Hours in ICU",
    "shock_index": "Shock index (HR/SBP)", "pulse_pressure": "Pulse pressure",
    "bun_creatinine": "BUN/creatinine ratio", "sirs": "SIRS score", "qsofa": "qSOFA score",
    "sofa_lite": "SOFA-lite score", "sofa_rise24": "SOFA rise (24 h)",
}
SUFFIX_LABELS = {
    "_hs": "hours since last measured", "_n": "number of measurements", "_rate": "measurement rate",
    "_mean6": "6 h mean", "_std6": "6 h variability", "_min6": "6 h minimum", "_max6": "6 h maximum",
    "_diff6": "6 h change", "_dev": "deviation from own mean", "_delta": "change between last two tests",
}

# Turkish names, for the figures of the Turkish paper
VAR_LABELS_TR = {
    "HR": "Nabız", "O2Sat": "O₂ satürasyonu", "Temp": "Ateş", "SBP": "Sistolik tansiyon", "MAP": "Ortalama tansiyon",
    "DBP": "Diyastolik tansiyon", "Resp": "Solunum sayısı", "EtCO2": "EtCO2", "BaseExcess": "Baz açığı",
    "HCO3": "Bikarbonat", "FiO2": "FiO2 (verilen oksijen)", "pH": "pH", "PaCO2": "PaCO2", "SaO2": "SaO2",
    "AST": "AST", "BUN": "BUN (üre)", "Alkalinephos": "ALP", "Calcium": "Kalsiyum", "Chloride": "Klor",
    "Creatinine": "Kreatinin", "Bilirubin_direct": "Direkt bilirubin", "Glucose": "Glukoz", "Lactate": "Laktat",
    "Magnesium": "Magnezyum", "Phosphate": "Fosfat", "Potassium": "Potasyum", "Bilirubin_total": "Total bilirubin",
    "TroponinI": "Troponin I", "Hct": "Hematokrit", "Hgb": "Hemoglobin", "PTT": "PTT", "WBC": "Lökosit (WBC)",
    "Fibrinogen": "Fibrinojen", "Platelets": "Trombosit", "Age": "Yaş", "Gender": "Cinsiyet",
    "Unit1": "Dahili YB ünitesi (MICU)", "Unit2": "Cerrahi YB ünitesi (SICU)",
    "HospAdmTime": "Hastane yatışından YB'ye geçen süre", "ICULOS": "Yoğun bakımdaki saat",
    "shock_index": "Şok indeksi (nabız/tansiyon)", "pulse_pressure": "Nabız basıncı",
    "bun_creatinine": "BUN/kreatinin oranı", "sirs": "SIRS puanı", "qsofa": "qSOFA puanı",
    "sofa_lite": "SOFA-lite puanı", "sofa_rise24": "SOFA artışı (son 24 sa)",
}
SUFFIX_LABELS_TR = {
    "_hs": "son ölçümden beri geçen saat", "_n": "ölçüm sayısı", "_rate": "ölçüm sıklığı",
    "_mean6": "son 6 sa ortalaması", "_std6": "son 6 sa dalgalanması", "_min6": "son 6 sa en düşük",
    "_max6": "son 6 sa en yüksek", "_diff6": "6 saatlik değişim", "_dev": "kişisel ortalamadan sapma",
    "_delta": "son iki ölçüm farkı",
}
GROUP_LABELS_TR = {
    "Value": "Değer", "Measurement history": "Ölçüm geçmişi", "Vital trend": "Vital trendi",
    "Lab change": "Lab farkı", "Clinical score": "Klinik skor", "Admission": "Yatış",
}


def feature_label(name: str, lang: str = "en") -> str:
    """'Temp_max6' -> 'Temperature · 6 h maximum' (lang='tr': 'Ateş · son 6 sa en yüksek')"""
    var_labels, suffix_labels = (VAR_LABELS_TR, SUFFIX_LABELS_TR) if lang == "tr" else (VAR_LABELS, SUFFIX_LABELS)
    if name in var_labels:
        return var_labels[name]
    for suffix, text in suffix_labels.items():
        if name.endswith(suffix):
            base = name[: -len(suffix)]
            return f"{var_labels.get(base, base)} · {text}"
    return name


def feature_group(name: str, lang: str = "en") -> str:
    if name in VITALS or name in LABS:
        group = "Value"
    elif name.endswith(("_hs", "_n", "_rate")):
        group = "Measurement history"
    elif name.endswith("_delta"):
        group = "Lab change"
    elif name in CLINICAL:
        group = "Clinical score"
    elif name in DEMOGRAPHICS:
        group = "Admission"
    else:
        group = "Vital trend"
    return GROUP_LABELS_TR[group] if lang == "tr" else group


def _points(x: pd.Series, bins: list[float], increasing: bool = True) -> pd.Series:
    """SOFA points 0-4 by the range the value falls in. Unmeasured values score 0 (assumed normal)."""
    if increasing:
        pts = sum((x >= b).astype(int) for b in bins)
    else:
        pts = sum((x < b).astype(int) for b in bins)
    return pts.where(x.notna(), 0)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """data: patient_id, hour and raw variables; rows must be sorted by hour within each patient."""
    pid = data["patient_id"]
    hour = data["hour"].astype("float32")
    raw = data[VITALS + LABS].astype("float32")
    measured = raw.notna()
    by_patient = lambda df: df.groupby(pid, sort=False)  # noqa: E731

    filled = by_patient(raw).ffill()
    parts = [filled]

    # --- Measurement history: when and how often was it measured? ---
    last_hour = by_patient(measured.mul(hour, axis=0).where(measured)).ffill()
    parts.append(last_hour.rsub(hour, axis=0).add_suffix("_hs"))
    counts = by_patient(measured).cumsum().astype("float32")
    parts.append(counts.add_suffix("_n"))
    # The count grows with the length of stay; the rate separates "how intensively this patient is monitored"
    parts.append(counts[LABS].div(hour + 1, axis=0).add_suffix("_rate"))

    # --- Vital-sign trends ---
    vit = raw[VITALS]
    rolling = by_patient(vit).rolling(WINDOW, min_periods=1)
    for stat in ["mean", "std", "min", "max"]:
        r = getattr(rolling, stat)().reset_index(level=0, drop=True).reindex(data.index)
        parts.append(r.add_suffix(f"_{stat}{WINDOW}"))
    parts.append((filled[VITALS] - by_patient(filled[VITALS]).shift(WINDOW)).add_suffix(f"_diff{WINDOW}"))

    # Deviation from the patient's own mean: how far from what is "normal" for this patient?
    baseline = by_patient(vit.fillna(0)).cumsum() / by_patient(measured[VITALS]).cumsum()
    parts.append((filled[VITALS] - baseline).add_suffix("_dev"))

    # --- Change between the last two values of key lab tests ---
    deltas = {}
    for c in LAB_DELTAS:
        m = measured[c]
        d = raw.loc[m, c].groupby(pid[m], sort=False).diff().reindex(data.index)
        deltas[f"{c}_delta"] = by_patient(d).ffill()
    parts.append(pd.DataFrame(deltas))

    # --- Clinical scores ---
    f = filled
    sirs = (
        (f["HR"] > 90).astype(int)
        + ((f["Temp"] > 38) | (f["Temp"] < 36)).astype(int)
        + ((f["Resp"] > 20) | (f["PaCO2"] < 32)).astype(int)
        + ((f["WBC"] > 12) | (f["WBC"] < 4)).astype(int)
    )
    qsofa = (f["Resp"] >= 22).astype(int) + (f["SBP"] <= 100).astype(int)
    # SOFA-lite: no respiratory or neurological components (PaO2 and GCS are not available)
    sofa = (
        _points(f["Platelets"], [150, 100, 50, 20], increasing=False)
        + _points(f["Bilirubin_total"], [1.2, 2.0, 6.0, 12.0])
        + _points(f["Creatinine"], [1.2, 2.0, 3.5, 5.0])
        + (f["MAP"] < 70).astype(int)
    )
    # Sepsis-3 definition: a SOFA rise of >= 2 points. Rise relative to the minimum of the last 24 hours:
    sofa_min24 = by_patient(sofa.to_frame("s")).rolling(SOFA_WINDOW, min_periods=1).min()
    sofa_min24 = sofa_min24["s"].reset_index(level=0, drop=True).reindex(data.index)
    parts.append(pd.DataFrame({
        "shock_index": f["HR"] / f["SBP"],
        "pulse_pressure": f["SBP"] - f["DBP"],
        "bun_creatinine": f["BUN"] / f["Creatinine"],
        "sirs": sirs,
        "qsofa": qsofa,
        "sofa_lite": sofa,
        "sofa_rise24": sofa - sofa_min24,
    }))

    # --- Admission data ---
    parts.append(data[DEMOGRAPHICS])

    out = pd.concat(parts, axis=1).astype("float32")
    return out.replace([np.inf, -np.inf], np.nan)
