"""Plain-language texts for the dashboard: feature names, outcomes and a one-sentence story per patient.

The reports keep the technical names (features.feature_label); the dashboard is written for readers without a
medical or machine-learning background.
"""

import pandas as pd

from sepsisai.dashboard import CATEGORIES
from sepsisai.features import SUFFIX_LABELS, VAR_LABELS

CATEGORY_LABELS = dict(zip(CATEGORIES, [
    "Warned in time",
    "Warned too early",
    "Warned too late",
    "Missed: no alarm",
    "False alarm: no sepsis",
    "Rightly quiet: no sepsis",
]))

NAMES = VAR_LABELS | {
    "O2Sat": "Oxygen level", "SBP": "Upper blood pressure", "DBP": "Lower blood pressure",
    "MAP": "Average blood pressure", "Resp": "Breathing rate", "EtCO2": "Carbon dioxide in breath",
    "BaseExcess": "Base excess (acid balance)", "HCO3": "Bicarbonate (acid balance)", "FiO2": "Oxygen given",
    "pH": "Blood acidity (pH)", "PaCO2": "Carbon dioxide in blood", "SaO2": "Oxygen level (blood test)",
    "AST": "AST (liver)", "BUN": "Urea (kidneys)", "Alkalinephos": "ALP (liver, bones)",
    "Creatinine": "Creatinine (kidneys)", "Bilirubin_direct": "Direct bilirubin (liver)",
    "Bilirubin_total": "Bilirubin (liver)", "Glucose": "Blood sugar", "TroponinI": "Troponin (heart)",
    "Hct": "Hematocrit (red blood cells)", "Hgb": "Hemoglobin (red blood cells)", "PTT": "Clotting time (PTT)",
    "WBC": "White blood cells", "Fibrinogen": "Fibrinogen (clotting)", "Platelets": "Platelets (clotting)",
    "shock_index": "Heart rate ÷ blood pressure", "pulse_pressure": "Gap between upper and lower blood pressure",
    "bun_creatinine": "Urea ÷ creatinine (kidneys)", "sofa_lite": "Organ strain score",
}
PERIOD = {  # suffix -> (wording, show the sign)
    "_mean6": ("average of the last 6 hours", False), "_std6": ("variation in the last 6 hours", False),
    "_min6": ("lowest in the last 6 hours", False), "_max6": ("highest in the last 6 hours", False),
    "_diff6": ("change over 6 hours", True), "_dev": ("compared with the patient's own average", True),
    "_delta": ("change between the last two tests", True),
}


def _plural(v: float) -> str:
    n = round(v)
    return f"{n} hour" + ("" if n == 1 else "s")


def _hours(v: float) -> str:
    return f"{v / 24:.0f} days" if v >= 48 else _plural(v) if v >= 0.5 else "less than 1 hour"


def counts_time(feature: str) -> bool:
    """Features that grow with the length of stay whatever the patient's condition: the hidden shortcut."""
    return feature == "ICULOS" or (feature not in NAMES and feature.endswith("_n"))


def plain_reason(feature: str, value: float) -> str:
    """'Temp_max6', 38.5 -> 'Temperature, highest in the last 6 hours: 38.5'"""
    missing = pd.isna(value)
    if feature in ("Unit1", "Unit2"):       # the two columns are complementary
        medical = value == (1 if feature == "Unit1" else 0)
        return "ICU type: " + ("not recorded" if missing else "medical" if medical else "surgical")
    if feature == "Gender" and not missing:
        return "Sex: " + ("male" if value == 1 else "female")
    if feature == "ICULOS" and not missing:
        return f"Time in intensive care: {_plural(value)}"
    if feature == "HospAdmTime" and not missing:      # hours, negative: admitted to hospital before the ICU
        return "Time in hospital before intensive care: " + (_hours(-value) if value <= 0 else "none")
    if feature in ("sirs", "qsofa") and not missing:
        name, top = ("SIRS", 4) if feature == "sirs" else ("qSOFA", 2)
        return f"Warning signs on the {name} checklist: {value:.0f} of {top}"
    if feature == "sofa_rise24" and not missing:
        return "Organ strain score, last 24 hours: " + (f"up by {value:.0f}" if value > 0 else "no rise")

    suffix = next((s for s in SUFFIX_LABELS if feature not in NAMES and feature.endswith(s)), "")
    base = feature[: len(feature) - len(suffix)]
    name = NAMES.get(base, base)
    if suffix == "_hs":
        return f"{name}: " + ("never measured so far" if missing else
                              "measured this hour" if value == 0 else f"last measured {_hours(value)} ago")
    if suffix in ("_n", "_rate") and (missing or value == 0):
        return f"{name}: never measured so far"
    if suffix == "_n":
        return f"{name}: measured in {_plural(value)} so far"
    if suffix == "_rate":
        return f"{name}: measured in {100 * value:.0f}% of the hours"
    if suffix:
        wording, signed = PERIOD[suffix]
        return f"{name}, {wording}: " + ("not known yet" if missing else f"{value:+.3g}".replace("-", "−") if signed else f"{value:.3g}")
    return f"{name}: " + ("not measured yet" if missing else f"{value:.3g}")


def patient_story(age: float, gender: float, info: pd.Series) -> str:
    """What happened to a patient and what the model did, in two sentences (info: a row of patient_summary)."""
    sex = {0: " female", 1: " male"}.get(gender, "")
    who = f"This {int(age)}-year-old{sex} patient"
    first = info["first_alarm"]
    if not info["sepsis"]:
        if pd.isna(first):
            return f"{who} did not develop sepsis, and the model rightly **stayed quiet**."
        return (f"{who} did not develop sepsis, but the model gave an alarm in {int(info['alarm_hours'])} of "
                f"{int(info['hours'])} hours: a **false alarm**.")
    start = f"{who} developed sepsis at hour {int(info['t_sepsis'])}. "
    if pd.isna(first):
        return start + "The model **never gave an alarm**."
    lead = int(info["lead_hours"])
    gap = _plural(abs(lead))
    if lead < 0:
        return start + f"The first alarm came only at hour {int(first)}, **{gap} too late**."
    if lead == 0:
        return start + "The first alarm came in the **same hour**."
    story = start + f"The first alarm came at hour {int(first)}, **{gap} earlier**."
    return story + (" That is too early to be useful: the ideal is at most 12 hours before." if lead > 12 else "")
