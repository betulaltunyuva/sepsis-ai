"""Plain-language texts of the dashboard: they must say exactly what the feature or the outcome means."""

import numpy as np
import pandas as pd
import pytest

from sepsisai.config import DEMOGRAPHICS, LABS, VITALS
from sepsisai.dashboard import CATEGORIES
from sepsisai.features import build_features
from sepsisai.plain import CATEGORY_LABELS, counts_time, patient_story, plain_reason


@pytest.mark.parametrize("feature, value, text", [
    ("Temp_max6", 38.5, "Temperature, highest in the last 6 hours: 38.5"),
    ("HR_dev", -11.9, "Heart rate, compared with the patient's own average: −11.9"),
    ("Lactate_hs", np.nan, "Lactate: never measured so far"),
    ("Lactate_hs", 0, "Lactate: measured this hour"),
    ("Lactate_hs", 1, "Lactate: last measured 1 hour ago"),
    ("BUN_hs", 60, "Urea (kidneys): last measured 2 days ago"),
    ("Glucose_rate", 0.5, "Blood sugar: measured in 50% of the hours"),
    ("Glucose_rate", 0, "Blood sugar: never measured so far"),
    ("HR_n", 1, "Heart rate: measured in 1 hour so far"),
    ("Unit1", 1, "ICU type: medical"), ("Unit1", 0, "ICU type: surgical"), ("Unit2", 1, "ICU type: surgical"),
    ("Unit1", np.nan, "ICU type: not recorded"),
    ("ICULOS", 70, "Time in intensive care: 70 hours"),
    ("HospAdmTime", -7.2, "Time in hospital before intensive care: 7 hours"),
    ("sirs", 2, "Warning signs on the SIRS checklist: 2 of 4"),
    ("sofa_rise24", 0, "Organ strain score, last 24 hours: no rise"),
    ("WBC", np.nan, "White blood cells: not measured yet"),
])
def test_plain_reason(feature, value, text):
    assert plain_reason(feature, value) == text


def test_every_model_feature_has_a_plain_text():
    """No code name such as 'HR_std6' may reach the reader."""
    data = pd.DataFrame(1.0, index=range(2), columns=VITALS + LABS + DEMOGRAPHICS)
    data.insert(0, "hour", [0, 1])
    data.insert(0, "patient_id", "p1")
    for feature in build_features(data).columns:
        for value in (1.0, np.nan):
            text = plain_reason(feature, value)
            assert "_" not in text and "nan" not in text, (feature, text)


def test_counts_time():
    assert counts_time("ICULOS") and counts_time("HR_n")
    assert not any(map(counts_time, ["HR", "HR_min6", "Lactate_hs", "Lactate_rate", "HospAdmTime"]))


@pytest.mark.parametrize("sepsis, first, words", [
    (True, 59, "7 hours earlier"), (True, 66, "same hour"), (True, 67, "1 hour too late"),
    (True, 10, "too early to be useful"), (True, np.nan, "never gave an alarm"),
    (False, 10, "false alarm"), (False, np.nan, "stayed quiet"),
])
def test_patient_story(sepsis, first, words):
    onset = 66 if sepsis else np.nan
    info = pd.Series({"sepsis": sepsis, "t_sepsis": onset, "first_alarm": first, "lead_hours": onset - first,
                      "alarm_hours": 0 if np.isnan(first) else 3, "hours": 70})
    story = patient_story(72, 1, info)
    assert story.startswith("This 72-year-old male patient") and words in story


def test_every_outcome_has_a_label():
    assert list(CATEGORY_LABELS) == CATEGORIES and len(set(CATEGORY_LABELS.values())) == len(CATEGORIES)
