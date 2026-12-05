"""Paths and variable groups used across the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_PARQUET = PROCESSED_DIR / "sepsis.parquet"
FEATURES_PARQUET = PROCESSED_DIR / "features.parquet"

# Patient-level splits are kept in git so that every experiment uses the same patients
SPLITS_CSV = ROOT / "splits" / "patient_splits.csv"
SEED = 42

# Download cache: the tens of thousands of small files are kept outside synced folders
CACHE_DIR = Path.home() / ".cache" / "sepsisai"

PHYSIONET_URL = "https://physionet.org/files/challenge-2019/1.0.0/training"
HOSPITALS = {"A": "training_setA", "B": "training_setB"}

# Vital signs, measured hourly
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

# Laboratory values (measured sparsely)
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]

# Demographics and admission information
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

LABEL = "SepsisLabel"
