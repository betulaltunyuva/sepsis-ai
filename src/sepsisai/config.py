"""Proje genelinde kullanılan yollar ve değişken grupları."""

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

# Hasta bazlı bölmeler git'te tutulur ki her deney aynı hastalarla yapılsın
SPLITS_CSV = ROOT / "splits" / "patient_splits.csv"
SEED = 42

# İndirme önbelleği: on binlerce küçük dosya OneDrive dışında tutulur
CACHE_DIR = Path.home() / ".cache" / "sepsisai"

PHYSIONET_URL = "https://physionet.org/files/challenge-2019/1.0.0/training"
HOSPITALS = {"A": "training_setA", "B": "training_setB"}

# Saatlik ölçülen vital bulgular
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]

# Laboratuvar tahlilleri (seyrek ölçülür)
LABS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]

# Demografi ve yatış bilgileri
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]

LABEL = "SepsisLabel"
