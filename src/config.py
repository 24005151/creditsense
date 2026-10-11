"""Project paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paths
RAW_FILE = ROOT / "data" / "raw" / "creditsense_applications.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# Columns
TARGET = "default_within_24m"  # 1 = defaulted within 24 months
ID_COL = "application_id"      # not a feature

# Train/test split
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Protected characteristics (for the fairness audit)
PROTECTED = ["age_years", "sex", "marital_status", "residency_status", "housing_status"]
