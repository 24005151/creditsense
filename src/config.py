"""Project paths and settings."""
from pathlib import Path

# Build paths from the project folder regardless of where the command starts.
ROOT = Path(__file__).resolve().parent.parent

# Keep the raw data separate from the split files and saved outputs.
RAW_FILE = ROOT / "data" / "raw" / "creditsense_applications.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# Use the default label for training and the ID to match records in reports.
TARGET = "default_within_24m"  # 1 = defaulted within 24 months
ID_COL = "application_id"      # not a feature

# Reuse the seed when splitting and comparing models.
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Attributes marked protected in the assessment dictionary, retained for auditing.
# This includes housing status and is not a list of statutory characteristics.
PROTECTED = ["age_years", "sex", "marital_status", "residency_status", "housing_status"]
