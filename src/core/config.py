"""This file holds the project paths and the shared settings every script uses.

I keep these in one place so the split, the studies, the final model and the app all agree on the data files, the
label, the seed and which columns are kept out of the model for auditing.
"""
from pathlib import Path

# I build paths from the project folder, so commands work wherever they are started from.
# This file is src/core/config.py, so the project folder is two levels above its folder.
ROOT = Path(__file__).resolve().parents[2]

# The raw file stays untouched; the split files and saved models live in their own folders.
RAW_FILE = ROOT / "data" / "raw" / "creditsense_applications.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# The label the model learns to predict, and the ID I use only to match records in reports.
TARGET = "default_within_24m"  # 1 = defaulted within 24 months
ID_COL = "application_id"      # never used as a feature

# One seed for the split and every comparison, so reruns give the same results.
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 20% of applications are reserved for the final test

# The attributes the data dictionary marks as protected. I keep them out of the model and use them only to audit
# errors by group. Housing status is included because the dictionary says so, not because it is a legal category.
PROTECTED = ["age_years", "sex", "marital_status", "residency_status", "housing_status"]
