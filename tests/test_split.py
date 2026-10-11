"""Tests for the train/test split."""
import pandas as pd

from src.config import ID_COL, PROCESSED_DIR, RAW_FILE, TARGET


def load():
    return pd.read_csv(PROCESSED_DIR / "train.csv"), pd.read_csv(PROCESSED_DIR / "test.csv")


def test_no_rows_lost():
    train, test = load()
    assert len(train) + len(test) == len(pd.read_csv(RAW_FILE))


def test_no_applicant_in_both():
    # Overlap would mean data leakage
    train, test = load()
    assert set(train[ID_COL]).isdisjoint(test[ID_COL])


def test_default_rate_matches():
    # Stratification check: rates within 1 percentage point
    train, test = load()
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01
