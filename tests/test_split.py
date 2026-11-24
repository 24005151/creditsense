"""My tests for the train/test split."""
import pandas as pd

from src.core.config import ID_COL, PROCESSED_DIR, RAW_FILE, TARGET


def load():
    """I read both split files."""
    return pd.read_csv(PROCESSED_DIR / "train.csv"), pd.read_csv(PROCESSED_DIR / "test.csv")


def test_no_rows_lost():
    # I check the total separately because disjoint IDs alone allow missing rows.
    """I check the two files together hold every supplied application."""
    train, test = load()
    assert len(train) + len(test) == len(pd.read_csv(RAW_FILE))


def test_no_applicant_in_both():
    # A shared ID would put the same applicant in training and final evaluation.
    """I check no applicant appears in both files, so the reserved records stay separate."""
    train, test = load()
    assert set(train[ID_COL]).isdisjoint(test[ID_COL])


def test_default_rate_matches():
    # I compare proportions because the partitions contain different numbers of applicants.
    # The split should keep the default rates within one percentage point.
    """I check stratification kept the default rate within one point in both files."""
    train, test = load()
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.01
