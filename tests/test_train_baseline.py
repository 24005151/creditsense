"""My tests for scoring direction and reproducible held-out predictions."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.core.config import ID_COL, PROTECTED, TARGET
from src.model.train_baseline import evaluate_predictions, run_baseline


def test_default_label_error_meaning():
    # At the 0.5 cutoff these scores give one of each outcome in the confusion matrix.
    """I check the error counts treat 1 as default, with the right denominators."""
    result = evaluate_predictions([0, 1, 0, 1], [0.1, 0.9, 0.8, 0.2])
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["false_positive_rate"] == 0.5
    assert result["recall"] == 0.5


def test_dummy_accuracy_does_not_imply_default_detection():
    # Every score is below 0.5, so the dummy gets three non-defaults right and misses the default.
    """I check a model can be 75% accurate while catching no defaults, which is why I don't lead with accuracy."""
    result = evaluate_predictions([0, 0, 0, 1], [0.25] * 4)
    assert result["accuracy"] == 0.75
    assert result["recall"] == 0
    assert result["roc_auc"] == 0.5
    assert result["average_precision"] == 0.25
    assert result["brier_score"] == pytest.approx(0.1875)


def test_final_test_split_is_refused_before_reading(tmp_path):
    # I leave the file absent so the guard has to reject the path before opening it.
    """I check the baseline refuses the test file before reading it."""
    with pytest.raises(ValueError, match="final test split"):
        run_baseline(tmp_path / "test.csv", tmp_path / "reports", tmp_path / "model.joblib")


def test_training_command_outputs_are_reproducible_and_read_only_training_data(tmp_path, monkeypatch):
    # A small valid dataset exercises the complete command without the final test set.
    """I check two baseline runs give identical outputs and read only the training file."""
    rows = []
    for index in range(12):
        row = {
            "num_dependents": index % 3, "months_in_current_job": 12 + index,
            "annual_income_gbp": 24000 + 1000 * index, "monthly_expenses_gbp": 1000 + 100 * index,
            "years_at_current_address": np.nan if index == 0 else index,
            "existing_debt_gbp": index * 1000, "num_existing_credit_lines": 1,
            "num_late_payments_24m": index % 2,
            "savings_balance_gbp": np.nan if index == 1 else index * 100,
            "loan_amount_gbp": 5000, "loan_term_months": 24,
            "has_savings_account": "Yes", "has_guarantor": "No",
            "previous_application_declined": "No", "region": "London",
            "employment_status": "Permanent", "credit_history": "All paid on time",
            "checking_account_status": "No account", "loan_purpose": "Car", "application_channel": "Online",
            ID_COL: f"A{index}", TARGET: index % 2,
        }
        for column in PROTECTED:
            row[column] = "audit only"
        rows.append(row)
    training = tmp_path / "train.csv"
    pd.DataFrame(rows).to_csv(training, index=False)
    real_read_csv = pd.read_csv

    # Any attempt to read a dataset other than this fixture fails the test.
    def training_only(path, *args, **kwargs):
        """I make the test fail if anything other than the training file is read."""
        assert path == training, "The training command attempted to read another dataset."
        return real_read_csv(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr("src.model.train_baseline.pd.read_csv", training_only)
        first = run_baseline(training, tmp_path / "first", tmp_path / "first.joblib", n_splits=2)
        second = run_baseline(training, tmp_path / "second", tmp_path / "second.joblib", n_splits=2)
    # I compare the returned scores and the files that a later analysis would consume.
    pd.testing.assert_frame_equal(first, second)
    for path in (tmp_path / "first").iterdir():
        assert path.read_bytes() == (tmp_path / "second" / path.name).read_bytes()
    # I keep one prediction per applicant with the audit columns needed for group checks.
    predictions = pd.read_csv(tmp_path / "first/baseline_oof_predictions.csv")
    assert len(predictions) == 12
    assert predictions[ID_COL].is_unique
    assert set(predictions["fold"]) == {1, 2}
    assert predictions.filter(like="probability").notna().all().all()
    for column in PROTECTED:
        assert column in predictions
    metadata = json.loads((tmp_path / "first/baseline_metadata.json").read_text())
    assert metadata["test_set_used"] is False
    assert metadata["training_rows"] == 12
    assert metadata["threshold"] == 0.5
    # The saved estimator should keep default as class 1 in the second probability column.
    model = joblib.load(tmp_path / "first.joblib")
    assert model.named_steps["model"].classes_.tolist() == [0, 1]
