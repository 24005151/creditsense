"""I check that the failure example uses a held-out fit and preserves its evidence."""

from pathlib import Path

import pandas as pd
import pytest

import src.studies.review_failure_case as review
from src.core.config import ID_COL, PROCESSED_DIR


def test_failure_report_excludes_the_applicant_from_the_fold_fit(tmp_path, monkeypatch):
    """I check the failure example's model was fitted without that applicant, and the test file is never opened."""
    read_csv = pd.read_csv
    data = read_csv(PROCESSED_DIR / "train.csv")
    selected_index = data.index[data[ID_COL].eq("APP-004069")][0]
    fit = review._fit
    fit_indices = []
    reads = []

    def development_reads_only(path, *args, **kwargs):
        """I make the test fail if the reserved test file is opened; otherwise read the file and note its name."""
        name = Path(path).name
        assert name != "test.csv", "The reserved test set must not be opened."
        reads.append(name)
        return read_csv(path, *args, **kwargs)

    def record_fit(pipeline, X, y):
        """I record which rows the fold model was fitted on, then fit it as normal."""
        fit_indices.extend(X.index.tolist())
        return fit(pipeline, X, y)

    monkeypatch.setattr(pd, "read_csv", development_reads_only)
    monkeypatch.setattr(review, "_fit", record_fit)
    result = review.review_failure_case(tmp_path)
    assert len(fit_indices) == 3840
    assert selected_index not in fit_indices
    assert reads == ["train.csv", "baseline_oof_predictions.csv"]
    assert result["application_id"] == "APP-004069"
    assert result["label"] == 0
    assert result["fold"] == 2
    assert result["saved_oof_probability"] == pytest.approx(0.500084775, abs=1e-10)
    assert result["saved_app_probability"] == pytest.approx(0.5101703604, abs=1e-10)
    assert not result["selected_row_used_for_fold_fit"]
    assert result["saved_app_fit_includes_selected_record"]
    assert not result["test_set_used"]
    contributions = read_csv(tmp_path / "failure_case_contributions.csv")
    assert len(contributions) == 47
    assert result["held_out_intercept"] + contributions["contribution"].sum() == pytest.approx(
        result["held_out_log_odds"], abs=1e-10
    )
    inputs = read_csv(tmp_path / "failure_case_inputs.csv")
    assert len(inputs) == 1
    assert ID_COL not in inputs
    text = (tmp_path / "failure_case.md").read_text()
    assert "not an independent performance result" in text


def test_failure_selection_refuses_to_invent_an_error():
    """I check the review stops if there is no real false flag to show."""
    predictions = pd.DataFrame({
        ID_COL: ["APP-example"], "default_within_24m": [1],
        "logistic_regression_probability": [0.8],
    })
    with pytest.raises(ValueError, match="no false flag"):
        review.choose_false_flag(predictions, 0.5)
