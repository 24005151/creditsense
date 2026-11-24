"""I check SHAP additivity, its reference and live scoring without data access."""

from copy import deepcopy
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from src.explain.explain_shap import (
    SHAP_COLUMNS, create_reference, explain_application, load_reference, main, write_reference,
)
from src.model.predict_applicant import FICTIONAL_APPLICANTS, load_pipeline


@pytest.fixture
def shap_setup(tmp_path):
    """This gives me the saved logistic model, a small background and a SHAP reference built in a temporary folder."""
    pipeline = load_pipeline()
    background = pd.DataFrame([
        deepcopy(FICTIONAL_APPLICANTS["Flagged example"]),
        deepcopy(FICTIONAL_APPLICANTS["Lower-score example"]),
        {**FICTIONAL_APPLICANTS["Flagged example"], "region": "Scotland",
         "credit_history": "All paid on time", "has_guarantor": "Yes"},
    ])
    model_path = tmp_path / "logistic.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    background_path = tmp_path / "train.csv"
    background.to_csv(background_path, index=False)
    reference_path = tmp_path / "logistic_shap_reference.json"
    reference = write_reference(
        pipeline, background, reference_path,
        model_path=model_path, development_path=background_path,
    )
    return pipeline, background, reference, reference_path, model_path


def test_reference_preserves_every_supplied_background_row_mean(shap_setup):
    """I check the SHAP reference stores the exact mean of every transformed column."""
    pipeline, background, reference, reference_path, model_path = shap_setup
    transformed = pipeline.named_steps["preprocessing"].transform(background)
    np.testing.assert_array_equal(reference["transformed_mean"], transformed.mean(axis=0))
    assert len(reference["feature_names"]) == 47
    assert reference["background_rows"] == len(background)
    assert reference["test_set_used"] is False
    assert reference["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert load_reference(pipeline, reference_path, model_path) == reference


@pytest.mark.parametrize("changes", [
    {},
    {"existing_debt_gbp": 5000},
    {"savings_balance_gbp": None, "years_at_current_address": None},
    {"has_savings_account": "No", "savings_balance_gbp": 0,
     "employment_status": "Unemployed", "months_in_current_job": 0},
])
def test_shap_reconstructs_the_actual_logistic_score_and_probability(shap_setup, changes):
    """I check the SHAP reference plus SHAP values gives exactly the model's score and probability."""
    pipeline, _, reference, _, _ = shap_setup
    record = {**FICTIONAL_APPLICANTS["Flagged example"], **changes}
    frame = pd.DataFrame([record])
    result = explain_application(pipeline, frame, reference)
    values = result["values"]
    assert values.columns.tolist() == SHAP_COLUMNS
    assert len(values) == 47
    assert values["feature"].is_unique
    assert np.isfinite(values.select_dtypes("number").to_numpy()).all()
    actual = pipeline.decision_function(frame)[0]
    assert result["base_value"] + values.shap_value.sum() == pytest.approx(actual, abs=1e-12)
    assert result["log_odds"] == pytest.approx(actual, abs=1e-12)
    assert expit(result["log_odds"]) == pytest.approx(pipeline.predict_proba(frame)[0, 1], abs=1e-12)
    np.testing.assert_allclose(
        values.shap_value,
        pipeline.named_steps["model"].coef_[0] * (values.transformed_value - values.background_mean),
        rtol=0, atol=1e-12,
    )


def test_shap_uses_a_background_offset_instead_of_relabelling_raw_terms(shap_setup):
    """I check SHAP values are measured from the average applicant, not the raw logistic terms relabelled."""
    pipeline, background, reference, _, _ = shap_setup
    result = explain_application(pipeline, background.iloc[[0]], reference)
    model = pipeline.named_steps["model"]
    raw_terms = result["values"].transformed_value.to_numpy() * model.coef_[0]
    assert not np.allclose(result["values"].shap_value, raw_terms)
    assert result["base_value"] != pytest.approx(model.intercept_[0])
    assert result["base_value"] == pytest.approx(
        model.intercept_[0] + np.dot(model.coef_[0], reference["transformed_mean"]), abs=1e-12,
    )


def test_explanation_is_repeatable_without_training_or_csv_reads(shap_setup, monkeypatch):
    """I check SHAP repeats exactly and never fits a model or reads data."""
    pipeline, background, _, reference_path, model_path = shap_setup
    def refuse(*args, **kwargs):
        """I make the test fail if SHAP fits a model or reads data."""
        raise AssertionError("Live SHAP must not fit a model or read applicant CSVs.")
    monkeypatch.setattr(LogisticRegression, "fit", refuse)
    monkeypatch.setattr(pd, "read_csv", refuse)
    reference = load_reference(pipeline, reference_path, model_path)
    first = explain_application(pipeline, background.iloc[[0]], reference)
    second = explain_application(pipeline, background.iloc[[0]], reference)
    pd.testing.assert_frame_equal(first["values"], second["values"], check_exact=True)
    assert first["base_value"] == second["base_value"]


@pytest.mark.parametrize("field,value", [
    ("schema_version", 2),
    ("method", "not_shap"),
    ("output_units", "probability_points"),
    ("background_scope", "final_test_split"),
    ("test_set_used", True),
    ("background_rows", 0),
    ("background_rows", "4800"),
    ("transformed_mean", [0]),
    ("transformed_mean", [float("nan")] * 47),
    ("pipeline_fingerprint", "different_model"),
    ("feature_names", ["wrong_name"] * 47),
])
def test_corrupt_or_mismatched_reference_is_rejected(shap_setup, field, value):
    """I check a corrupted or mismatched SHAP reference is refused."""
    pipeline, background, original, _, _ = shap_setup
    reference = deepcopy(original)
    reference[field] = value
    with pytest.raises(ValueError, match="SHAP reference"):
        explain_application(pipeline, background.iloc[[0]], reference)


def test_reference_cannot_explain_a_modified_pipeline(shap_setup):
    """I check the reference is refused if the model has been changed."""
    pipeline, background, reference, _, _ = shap_setup
    changed = deepcopy(pipeline)
    changed.named_steps["model"].coef_[0, 0] += 1
    with pytest.raises(ValueError, match="SHAP reference"):
        explain_application(changed, background.iloc[[0]], reference)


def test_model_file_hash_mismatch_is_rejected_even_with_same_fitted_state(shap_setup):
    """I check the reference is refused for a different model file, even with the same fitted values."""
    pipeline, _, _, reference_path, model_path = shap_setup
    joblib.dump(pipeline, model_path, compress=2)
    with pytest.raises(ValueError, match="model artifact"):
        load_reference(pipeline, reference_path, model_path)


def test_malformed_reference_json_is_rejected(shap_setup):
    """I check an unreadable reference file is refused."""
    pipeline, _, _, reference_path, model_path = shap_setup
    reference_path.write_text("{invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="SHAP reference"):
        load_reference(pipeline, reference_path, model_path)


def test_missing_reference_keys_are_rejected(shap_setup):
    """I check a reference with missing fields is refused."""
    pipeline, background, _, _, _ = shap_setup
    with pytest.raises(ValueError, match="SHAP reference"):
        explain_application(pipeline, background.iloc[[0]], {})


@pytest.mark.parametrize("rows", [0, 2])
def test_live_explanation_requires_one_application(shap_setup, rows):
    """I check an explanation is given for exactly one application at a time."""
    pipeline, background, reference, _, _ = shap_setup
    with pytest.raises(ValueError, match="exactly one"):
        explain_application(pipeline, background.iloc[:rows], reference)


def test_reference_creation_rejects_reserved_test_path_before_reading_it(shap_setup, tmp_path):
    """I check the reference cannot be built from the test file."""
    pipeline, background, _, _, model_path = shap_setup
    with pytest.raises(ValueError, match="reserved final test"):
        create_reference(pipeline, background, model_path=model_path,
                         development_path=tmp_path / "test.csv")


def test_reference_command_rejects_test_csv_before_any_data_access(tmp_path, monkeypatch):
    """I check the command refuses the test file before opening any data."""
    def refuse(*args, **kwargs):
        """I make the test fail if the reserved file is opened."""
        raise AssertionError("The reserved CSV must not be opened.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(sys, "argv", ["explain_shap", "--train-file", str(tmp_path / "test.csv")])
    with pytest.raises(ValueError, match="reserved final test"):
        main()
