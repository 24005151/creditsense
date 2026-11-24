"""My tests for leakage, structural zeros and the saved prediction pipeline."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROTECTED, TARGET
from src.core.preprocessing import (
    INPUT_COLUMNS, NUMERIC_COLUMNS, ApplicationFeatures,
    build_model_pipeline, select_model_inputs,
)


@pytest.fixture
def applicants():
    # I include missing savings alongside recorded zeros for applicants without accounts.
    """This gives me eight made-up applications with known values, so expected results can be worked out by hand."""
    frame = pd.DataFrame({
        "num_dependents": [0, 1, 2, 0, 1, 2, 0, 1],
        "months_in_current_job": [0, 12, 24, 36, 48, 60, 72, 84],
        "annual_income_gbp": [24000, 30000, 36000, 42000, 24000, 30000, 36000, 42000],
        "monthly_expenses_gbp": [1000, 1500, 1800, 2200, 1100, 1600, 1900, 2300],
        "years_at_current_address": [1, 2, np.nan, 4, 5, 6, 7, 8],
        "existing_debt_gbp": [6000, 7000, 8000, 9000, 6000, 7000, 8000, 9000],
        "num_existing_credit_lines": [1] * 8,
        "num_late_payments_24m": [0, 1, 0, 2, 0, 1, 0, 2],
        "savings_balance_gbp": [0, 100, 300, np.nan, 0, 500, 700, 900],
        "loan_amount_gbp": [5000] * 8,
        "loan_term_months": [24] * 8,
        "has_savings_account": ["No", "Yes", "Yes", "Yes", "No", "Yes", "Yes", "Yes"],
        "has_guarantor": ["No"] * 8,
        "previous_application_declined": ["No"] * 8,
        "region": ["London"] * 8,
        "employment_status": ["Unemployed"] + ["Permanent"] * 7,
        "credit_history": ["No credits taken"] + ["All paid on time"] * 7,
        "checking_account_status": ["No account"] + ["0 to 500 GBP"] * 7,
        "loan_purpose": ["Car"] * 8,
        "application_channel": ["Online"] * 8,
    })
    return frame


def test_account_holder_median_preserves_structural_zeros(applicants):
    """I check the savings fill value comes from account holders only and recorded zeros stay zero."""
    features = ApplicationFeatures().fit(applicants.iloc[:4])
    # The two observed account-holder balances give a median of 200.
    assert features.savings_median_ == 200
    transformed = features.transform(applicants.iloc[:4])
    assert transformed.loc[0, "savings_balance_gbp"] == 0
    assert transformed.loc[0, "months_in_current_job"] == 0
    assert transformed.loc[3, "savings_balance_gbp"] == 200
    assert pd.isna(applicants.loc[3, "savings_balance_gbp"])


def test_validation_values_do_not_change_fitted_imputation(applicants):
    """I check scoring other records never changes the fill values learned in fitting, which is how leakage is
    avoided."""
    pipeline = build_model_pipeline().fit(applicants.iloc[:4], [0, 1, 0, 1])
    preprocessor = pipeline.named_steps["preprocessing"]
    features = preprocessor.named_steps["features"]
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    address_position = NUMERIC_COLUMNS.index("years_at_current_address")
    assert features.savings_median_ == 200
    assert numeric.named_steps["imputer"].statistics_[address_position] == 2
    # These large validation values make any change to the fitted medians easier to spot.
    validation = applicants.iloc[4:].copy()
    validation.loc[5, "savings_balance_gbp"] = np.nan
    validation.loc[6:, "savings_balance_gbp"] = 1_000_000
    validation["years_at_current_address"] = 1000
    assert features.transform(validation).loc[5, "savings_balance_gbp"] == 200
    pipeline.predict_proba(validation)
    assert features.savings_median_ == 200
    assert numeric.named_steps["imputer"].statistics_[address_position] == 2


def test_each_fold_fits_its_own_savings_imputation(applicants):
    """I check each cross-validation fold learns its own fill value from its own training rows."""
    labels = pd.Series([0, 1] * 4)
    candidate = build_model_pipeline()
    medians = []
    for fit_rows, validation_rows in StratifiedKFold(2, shuffle=True, random_state=42).split(applicants, labels):
        fitted = clone(candidate).fit(applicants.iloc[fit_rows], labels.iloc[fit_rows])
        features = fitted.named_steps["preprocessing"].named_steps["features"]
        fit_frame = applicants.iloc[fit_rows]
        expected = fit_frame.loc[fit_frame["has_savings_account"].eq("Yes"), "savings_balance_gbp"].median()
        assert features.savings_median_ == expected
        assert np.isfinite(fitted.predict_proba(applicants.iloc[validation_rows])).all()
        medians.append(features.savings_median_)
    # The two training folds have different medians, so a single shared median would fail.
    assert medians[0] != medians[1]


def test_income_ratios_use_matching_units(applicants):
    """I check debt is compared with yearly income and expenses with monthly income."""
    transformed = ApplicationFeatures().fit_transform(applicants)
    # I compare the debt balance with annual income and expenses with monthly income.
    assert transformed.loc[0, "debt_to_annual_income"] == pytest.approx(0.25)
    assert transformed.loc[0, "expenses_to_monthly_income"] == pytest.approx(0.5)


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, "unknown"])
def test_invalid_income_is_rejected_before_ratio_division(applicants, value):
    """I check zero, negative or non-numeric income is refused before any ratio is calculated."""
    invalid = applicants.copy()
    # I allow the fixture to store the text case so the pipeline has to reject it.
    invalid["annual_income_gbp"] = invalid["annual_income_gbp"].astype(object)
    invalid.loc[0, "annual_income_gbp"] = value
    with pytest.raises(ValueError, match="annual_income_gbp"):
        ApplicationFeatures().fit(invalid)


@pytest.mark.parametrize("column,value", [
    ("has_guarantor", "Maybe"),
    ("checking_account_status", "Unknown account"),
    ("employment_status", None),
])
def test_missing_or_unsupported_categories_are_rejected(applicants, column, value):
    """I check a blank or unknown category is refused."""
    invalid = applicants.copy()
    invalid.loc[0, column] = value
    with pytest.raises(ValueError, match=column):
        ApplicationFeatures().fit(invalid)


@pytest.mark.parametrize("balance", [np.nan, 100])
def test_no_account_balance_must_be_recorded_zero(applicants, balance):
    """I check someone with no savings account must have a recorded zero balance."""
    invalid = applicants.copy()
    invalid.loc[0, "savings_balance_gbp"] = balance
    with pytest.raises(ValueError, match="without a savings account"):
        ApplicationFeatures().fit(invalid)


def test_id_target_and_protected_attributes_do_not_enter_predictions(applicants):
    """I check the ID, label and audit attributes never reach the model."""
    records = applicants.copy()
    for column in [ID_COL, TARGET, *PROTECTED]:
        records[column] = "unused"
    selected = select_model_inputs(records)
    assert selected.columns.tolist() == INPUT_COLUMNS
    pipeline = build_model_pipeline().fit(selected, [0, 1] * 4)
    expected = pipeline.predict_proba(records)
    # I change only excluded fields to check whether they can affect the score.
    for column in [ID_COL, TARGET, *PROTECTED]:
        records[column] = "changed"
    np.testing.assert_array_equal(expected, pipeline.predict_proba(records))
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    assert not any(column in name for column in [ID_COL, TARGET, *PROTECTED] for name in names)


def test_outside_scale_categories_remain_separate(applicants):
    """I check No credits taken and No account keep their own columns rather than joining a scale."""
    pipeline = build_model_pipeline().fit(applicants, [0, 1] * 4)
    names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    assert "categorical__credit_history_No credits taken" in names
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    encoder = columns.named_transformers_["categorical"]
    # The encoder drops No account as its reference and keeps Overdrawn separate.
    assert encoder.categories_[3][encoder.drop_idx_[3]] == "No account"
    assert "categorical__checking_account_status_Overdrawn" in names


def test_saved_pipeline_reproduces_probabilities(applicants, tmp_path):
    """I check a saved and reloaded pipeline gives identical probabilities."""
    pipeline = build_model_pipeline().fit(applicants, [0, 1] * 4)
    path = tmp_path / "baseline.joblib"
    joblib.dump(pipeline, path)
    restored = joblib.load(path)
    # Reloading must preserve both the fitted transforms and the model's scores.
    np.testing.assert_array_equal(pipeline.predict_proba(applicants), restored.predict_proba(applicants))


def test_cannot_fit_without_observed_account_holder_balance(applicants):
    """I check fitting stops if there is no observed balance to learn the fill value from."""
    invalid = applicants.copy()
    invalid.loc[invalid["has_savings_account"].eq("Yes"), "savings_balance_gbp"] = np.nan
    with pytest.raises(ValueError, match="observed savings balance"):
        ApplicationFeatures().fit(invalid)


@pytest.mark.parametrize("term", [12, 24, 36, 48, 60, 72])
def test_supported_loan_terms_pass_pipeline_validation(applicants, term):
    """I check every allowed loan term can be scored."""
    pipeline = build_model_pipeline().fit(applicants, [0, 1] * 4)
    records = applicants.iloc[:1].copy()
    records["loan_term_months"] = term
    assert np.isfinite(pipeline.predict_proba(records)).all()


@pytest.mark.parametrize("term", [18, 84, 24.5])
def test_unsupported_loan_terms_are_rejected_during_fit_and_prediction(applicants, term):
    """I check any other loan term is refused when fitting and when scoring."""
    pipeline = build_model_pipeline().fit(applicants, [0, 1] * 4)
    records = applicants.copy()
    records["loan_term_months"] = term
    with pytest.raises(ValueError, match="loan_term_months.*12, 24, 36, 48, 60 or 72"):
        ApplicationFeatures().fit(records)
    with pytest.raises(ValueError, match="loan_term_months.*12, 24, 36, 48, 60 or 72"):
        pipeline.predict_proba(records)
