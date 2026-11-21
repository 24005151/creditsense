"""Checks for individual scores, explanations and supported applicant inputs."""

from copy import deepcopy
from math import exp

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.model.predict_applicant import (
    DEFAULT_CUTOFF,
    FICTIONAL_APPLICANTS,
    assess_applicant,
    load_pipeline,
)


@pytest.fixture
def application():
    return deepcopy(FICTIONAL_APPLICANTS["Flagged example"])


@pytest.mark.parametrize("example,probability,flagged", [
    ("Flagged example", 0.58452120, True),
    ("Lower-score example", 0.43269430, False),
])
def test_saved_model_reproduces_both_fictional_examples(example, probability, flagged):
    result = assess_applicant(deepcopy(FICTIONAL_APPLICANTS[example]))
    assert result["probability"] == pytest.approx(probability, abs=1e-8)
    assert result["flagged"] == flagged
    assert result["cutoff"] == DEFAULT_CUTOFF == 0.5


def test_each_transformed_term_reconstructs_the_actual_score(application):
    result = assess_applicant(application)
    terms = result["contributions"]
    assert len(terms) == 47
    assert terms["feature"].is_unique
    np.testing.assert_allclose(
        terms["contribution"], terms["transformed_value"] * terms["coefficient"],
        rtol=0, atol=1e-12,
    )
    score = result["intercept"] + terms["contribution"].sum()
    assert score == pytest.approx(result["log_odds"], abs=1e-12)
    assert 1 / (1 + exp(-score)) == pytest.approx(result["probability"], abs=1e-12)
    pipeline = load_pipeline()
    records = pd.DataFrame([application])
    assert pipeline.decision_function(records)[0] == pytest.approx(score, abs=1e-12)
    assert pipeline.predict_proba(records)[0, 1] == pytest.approx(result["probability"], abs=1e-12)


def test_cutoff_tie_is_flagged_and_changing_cutoff_keeps_the_score(application):
    original = assess_applicant(application)
    tied = assess_applicant(application, cutoff=original["probability"])
    higher = assess_applicant(application, cutoff=0.9)
    assert tied["flagged"]
    assert not higher["flagged"]
    assert higher["probability"] == original["probability"]
    pd.testing.assert_frame_equal(higher["contributions"], original["contributions"])


def test_scoring_keeps_the_record_and_fitted_imputation_unchanged(application, monkeypatch):
    original = deepcopy(application)
    pipeline = load_pipeline()
    features = pipeline.named_steps["preprocessing"].named_steps["features"]
    savings_median = features.savings_median_

    def refuse_fit(*args, **kwargs):
        raise AssertionError("Applicant scoring must use the fitted model.")

    def refuse_data(*args, **kwargs):
        raise AssertionError("Applicant scoring must not read training or final-test CSVs.")

    monkeypatch.setattr(LogisticRegression, "fit", refuse_fit)
    monkeypatch.setattr(pd, "read_csv", refuse_data)
    assess_applicant(application, pipeline=pipeline)
    assert application == original
    assert features.savings_median_ == savings_median


def test_missing_optional_values_use_saved_imputation(application):
    application["savings_balance_gbp"] = None
    application["years_at_current_address"] = None
    result = assess_applicant(application)
    assert np.isfinite(result["probability"])
    assert len(result["imputation_notes"]) == 2
    assert "savings" in " ".join(result["imputation_notes"]).lower()
    assert "address" in " ".join(result["imputation_notes"]).lower()


@pytest.mark.parametrize("field,value", [
    ("annual_income_gbp", None),
    ("annual_income_gbp", 0),
    ("annual_income_gbp", -100),
    ("annual_income_gbp", float("inf")),
    ("loan_amount_gbp", 0),
    ("loan_term_months", 0),
    ("loan_term_months", 18),
    ("loan_term_months", 84),
    ("monthly_expenses_gbp", -1),
    ("region", "Unsupported region"),
    ("has_guarantor", "Maybe"),
    ("num_dependents", 1.5),
    ("months_in_current_job", 1.5),
    ("num_existing_credit_lines", 1.5),
    ("num_late_payments_24m", 1.5),
    ("loan_term_months", 1.5),
])
def test_invalid_applications_are_rejected(application, field, value):
    application[field] = value
    with pytest.raises(ValueError):
        assess_applicant(application)


def test_missing_required_input_is_rejected(application):
    del application["annual_income_gbp"]
    with pytest.raises(ValueError):
        assess_applicant(application)


@pytest.mark.parametrize("changes", [
    {"has_savings_account": "No", "savings_balance_gbp": None},
    {"has_savings_account": "No", "savings_balance_gbp": 1},
    {"employment_status": "Unemployed", "months_in_current_job": 1},
])
def test_inconsistent_structural_zeros_are_rejected(application, changes):
    application.update(changes)
    with pytest.raises(ValueError):
        assess_applicant(application)


def test_recorded_structural_zeros_remain_valid(application):
    application.update({
        "has_savings_account": "No", "savings_balance_gbp": 0,
        "employment_status": "Unemployed", "months_in_current_job": 0,
    })
    result = assess_applicant(application)
    assert np.isfinite(result["probability"])
    assert result["imputation_notes"] == []


@pytest.mark.parametrize("cutoff", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_cutoffs_are_rejected(application, cutoff):
    with pytest.raises(ValueError):
        assess_applicant(application, cutoff=cutoff)


def test_model_loads_from_a_different_working_directory(application, tmp_path, monkeypatch):
    load_pipeline.cache_clear()
    monkeypatch.chdir(tmp_path)
    try:
        result = assess_applicant(application)
        assert result["probability"] == pytest.approx(0.58452120, abs=1e-8)
    finally:
        load_pipeline.cache_clear()


def test_grouped_reasons_preserve_every_contribution(application):
    result = assess_applicant(application)
    reasons = result["reasons"]
    assert len(reasons) == 19
    assert reasons["reason"].is_unique
    assert reasons["contribution"].sum() == pytest.approx(
        result["contributions"]["contribution"].sum(), abs=1e-12,
    )
    assert (reasons["contribution"] > 0).any()
    assert (reasons["contribution"] < 0).any()


def test_imputation_notes_report_the_exact_saved_values(application):
    pipeline = load_pipeline()
    preprocessor = pipeline.named_steps["preprocessing"]
    application["savings_balance_gbp"] = None
    application["years_at_current_address"] = None
    result = assess_applicant(application, pipeline=pipeline)
    savings = preprocessor.named_steps["features"].savings_median_
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    address_index = list(numeric.feature_names_in_).index("years_at_current_address")
    address = numeric.named_steps["imputer"].statistics_[address_index]
    assert f"£{savings:,.2f}" in " ".join(result["imputation_notes"])
    assert f"{address:g} years" in " ".join(result["imputation_notes"])


def test_a_positive_term_cannot_make_a_negative_group_an_adverse_reason(application):
    pipeline = deepcopy(load_pipeline())
    model = pipeline.named_steps["model"]
    names = list(pipeline.named_steps["preprocessing"].get_feature_names_out())
    model.coef_[:] = 0
    model.coef_[0, names.index("categorical__credit_history_Past delays")] = -3
    model.coef_[0, names.index("numeric__num_late_payments_24m")] = 2
    model.coef_[0, names.index("categorical__checking_account_status_Overdrawn")] = 0.5
    model.intercept_[:] = 3
    result = assess_applicant(application, pipeline=pipeline)
    assert result["flagged"]
    repayment = result["reasons"].set_index("reason").loc["Repayment history", "contribution"]
    assert repayment < 0
    assert "overdrawn" in result["notice"].lower()
    assert "repayment" not in result["notice"].lower()
    assert "late payments" not in result["notice"].lower()


def test_intercept_only_flag_does_not_invent_adverse_input_reasons(application):
    pipeline = deepcopy(load_pipeline())
    model = pipeline.named_steps["model"]
    model.coef_[:] = 0
    model.intercept_[:] = 2
    result = assess_applicant(application, pipeline=pipeline)
    assert result["flagged"]
    assert not (result["reasons"]["contribution"] > 0).any()
    assert "\n- " not in result["notice"]
    assert "starting score" in result["notice"].lower()


@pytest.mark.parametrize("cutoff", [None, "unknown", 0, 1])
def test_unsupported_cutoffs_raise_a_validation_error(application, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        assess_applicant(application, cutoff=cutoff)
