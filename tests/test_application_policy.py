"""Boundary and regression checks for the separate application cash-flow rule."""

from copy import deepcopy

import pytest

from src.model.application_policy import application_decision


def application(**changes):
    return {"annual_income_gbp": 36000, "monthly_expenses_gbp": 1000,
            "loan_amount_gbp": 12000, "loan_term_months": 48, **changes}


def test_impossible_principal_payment_overrides_an_approving_model_without_changing_it():
    record = application(annual_income_gbp=12000, monthly_expenses_gbp=500,
                         loan_amount_gbp=45000, loan_term_months=12)
    original = deepcopy(record)
    result = application_decision(record, 0.18807852472847078, 0.5499752098111433)
    assert result["model_decision"] == "Approved"
    assert result["application_status"] == "Declined"
    assert result["decision_reasons"] == ["insufficient_income_lower_bound"]
    assert result["affordability"]["gross_monthly_income"] == 1000
    assert result["affordability"]["monthly_principal"] == 3750
    assert record == original


@pytest.mark.parametrize("term", [12, 24, 36, 48, 60, 72])
def test_reported_thirteen_thousand_income_cannot_support_a_million_pound_loan(term):
    result = application_decision(application(annual_income_gbp=13000, monthly_expenses_gbp=500,
                                             loan_amount_gbp=1000000, loan_term_months=term), 0.1, 0.55)
    assert result["application_status"] == "Declined"
    assert result["affordability"]["monthly_principal"] > result["affordability"]["gross_monthly_income"]


def test_equality_fails_but_one_pound_of_extra_annual_income_passes_the_lower_bound():
    record = application(annual_income_gbp=24000, monthly_expenses_gbp=1000,
                         loan_amount_gbp=12000, loan_term_months=12)
    equality = application_decision(record, 0.1, 0.55)
    assert equality["application_status"] == "Declined"
    assert equality["affordability"]["remaining_before_tax_interest_and_other_costs"] == 0
    above = application_decision({**record, "annual_income_gbp": 24001}, 0.1, 0.55)
    assert above["affordability"]["passes_lower_bound"] is True


def test_fractional_monthly_income_does_not_turn_exact_equality_into_an_approval():
    result = application_decision(application(annual_income_gbp=6502, monthly_expenses_gbp=200,
                                             loan_amount_gbp=4102, loan_term_months=12), 0.1, 0.55)
    assert result["application_status"] == "Declined"
    assert result["affordability"]["remaining_before_tax_interest_and_other_costs"] == 0


def test_expenses_already_exhausting_gross_income_fail_even_for_a_small_loan():
    result = application_decision(application(annual_income_gbp=12000, monthly_expenses_gbp=1000,
                                             loan_amount_gbp=800, loan_term_months=72), 0.01, 0.55)
    assert result["decision_reasons"] == ["insufficient_income_lower_bound"]


def test_risk_cutoff_is_inclusive_and_a_cashflow_pass_does_not_override_it():
    result = application_decision(application(), 0.55, 0.55)
    assert result["application_status"] == result["model_decision"] == "Declined"
    assert result["decision_reasons"] == ["model_risk_at_or_above_cutoff"]
    assert result["affordability"]["passes_lower_bound"] is True


def test_both_reasons_survive_when_both_checks_fail():
    result = application_decision(application(annual_income_gbp=12000, loan_amount_gbp=45000), 0.8, 0.55)
    assert result["decision_reasons"] == ["model_risk_at_or_above_cutoff", "insufficient_income_lower_bound"]


def test_approval_reports_the_limited_scope_without_claiming_full_affordability():
    result = application_decision(application(), 0.1, 0.55)
    assert result["application_status"] == result["model_decision"] == "Approved"
    assert result["decision_reasons"] == []
    assert result["affordability"]["principal_only"] is True
    assert "Passing does not establish affordability" in result["affordability"]["scope"]


@pytest.mark.parametrize("field,value", [
    ("annual_income_gbp", 0), ("annual_income_gbp", -1), ("annual_income_gbp", float("nan")),
    ("annual_income_gbp", float("inf")), ("annual_income_gbp", True),
    ("monthly_expenses_gbp", -1), ("monthly_expenses_gbp", float("inf")),
    ("loan_amount_gbp", 0), ("loan_amount_gbp", -1), ("loan_amount_gbp", "invalid"),
    ("loan_term_months", 0), ("loan_term_months", 18), ("loan_term_months", 12.5),
])
def test_invalid_quantities_are_refused_instead_of_receiving_a_decision(field, value):
    with pytest.raises(ValueError):
        application_decision(application(**{field: value}), 0.1, 0.55)


@pytest.mark.parametrize("probability,cutoff", [
    (-0.1, 0.55), (1.1, 0.55), (float("nan"), 0.55), (True, 0.55),
    (0.1, 0), (0.1, 1), (0.1, float("inf")),
])
def test_invalid_model_probability_or_cutoff_is_refused(probability, cutoff):
    with pytest.raises(ValueError):
        application_decision(application(), probability, cutoff)


def test_overflow_and_underflow_are_refused_without_silent_approval():
    with pytest.raises(ValueError, match="too large"):
        application_decision(application(annual_income_gbp=1.7e308, monthly_expenses_gbp=1.7e308,
                                         loan_amount_gbp=1.7e308, loan_term_months=12), 0.1, 0.55)
    with pytest.raises(ValueError, match="too small"):
        application_decision(application(annual_income_gbp=5e-324), 0.1, 0.55)


def test_missing_cashflow_input_is_an_explicit_validation_error():
    record = application()
    del record["loan_amount_gbp"]
    with pytest.raises(ValueError, match="Missing application field: loan_amount_gbp"):
        application_decision(record, 0.1, 0.55)
