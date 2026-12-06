"""I check the narrow repayment guard's boundaries, and that the replaced 27 November rule still behaves as recorded."""

from copy import deepcopy

import pandas as pd
import pytest

from src.core.config import PROCESSED_DIR
from src.model.application_policy import DEVELOPMENT_RANGE, EMPLOYMENT_RANGES, application_decision, cash_flow_lower_bound


def application(**changes):
    return {"annual_income_gbp": 36000, "monthly_expenses_gbp": 1000,
            "loan_amount_gbp": 12000, "loan_term_months": 48, **changes}


def test_impossible_principal_payment_overrides_an_approving_model_without_changing_it():
    """I check a loan whose principal alone is far above gross income is declined, and the record is untouched."""
    record = application(annual_income_gbp=12000, monthly_expenses_gbp=500,
                         loan_amount_gbp=45000, loan_term_months=12)
    original = deepcopy(record)
    result = application_decision(record, 0.18807852472847078, 0.5499752098111433)
    assert result["model_decision"] == "Approved"
    assert result["application_status"] == "Declined"
    assert result["decision_reasons"] == ["principal_reaches_income"]
    assert result["repayment_guard"]["gross_monthly_income"] == 1000
    assert result["repayment_guard"]["monthly_principal"] == 3750
    assert record == original


@pytest.mark.parametrize("term", [12, 24, 36, 48, 60, 72])
def test_reported_thirteen_thousand_income_cannot_support_a_million_pound_loan(term):
    """I check the guard still declines the £1 million request on £13,000 income at every supported term."""
    result = application_decision(application(annual_income_gbp=13000, monthly_expenses_gbp=500,
                                             loan_amount_gbp=1000000, loan_term_months=term), 0.1, 0.55)
    assert result["application_status"] == "Declined"
    assert result["decision_reasons"] == ["principal_reaches_income", "outside_development_range"]
    assert result["repayment_guard"]["outside_development_range"] == ["loan_above_range"]


def test_principal_equal_to_gross_income_fails_but_one_more_pound_of_income_passes():
    """I check exact equality counts as reaching income, and £1 more yearly income passes."""
    record = application(annual_income_gbp=24000, loan_amount_gbp=24000, loan_term_months=12)
    equality = application_decision(record, 0.1, 0.55)
    assert equality["decision_reasons"] == ["principal_reaches_income"]
    above = application_decision({**record, "annual_income_gbp": 24001}, 0.1, 0.55)
    assert above["application_status"] == "Approved"
    assert above["repayment_guard"]["passes_guard"] is True


def test_fractional_monthly_income_does_not_turn_exact_equality_into_an_approval():
    """I check equality is decided exactly even when monthly income is a recurring decimal."""
    result = application_decision(application(annual_income_gbp=6502, loan_amount_gbp=6502, loan_term_months=12), 0.1, 0.55)
    assert result["decision_reasons"] == ["principal_reaches_income"]


def test_declared_expenses_no_longer_decline_on_their_own():
    """I check the change from 27 November: high declared expenses alone no longer decline, though the old rule did."""
    record = application(annual_income_gbp=12000, monthly_expenses_gbp=1000, loan_amount_gbp=800, loan_term_months=72)
    assert application_decision(record, 0.01, 0.55)["application_status"] == "Approved"
    assert cash_flow_lower_bound(record)["passes_lower_bound"] is False


@pytest.mark.parametrize("changes,outside", [
    (dict(annual_income_gbp=6499.99), ["income_below_range"]),
    (dict(annual_income_gbp=6500), []),
    (dict(annual_income_gbp=171520), []),
    (dict(annual_income_gbp=171520.01), ["income_above_range"]),
    (dict(loan_amount_gbp=45000), []),
    (dict(loan_amount_gbp=45000.01), ["loan_above_range"]),
])
def test_the_development_range_boundaries_are_inclusive(changes, outside):
    """I check the range guard declines only strictly outside the development range."""
    record = application(loan_term_months=72, **changes)
    result = application_decision(record, 0.1, 0.55)
    assert result["repayment_guard"]["outside_development_range"] == outside
    assert result["application_status"] == ("Declined" if outside else "Approved")


def test_stored_range_matches_the_development_data():
    """I check the guard's stored bounds are exactly the development data's income range and largest loan."""
    development = pd.read_csv(PROCESSED_DIR / "train.csv", usecols=["annual_income_gbp", "loan_amount_gbp"])
    assert DEVELOPMENT_RANGE == {"income_min": float(development.annual_income_gbp.min()),
                                 "income_max": float(development.annual_income_gbp.max()),
                                 "loan_max": float(development.loan_amount_gbp.max())}


def test_stored_employment_ranges_match_the_development_data():
    """I check each employment status's income range and largest loan are exactly those in the development data."""
    development = pd.read_csv(PROCESSED_DIR / "train.csv", usecols=["employment_status", "annual_income_gbp", "loan_amount_gbp"])
    measured = {status: {"income_min": float(group.annual_income_gbp.min()), "income_max": float(group.annual_income_gbp.max()),
                         "loan_max": float(group.loan_amount_gbp.max())} for status, group in development.groupby("employment_status")}
    assert EMPLOYMENT_RANGES == measured


def test_an_unemployed_applicant_with_an_income_the_model_never_saw_is_not_approved():
    """I check an unemployed applicant declaring £32,000 is declined as an unusual combination, even if the model approves."""
    result = application_decision(application(employment_status="Unemployed", annual_income_gbp=32000, loan_amount_gbp=5000), 0.1, 0.55)
    assert result["model_decision"] == "Approved" and result["application_status"] == "Declined"
    assert result["decision_reasons"] == ["unusual_for_employment_status"]
    assert result["repayment_guard"]["unusual_for_employment"] == ["income_unusual_for_employment"]


@pytest.mark.parametrize("changes,unusual", [
    (dict(employment_status="Unemployed", annual_income_gbp=28560, loan_amount_gbp=10200), []),
    (dict(employment_status="Unemployed", annual_income_gbp=28560.01, loan_amount_gbp=10200), ["income_unusual_for_employment"]),
    (dict(employment_status="Unemployed", annual_income_gbp=20000, loan_amount_gbp=10200.01), ["loan_unusual_for_employment"]),
    (dict(employment_status="Retired", annual_income_gbp=7449, loan_amount_gbp=5000), ["income_unusual_for_employment"]),
    (dict(employment_status="Permanent", annual_income_gbp=171520, loan_amount_gbp=45000), []),
])
def test_the_employment_ranges_are_inclusive(changes, unusual):
    """I check the employment-specific range declines only strictly outside what that status showed in development."""
    result = application_decision(application(loan_term_months=72, **changes), 0.1, 0.55)
    assert result["repayment_guard"]["unusual_for_employment"] == unusual
    assert result["application_status"] == ("Declined" if unusual else "Approved")


def test_an_amount_outside_the_overall_range_is_not_flagged_twice():
    """I check a loan above the overall maximum gives the overall reason only, not a second employment reason."""
    result = application_decision(application(employment_status="Unemployed", annual_income_gbp=20000,
                                              loan_amount_gbp=50000, loan_term_months=72), 0.1, 0.55)
    assert result["decision_reasons"] == ["outside_development_range"]
    assert result["repayment_guard"]["unusual_for_employment"] == []


def test_an_unknown_employment_status_is_refused():
    """I check a status the model never saw raises an error instead of skipping the range check."""
    with pytest.raises(ValueError, match="Employment status"):
        application_decision(application(employment_status="Student"), 0.1, 0.55)


def test_risk_cutoff_is_inclusive_and_a_guard_pass_does_not_override_it():
    """I check a score exactly at the cut-off declines, whatever the guard says."""
    result = application_decision(application(), 0.55, 0.55)
    assert result["application_status"] == result["model_decision"] == "Declined"
    assert result["decision_reasons"] == ["model_risk_at_or_above_cutoff"]
    assert result["repayment_guard"]["passes_guard"] is True


def test_every_reason_survives_when_the_model_and_the_guard_both_decline():
    """I check a decline keeps the model's reason and each guard reason."""
    result = application_decision(application(annual_income_gbp=6000, loan_amount_gbp=46000, loan_term_months=12), 0.8, 0.55)
    assert result["decision_reasons"] == ["model_risk_at_or_above_cutoff", "principal_reaches_income", "outside_development_range"]
    assert result["repayment_guard"]["outside_development_range"] == ["income_below_range", "loan_above_range"]


def test_approval_reports_the_limited_scope_without_claiming_affordability():
    """I check an approval carries the guard's scope note and makes no affordability claim."""
    result = application_decision(application(), 0.1, 0.55)
    assert result["application_status"] == result["model_decision"] == "Approved"
    assert result["decision_reasons"] == []
    assert "Passing does not establish affordability" in result["repayment_guard"]["scope"]


def test_the_replaced_broad_rule_still_reproduces_its_27_november_behaviour():
    """I check the kept 27 November rule: equality fails, £1 more passes, and it counts declared expenses."""
    record = application(annual_income_gbp=24000, monthly_expenses_gbp=1000, loan_amount_gbp=12000, loan_term_months=12)
    assert cash_flow_lower_bound(record)["remaining_before_tax_interest_and_other_costs"] == 0
    assert cash_flow_lower_bound(record)["passes_lower_bound"] is False
    assert cash_flow_lower_bound({**record, "annual_income_gbp": 24001})["passes_lower_bound"] is True
    fractional = application(annual_income_gbp=6502, monthly_expenses_gbp=200, loan_amount_gbp=4102, loan_term_months=12)
    assert cash_flow_lower_bound(fractional)["remaining_before_tax_interest_and_other_costs"] == 0


@pytest.mark.parametrize("field,value", [
    ("annual_income_gbp", 0), ("annual_income_gbp", -1), ("annual_income_gbp", float("nan")),
    ("annual_income_gbp", float("inf")), ("annual_income_gbp", True),
    ("monthly_expenses_gbp", -1), ("monthly_expenses_gbp", float("inf")),
    ("loan_amount_gbp", 0), ("loan_amount_gbp", -1), ("loan_amount_gbp", "invalid"),
    ("loan_term_months", 0), ("loan_term_months", 18), ("loan_term_months", 12.5),
])
def test_invalid_quantities_are_refused_instead_of_receiving_a_decision(field, value):
    """I check impossible amounts raise an error instead of getting a decision."""
    with pytest.raises(ValueError):
        application_decision(application(**{field: value}), 0.1, 0.55)


@pytest.mark.parametrize("probability,cutoff", [
    (-0.1, 0.55), (1.1, 0.55), (float("nan"), 0.55), (True, 0.55),
    (0.1, 0), (0.1, 1), (0.1, float("inf")),
])
def test_invalid_model_probability_or_cutoff_is_refused(probability, cutoff):
    """I check an impossible probability or cut-off is refused."""
    with pytest.raises(ValueError):
        application_decision(application(), probability, cutoff)


def test_overflow_and_underflow_are_refused_without_silent_approval():
    """I check amounts too large or too small to calculate reliably are refused, not approved."""
    with pytest.raises(ValueError, match="too large"):
        application_decision(application(annual_income_gbp=1.7e308, monthly_expenses_gbp=1.7e308,
                                         loan_amount_gbp=1.7e308, loan_term_months=12), 0.1, 0.55)
    with pytest.raises(ValueError, match="too small"):
        application_decision(application(annual_income_gbp=5e-324), 0.1, 0.55)


def test_missing_input_is_an_explicit_validation_error():
    """I check a missing amount is named in the error message."""
    record = application()
    del record["loan_amount_gbp"]
    with pytest.raises(ValueError, match="Missing application field: loan_amount_gbp"):
        application_decision(record, 0.1, 0.55)
