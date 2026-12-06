"""I combine the frozen model with a narrow repayment guard to give the app's yes/no decision.

From 27 November to 6 December the app also declined whenever declared expenses plus the monthly
principal used up gross monthly income. On the development data that broad rule added 526 false
flags and failed 54.3% of renters, so on 6 December I replaced it with the narrower guard that I
declared and checked in Entry 48 (Entry 57). The guard declines only two kinds of request:

- the monthly principal alone reaches gross monthly income, so the loan could not be repaid even
  with no other spending, tax, interest or fees; or
- the income or the loan amount lies outside the 4,800 development applications, overall or for
  the applicant's employment status, where the model's estimate is not supported.

Neither part declines any development application, so on development data the app gives the same
decisions as the model alone. A real lender would pass an out-of-range application to a person; my
tutor asked for Approved or Declined with no staff-review stage, so the demonstration declines it and
its notice says a person would assess it in a real application. Passing the guard is not an affordability assessment. The saved
model, its probability and its cut-off are not changed by this rule. I keep the old broad rule as
cash_flow_lower_bound so that the 27 November studies still reproduce.
"""

from fractions import Fraction
from math import isfinite
from numbers import Real

from src.core.preprocessing import LOAN_TERMS


# These are the smallest and largest incomes and the largest loan among the 4,800 development
# applications, the same bounds recorded in experiments/decision_rules/results/protocol.json.
# A test checks them against the development data, so they cannot drift from it.
DEVELOPMENT_RANGE = {"income_min": 6500.0, "income_max": 171520.0, "loan_max": 45000.0}

# The income range and largest loan for each employment status among the 4,800 development applications.
# An unemployed applicant declaring £32,000, say, is outside anything the model saw for that status.
# A test checks these against the development data.
EMPLOYMENT_RANGES = {
    "Fixed-term": {"income_min": 7080.0, "income_max": 113640.0, "loan_max": 45000.0},
    "Permanent": {"income_min": 6500.0, "income_max": 171520.0, "loan_max": 45000.0},
    "Retired": {"income_min": 7450.0, "income_max": 59360.0, "loan_max": 24000.0},
    "Self-employed": {"income_min": 9730.0, "income_max": 156100.0, "loan_max": 45000.0},
    "Unemployed": {"income_min": 6500.0, "income_max": 28560.0, "loan_max": 10200.0},
    "Zero-hours": {"income_min": 6500.0, "income_max": 53780.0, "loan_max": 26500.0},
}

GUARD_SCOPE = (
    "Narrow repayment guard: the monthly loan principal alone is compared with gross monthly income, "
    "and income and loan amount are compared with the development range, overall and for the applicant's "
    "employment status. It ignores tax, interest, fees, "
    "declared expenses and other commitments. Passing does not establish affordability."
)

LOWER_BOUND_SCOPE = (
    "Necessary lower-bound check using declared monthly expenses plus loan principal "
    "divided by term against gross monthly income. It excludes tax, loan interest and "
    "fees, and any existing debt servicing or dependant costs not included in declared "
    "expenses. Passing does not establish affordability or a full creditworthiness assessment."
)


def _number(value, name):
    """I accept an ordinary numeric form value and refuse booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not isfinite(converted):
        raise ValueError(f"{name} must be a finite number.")
    return converted


def _amounts(record):
    """I read and check the four amounts both rules use, refusing anything that would give an unreliable sum."""
    names = ("annual_income_gbp", "monthly_expenses_gbp", "loan_amount_gbp", "loan_term_months")
    try:
        income, expenses, amount, term = (_number(record[name], name) for name in names)
    except KeyError as error:
        raise ValueError(f"Missing application field: {error.args[0]}.") from error
    if income <= 0:
        raise ValueError("Annual income must be greater than zero.")
    if amount <= 0:
        raise ValueError("Loan amount must be greater than zero.")
    if expenses < 0:
        raise ValueError("Monthly expenses cannot be negative.")
    if term not in LOAN_TERMS:
        raise ValueError("Loan term must be one of 12, 24, 36, 48, 60 or 72 months.")
    gross_monthly, monthly_principal = income / 12, amount / term
    if not all(isfinite(value) for value in (gross_monthly, monthly_principal, expenses + monthly_principal,
                                             gross_monthly - expenses - monthly_principal)):
        raise ValueError("Application amounts are too large for a reliable cash-flow calculation.")
    if gross_monthly <= 0 or monthly_principal <= 0:
        raise ValueError("Application amounts are too small for a reliable cash-flow calculation.")
    return income, expenses, amount, term


def _exact(value):
    """I compare the entered decimals as exact fractions, so equality is never decided by float rounding."""
    return Fraction(str(value))


def repayment_guard(record):
    """I check the narrow guard: principal alone against gross monthly income, and the development range."""
    income, _, amount, term = _amounts(record)
    # Exact fractions: an income of 12,000 and a 12,000 loan over 12 months is exact equality, which fails.
    principal_reaches_income = _exact(amount) / _exact(term) >= _exact(income) / 12
    outside = []
    if income < DEVELOPMENT_RANGE["income_min"]:
        outside.append("income_below_range")
    if income > DEVELOPMENT_RANGE["income_max"]:
        outside.append("income_above_range")
    if amount > DEVELOPMENT_RANGE["loan_max"]:
        outside.append("loan_above_range")
    # The employment check runs whenever the status is given, as it always is in the app.
    status = record.get("employment_status")
    unusual, status_range = [], None
    if status is not None:
        if status not in EMPLOYMENT_RANGES:
            raise ValueError("Employment status is not supported.")
        status_range = EMPLOYMENT_RANGES[status]
        # I only flag the employment-specific range where the overall range has not already failed for that amount.
        income_outside = {"income_below_range", "income_above_range"} & set(outside)
        if not income_outside and not status_range["income_min"] <= income <= status_range["income_max"]:
            unusual.append("income_unusual_for_employment")
        if "loan_above_range" not in outside and amount > status_range["loan_max"]:
            unusual.append("loan_unusual_for_employment")
    return {
        "gross_monthly_income": income / 12,
        "monthly_principal": amount / term,
        "principal_reaches_income": principal_reaches_income,
        "outside_development_range": outside,
        "development_range": dict(DEVELOPMENT_RANGE),
        "employment_status": status,
        "employment_range": dict(status_range) if status_range else None,
        "unusual_for_employment": unusual,
        "passes_guard": not principal_reaches_income and not outside and not unusual,
        "scope": GUARD_SCOPE,
    }


def cash_flow_lower_bound(record):
    """I keep the broad 27 November rule for comparison only: expenses plus principal must leave some gross income.

    The app no longer uses it. Equality fails, as it did then.
    """
    income, expenses, amount, term = _amounts(record)
    gross_monthly, monthly_principal = income / 12, amount / term
    exact_remaining = _exact(income) / 12 - _exact(expenses) - _exact(amount) / _exact(term)
    return {
        "gross_monthly_income": gross_monthly,
        "declared_monthly_expenses": expenses,
        "monthly_principal": monthly_principal,
        "minimum_monthly_outgoings": expenses + monthly_principal,
        "remaining_before_tax_interest_and_other_costs": float(exact_remaining),
        "passes_lower_bound": exact_remaining > 0,
        "principal_only": True,
        "scope": LOWER_BOUND_SCOPE,
    }


def application_decision(record, probability, cutoff):
    """I return Approved or Declined, keeping the model's own decision and every reason for a decline.

    The guard can only add a decline; it never reverses one the model makes. No threshold here was
    fitted or chosen from the reserved evaluation.
    """
    probability = _number(probability, "Model probability")
    cutoff = _number(cutoff, "Model cut-off")
    if not 0 <= probability <= 1:
        raise ValueError("Model probability must be between zero and one.")
    if not 0 < cutoff < 1:
        raise ValueError("Model cut-off must be strictly between zero and one.")
    guard = repayment_guard(record)
    model_declines = probability >= cutoff
    reasons = []
    if model_declines:
        reasons.append("model_risk_at_or_above_cutoff")
    if guard["principal_reaches_income"]:
        reasons.append("principal_reaches_income")
    if guard["outside_development_range"]:
        reasons.append("outside_development_range")
    if guard["unusual_for_employment"]:
        reasons.append("unusual_for_employment_status")
    return {
        "application_status": "Declined" if reasons else "Approved",
        "model_decision": "Declined" if model_declines else "Approved",
        "decision_reasons": reasons,
        "repayment_guard": guard,
    }
