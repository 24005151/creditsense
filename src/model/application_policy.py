"""The application's binary decision combines the fixed model with a basic cash-flow check.

This check is a necessary lower bound, not a complete affordability assessment. Gross
income overstates spendable income and principal-only repayments understate loan costs.
Passing it does not establish that an applicant can afford the loan. The saved credit
model, its probability and its cut-off are not changed by this application rule.
"""

from fractions import Fraction
from math import isfinite
from numbers import Real

from src.core.preprocessing import LOAN_TERMS


LOWER_BOUND_SCOPE = (
    "Necessary lower-bound check using declared monthly expenses plus loan principal "
    "divided by term against gross monthly income. It excludes tax, loan interest and "
    "fees, and any existing debt servicing or dependant costs not included in declared "
    "expenses. Passing does not establish affordability or a full creditworthiness assessment."
)


def _number(value, name):
    """Accept an ordinary numeric form value, refusing booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (Real, str)):
        raise ValueError(f"{name} must be a finite number.")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not isfinite(converted):
        raise ValueError(f"{name} must be a finite number.")
    return converted


def application_decision(record, probability, cutoff):
    """Return Approved or Declined without altering the underlying model result.

    A request fails the lower bound when even principal-only repayments and declared
    expenses leave no gross income. Equality fails too: nothing remains for tax,
    interest, fees or costs missing from the application. No percentage or income
    multiple is fitted or chosen from the reserved evaluation.
    """
    probability = _number(probability, "Model probability")
    cutoff = _number(cutoff, "Model cut-off")
    if not 0 <= probability <= 1:
        raise ValueError("Model probability must be between zero and one.")
    if not 0 < cutoff < 1:
        raise ValueError("Model cut-off must be strictly between zero and one.")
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

    gross_monthly = income / 12
    monthly_principal = amount / term
    minimum_outgoings = expenses + monthly_principal
    remaining = gross_monthly - minimum_outgoings
    if not all(isfinite(value) for value in (gross_monthly, monthly_principal, minimum_outgoings, remaining)):
        raise ValueError("Application amounts are too large for a reliable cash-flow calculation.")
    if gross_monthly <= 0 or monthly_principal <= 0:
        raise ValueError("Application amounts are too small for a reliable cash-flow calculation.")

    # Compare the supplied decimal quantities as exact fractions. Subtracting rounded
    # monthly floats can otherwise leave a tiny positive remainder at exact equality
    # (e.g. annual income 6502, expenses 200 and principal 4102 over 12 months).
    exact_remaining = (Fraction(str(income)) / 12 - Fraction(str(expenses))
                       - Fraction(str(amount)) / Fraction(str(term)))
    remaining = float(exact_remaining)
    model_declines = probability >= cutoff
    passes_lower_bound = exact_remaining > 0
    reasons = []
    if model_declines:
        reasons.append("model_risk_at_or_above_cutoff")
    if not passes_lower_bound:
        reasons.append("insufficient_income_lower_bound")
    return {
        "application_status": "Declined" if reasons else "Approved",
        "model_decision": "Declined" if model_declines else "Approved",
        "decision_reasons": reasons,
        "affordability": {
            "gross_monthly_income": gross_monthly,
            "declared_monthly_expenses": expenses,
            "monthly_principal": monthly_principal,
            "minimum_monthly_outgoings": minimum_outgoings,
            "remaining_before_tax_interest_and_other_costs": remaining,
            "passes_lower_bound": passes_lower_bound,
            "principal_only": True,
            "scope": LOWER_BOUND_SCOPE,
        },
    }
