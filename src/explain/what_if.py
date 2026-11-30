"""I find single changes an applicant could make that would bring a flagged score below the cutoff.

Each change re-scores the application through the saved pipeline with one input altered and
everything else held fixed. It describes the model's calculation, not a promise of approval.
The search only calls predict_proba, so it does not depend on the model being logistic.
"""

import math

from src.core.preprocessing import LOAN_TERMS


# Only inputs an applicant could change when reapplying. Audit attributes are not model inputs,
# and recorded history such as late payments cannot be changed by reapplying.
ACTIONABLE_INPUTS = ("loan_amount_gbp", "loan_term_months", "existing_debt_gbp", "has_guarantor")
LOAN_AMOUNT_FLOOR = 800  # The smallest requested amount in the development data.
STEP_GBP = 100           # Suggested amounts are rounded down to a whole £100.
SEARCH_STEPS = 30        # Bisection halves the gap each step, well below £1 for any recorded amount.


def _risk(pipeline, frame, column, value):
    """I re-score the application with one input changed and everything else kept the same."""
    changed = frame.copy()
    changed.loc[changed.index[0], column] = value
    return float(pipeline.predict_proba(changed)[0, 1])


def _largest_passing_amount(pipeline, frame, column, lower, cutoff):
    """This gives me the largest whole-£100 amount whose score falls below the cutoff, if one exists.

    Bisection keeps one amount that passes and one that fails and halves the gap each step. It relies on risk rising
    with the amount, which the final model's monotone constraints guarantee for the loan amount and existing debt.
    """
    current = float(frame.iloc[0][column])
    # No suggestion if even the smallest allowed amount would still be declined.
    if not current > lower or _risk(pipeline, frame, column, float(lower)) >= cutoff:
        return None
    passing, failing = float(lower), current
    for _ in range(SEARCH_STEPS):
        middle = passing + (failing - passing) / 2
        if _risk(pipeline, frame, column, middle) < cutoff:
            passing = middle
        else:
            failing = middle
    value = max(float(lower), math.floor(passing / STEP_GBP) * STEP_GBP)
    # I re-score the rounded amount so the suggestion is checked, not just interpolated.
    if value >= current or _risk(pipeline, frame, column, value) >= cutoff:
        return None
    return value


def _nearest_passing_term(pipeline, frame, cutoff):
    """I try every other supported term and return the one closest to the request that would pass, if any."""
    current = int(frame.iloc[0]["loan_term_months"])
    passing = [term for term in LOAN_TERMS
               if term != current and _risk(pipeline, frame, "loan_term_months", float(term)) < cutoff]
    if not passing:
        return None
    # I suggest the supported term closest to the one requested.
    return min(passing, key=lambda term: (abs(term - current), term))


def actionable_changes(pipeline, frame, cutoff):
    """This gives me each single actionable change that brings this application's score below the cutoff.

    Each change is tried on its own; combinations are not suggested, so each one is enough by itself.
    """
    row = frame.iloc[0]
    changes = []
    amount = _largest_passing_amount(pipeline, frame, "loan_amount_gbp", LOAN_AMOUNT_FLOOR, cutoff)
    if amount is not None:
        changes.append(dict(
            input="loan_amount_gbp", value=amount,
            risk=_risk(pipeline, frame, "loan_amount_gbp", amount),
            text=f"A requested loan of £{amount:,.0f} or less, instead of £{row.loan_amount_gbp:,.0f}.",
        ))
    term = _nearest_passing_term(pipeline, frame, cutoff)
    if term is not None:
        changes.append(dict(
            input="loan_term_months", value=term,
            risk=_risk(pipeline, frame, "loan_term_months", float(term)),
            text=f"A loan term of {term} months, instead of {int(row.loan_term_months)} months.",
        ))
    debt = _largest_passing_amount(pipeline, frame, "existing_debt_gbp", 0, cutoff)
    if debt is not None:
        changes.append(dict(
            input="existing_debt_gbp", value=debt,
            risk=_risk(pipeline, frame, "existing_debt_gbp", debt),
            text=f"Existing debt of £{debt:,.0f} or less, instead of £{row.existing_debt_gbp:,.0f}.",
        ))
    if row.has_guarantor == "No":
        risk = _risk(pipeline, frame, "has_guarantor", "Yes")
        if risk < cutoff:
            changes.append(dict(input="has_guarantor", value="Yes", risk=risk,
                                text="Adding a guarantor to the application."))
    return changes
