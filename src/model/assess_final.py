"""I score one application with the selected EBM and explain it two ways.

The technical explanation gives the baseline, the scale and every input's exact contribution.
The applicant notice gives the decision first and the main reasons in everyday words, with no
scores, probabilities or field names, then what the applicant can do next.
Both come from the same calculation, so the notice can only give reasons the model actually used.
"""

from math import exp, isclose

import numpy as np
import pandas as pd

from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, NUMERIC_COLUMNS
from src.explain.what_if import actionable_changes
from src.model.final_model import AFFORDABILITY, input_names, load_final_model, load_final_policy, load_seed_models
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record


CONTRIBUTION_COLUMNS = ["input", "value_used", "contribution"]  # the "All input contributions" table in the app
# Fictional applications for the demonstration. The declined example is the earlier flagged example with income
# lowered to £32,000 (at £36,000 the final model approves it); the approved one also has £5,000 of debt, not £19,000.
FINAL_EXAMPLES = {
    "Declined example": {**FICTIONAL_APPLICANTS["Flagged example"], "annual_income_gbp": 32000},
}
FINAL_EXAMPLES["Approved example"] = {**FINAL_EXAMPLES["Declined example"], "existing_debt_gbp": 5000}
# Related inputs are added together into one plain-English reason, e.g. debt and debt-to-income become one reason.
GROUPS = {
    "existing_debt_gbp": "Debt compared with income", "debt_to_annual_income": "Debt compared with income",
    "monthly_expenses_gbp": "Expenses compared with income", "expenses_to_monthly_income": "Expenses compared with income",
    AFFORDABILITY: "Loan repayment compared with income", "num_late_payments_24m": "Repayment history",
    "num_dependents": "Dependants", "months_in_current_job": "Time in current job", "annual_income_gbp": "Income",
    "years_at_current_address": "Time at current address", "num_existing_credit_lines": "Existing credit accounts",
    "savings_balance_gbp": "Savings", "loan_amount_gbp": "Amount requested", "loan_term_months": "Loan length",
    "has_savings_account": "Savings account", "has_guarantor": "Guarantor",
    "previous_application_declined": "Previous declined application", "region": "Region",
    "employment_status": "Employment type", "checking_account_status": "Current account",
    "loan_purpose": "Loan purpose", "application_channel": "How the application was made",
}
# Everyday wording for each credit-history category, used in the notice.
HISTORY_WORDS = {"All paid on time": "all credit repaid on time", "Existing credits paid": "existing credit being repaid as agreed",
                 "No credits taken": "no previous credit", "Past delays": "past delays in repayments",
                 "Critical account": "a serious problem with a credit account"}


def reason_group(term):
    """I map a transformed input to its reason group; one-hot category columns join their field's reason."""
    if term in GROUPS:
        return GROUPS[term]
    if term.startswith("credit_history_"):
        return "Repayment history"
    return GROUPS[next(name for name in CATEGORIES if term.startswith(name + "_"))]


def grouped_contributions(pipeline, X):
    """This gives me one row per applicant and one column per reason group, in log-odds; used for the seed-stability
    check."""
    transformed = pipeline.named_steps["preprocessing"].transform(X)
    terms = pd.DataFrame(np.asarray(pipeline.named_steps["model"].eval_terms(transformed)),
                         columns=input_names(pipeline), index=X.index)
    return terms.T.groupby(terms.columns.map(reason_group), sort=False).sum().T


def top_reasons(grouped, count=3):
    """This gives me the up-to-three largest positive reason groups for each applicant, largest first.

    Only reasons that raise the risk count; a reason that lowers it cannot explain a decline.
    """
    order = np.argsort(-grouped.to_numpy(), axis=1, kind="stable")[:, :count]
    names = grouped.columns.to_numpy()
    return [tuple(names[i] for i in row if grouped.iat[r, i] > 1e-12) for r, row in enumerate(order)]


def _reason_words(row):
    """This gives me everyday wording for each reason, using the applicant's own figures and no field names or
    scores."""
    late = int(row.num_late_payments_24m)
    current = {"Overdrawn": "Your current account being overdrawn",
               "No account": "Not having a current account"}.get(
        row.checking_account_status, "The balance in your current account")
    return {
        "Repayment history": f"Your credit record, which shows {HISTORY_WORDS[row.credit_history]}"
                             + (f" and {late} late payment{'s' if late != 1 else ''} in the last two years" if late else ""),
        "Debt compared with income": f"The amount you already owe (£{row.existing_debt_gbp:,.0f}) compared with your yearly income (£{row.annual_income_gbp:,.0f})",
        "Expenses compared with income": f"Your regular monthly spending (£{row.monthly_expenses_gbp:,.0f}) compared with your income",
        "Loan repayment compared with income": "How much of your monthly income the repayments on this loan would take",
        "Dependants": f"The number of people who depend on you financially ({int(row.num_dependents)})",
        "Time in current job": f"The time you have been in your current job ({int(row.months_in_current_job)} months)",
        "Income": f"Your yearly income (£{row.annual_income_gbp:,.0f})",
        "Time at current address": f"The time you have lived at your current address ({row.years_at_current_address:g} years)",
        "Existing credit accounts": f"The number of credit accounts you already have ({int(row.num_existing_credit_lines)})",
        "Savings": f"Your savings (£{row.savings_balance_gbp:,.0f})",
        "Amount requested": f"The amount you asked to borrow (£{row.loan_amount_gbp:,.0f})",
        "Loan length": f"The length of the loan you asked for ({int(row.loan_term_months)} months)",
        "Savings account": "Not having a savings account" if row.has_savings_account == "No" else "Your savings account",
        "Guarantor": "Not having a guarantor" if row.has_guarantor == "No" else "Your guarantor arrangement",
        "Previous declined application": "A previous credit application of yours being declined"
                                         if row.previous_application_declined == "Yes" else "Your previous credit applications",
        "Region": f"Where you live ({row.region})",
        "Employment type": f"Your type of employment ({row.employment_status.lower()})",
        "Current account": current,
        "Loan purpose": f"What the loan is for ({row.loan_purpose.lower()})",
        "How the application was made": f"How you applied ({row.application_channel.lower()})",
    }


def _change_words(change, row):
    """This gives me everyday wording for one change that would have been enough for approval."""
    value, field = change["value"], change["input"]
    if field == "loan_amount_gbp":
        return f"Borrowing £{value:,.0f} or less instead of £{row.loan_amount_gbp:,.0f}."
    if field == "loan_term_months":
        return f"Repaying over {value} months instead of {int(row.loan_term_months)} months."
    if field == "existing_debt_gbp":
        return f"Having existing debts of £{value:,.0f} or less instead of £{row.existing_debt_gbp:,.0f}."
    if field == "has_guarantor":
        return "Adding a guarantor to the application."
    raise ValueError(f"No wording for a suggested change to {field}.")


def assess(record, pipeline=None, policy=None, seed_models=None):
    """This gives me the decision, the exact technical explanation and the applicant notice for one application.

    The saved model, policy and seed refits are loaded unless passed in (the tests pass their own).
    """
    # I validate the record and put it in the model's input order.
    frame = _prepare_record(record)
    pipeline = load_final_model() if pipeline is None else pipeline
    policy = load_final_policy() if policy is None else policy
    seed_models = load_seed_models() if seed_models is None else seed_models
    cutoff = float(policy["cutoff"])
    preprocessor, model = pipeline.named_steps["preprocessing"], pipeline.named_steps["model"]
    transformed = preprocessor.transform(frame)
    # eval_terms gives each input's score from its curve; the intercept is the baseline. Because each curve averages
    # zero over the development data, the intercept is the score of an average development applicant.
    contributions = np.asarray(model.eval_terms(transformed))[0]
    baseline = float(np.ravel(model.intercept_)[0])
    log_odds = baseline + float(contributions.sum())
    # The explanation must reproduce the model's own score before it is shown to anyone.
    if not isclose(log_odds, float(np.ravel(model.decision_function(transformed))[0]), abs_tol=1e-9):
        raise ValueError("The explanation could not reproduce the model's score.")
    # The logistic function turns log-odds into a probability; check it matches the model's own probability too.
    probability = float(pipeline.predict_proba(frame)[0, 1])
    if not isclose(probability, 1 / (1 + exp(-log_odds)), abs_tol=1e-9):
        raise ValueError("The converted score does not match the model's probability.")
    terms = input_names(pipeline)
    table = pd.DataFrame({"input": terms, "value_used": transformed[0], "contribution": contributions},
                         columns=CONTRIBUTION_COLUMNS)
    # I add the 48 contributions into reason groups, largest first.
    reasons = (table.assign(reason=table["input"].map(reason_group))
               .groupby("reason", sort=False, as_index=False)["contribution"].sum()
               .sort_values("contribution", ascending=False, kind="stable").reset_index(drop=True))

    # Values the saved pipeline substituted for blanks, reported in plain words.
    prepared = preprocessor.named_steps["features"].transform(frame)
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    filled = []
    if pd.isna(frame.at[0, "savings_balance_gbp"]):
        filled.append(f"You did not give your savings balance, so we used a typical figure for people with a savings "
                      f"account (£{prepared.at[0, 'savings_balance_gbp']:,.0f}). If you tell us the real figure, we can "
                      "look at your application again.")
    if pd.isna(frame.at[0, "years_at_current_address"]):
        typical = numeric.named_steps["imputer"].statistics_[list(numeric.feature_names_in_).index("years_at_current_address")]
        prepared.at[0, "years_at_current_address"] = typical
        filled.append(f"You did not tell us how long you have lived at your current address, so we used a typical "
                      f"figure ({typical:g} years). If you tell us the real figure, we can look at your application again.")
    # I put Yes/No back as words for the notice wording.
    for column in BINARY_COLUMNS:
        prepared[column] = frame[column]
    row = prepared.iloc[0]
    words = _reason_words(row)

    # Only reasons that every seed refit also puts in its top three go into the notice.
    reference = list(reasons.loc[reasons["contribution"] > 1e-12].head(3)["reason"])
    seed_tops = [top_reasons(grouped_contributions(model, frame))[0] for model in seed_models.values()]
    stable = [reason for reason in reference if all(reason in top for top in seed_tops)]

    # A score at or above the cutoff is declined. Only declines get suggested changes, each checked by re-scoring.
    declined = probability >= cutoff
    changes = actionable_changes(pipeline, frame, cutoff) if declined else []
    loan = f"£{row.loan_amount_gbp:,.0f} over {int(row.loan_term_months)} months"
    # The notice: decision first, then stable reasons, then what to do next and the changes that would have been enough.
    if declined:
        lines = [f"We are sorry, but we cannot approve your application to borrow {loan}.", ""]
        if stable:
            lines.append("The main reasons for this decision were:")
            lines.extend(f"- {words[name]}." for name in stable)
        else:
            lines.append("No single part of your application stood out consistently; the decision reflects your "
                         "application as a whole. A member of staff can explain it in more detail.")
        lines += ["", "What you can do next",
                  "- If any information in your application is wrong, tell us and we will look at it again.",
                  "- You can ask for a member of our staff to review this decision."]
        if changes:
            lines += ["", "Changes that would have been enough",
                      "With everything else the same, any one of these changes would have been enough for us to approve "
                      "your application:"]
            lines.extend(f"- {_change_words(change, row)}" for change in changes)
            lines.append("This is a guide based on the information you gave us, not a promise that a new application "
                         "will be approved.")
    else:
        lines = [f"Your application to borrow {loan} has passed our credit check. We will contact you about the next steps."]
    if filled:
        lines += ["", *filled]

    return dict(probability=probability, declined=declined, cutoff=cutoff, baseline=baseline, log_odds=log_odds,
                contributions=table, reasons=reasons, changes=changes, filled=filled,
                notice="\n".join(lines).rstrip(), reference_reasons=reference, stable_reasons=stable,
                unstable_reasons=[reason for reason in reference if reason not in stable],
                notice_reasons=stable if declined else [])


def technical_summary(result):
    """This gives me the staff-facing explanation: model, output scale, baseline, contributions, total, limits and
    reason stability."""
    total = result["contributions"]["contribution"].sum()
    return (
        "Model: additive Explainable Boosting Machine with the repayment-to-income ratio and monotone constraints.\n\n"
        "Output scale: log-odds of default within two years, converted to a probability with the logistic function.\n\n"
        f"Baseline: {result['baseline']:+.6f} log-odds, the model's intercept. Every input's contributions average zero "
        "across the 4,800 development records, so the baseline is the score of an average development applicant.\n\n"
        f"Contributions: the {len(result['contributions'])} values in the table add {total:+.6f}. Positive values raise the "
        "risk and negative values lower it. Baseline plus contributions gives "
        f"{result['log_odds']:+.6f} log-odds, which converts to {result['probability']:.4%}. The cutoff is "
        f"{result['cutoff']:.4%}, so the application is {'declined' if result['declined'] else 'approved'}.\n\n"
        "Because the model is additive, these contributions are exact and equal its SHAP values against the average "
        "development applicant. They describe how the model scores this application, not what causes default.\n\n"
        "Reason stability: the model was refitted with four other seeds. "
        + (f"Reasons in every version's top three: {', '.join(result['stable_reasons']) or 'none'}. "
           f"Left out of the notice as unstable: {', '.join(result['unstable_reasons']) or 'none'}."
           if result["reference_reasons"] else "No input raised the risk, so there are no reasons to check.")
    )
