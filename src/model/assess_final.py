"""I score one application with the selected EBM and explain it two ways.

The technical explanation gives the baseline, the scale and every input's exact contribution.
The applicant notice gives the decision first and the main reasons in everyday words, with no
scores, probabilities or field names, then what the applicant can do next.
Both come from the same calculation, so the notice can only give reasons the model actually used.
"""

from math import isclose

import numpy as np
import pandas as pd

from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, NUMERIC_COLUMNS
from src.explain.what_if import actionable_changes
from src.explain.explain_ebm_shap import explain_ebm
from src.model.final_model import AFFORDABILITY, input_names, load_final_model, load_final_policy, load_seed_models
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record
from src.model.application_policy import application_decision


CONTRIBUTION_COLUMNS = ["input", "value_used", "contribution"]  # the "All input contributions" table in the app
# Fictional applications for the demonstration. The declined example is the earlier flagged example with income
# lowered to £32,000 (at £36,000 the final model approves it); the approved one also has £5,000 of debt, not £19,000.
FINAL_EXAMPLES = {
    "Declined example": {**FICTIONAL_APPLICANTS["Flagged example"], "annual_income_gbp": 32000},
}
FINAL_EXAMPLES["Approved example"] = {**FINAL_EXAMPLES["Declined example"], "existing_debt_gbp": 5000}
# This development record has no recorded default within 24 months. Its out-of-fold score was 55.2567%;
# the saved full-development model includes it and gives a different, illustrative score of 55.5356%.
FINAL_EXAMPLES["Development false flag"] = {
    "num_dependents": 2, "months_in_current_job": 42, "annual_income_gbp": 35140,
    "monthly_expenses_gbp": 3030, "years_at_current_address": 1.3, "existing_debt_gbp": 11460,
    "num_existing_credit_lines": 4, "num_late_payments_24m": 1, "savings_balance_gbp": 2950,
    "loan_amount_gbp": 6800, "loan_term_months": 24, "has_savings_account": "Yes",
    "has_guarantor": "No", "previous_application_declined": "No", "region": "Yorkshire",
    "employment_status": "Self-employed", "credit_history": "All paid on time",
    "checking_account_status": "0 to 500 GBP", "loan_purpose": "Debt consolidation",
    "application_channel": "Online",
}
# APP-005602: a development record with no recorded default within 24 months. Its out-of-fold score is 56.3675%,
# above the 54.9975% cut-off; the saved full-development model trained on it and gives 60.5819%, so label the two
# scores separately. It passes the repayment guard, and it also passed the broader 27 November cash-flow rule
# (GBP 60.42 a month left), so the model alone causes the decline. Inputs come from experiments/income_loan_followup/results/current_bad_case_inputs.csv. It was chosen after
# studying development errors: an illustration of a failure, not an estimate of the error rate.
FINAL_EXAMPLES["Model-only false flag (APP-005602)"] = {
    "num_dependents": 6, "months_in_current_job": 69, "annual_income_gbp": 39380, "monthly_expenses_gbp": 3090,
    "years_at_current_address": 4.7, "existing_debt_gbp": 29200, "num_existing_credit_lines": 1,
    "num_late_payments_24m": 4, "savings_balance_gbp": 0.0, "loan_amount_gbp": 6300, "loan_term_months": 48,
    "has_savings_account": "No", "has_guarantor": "No", "previous_application_declined": "No", "region": "Scotland",
    "employment_status": "Self-employed", "credit_history": "Past delays",
    "checking_account_status": "500 GBP or more", "loan_purpose": "Holiday", "application_channel": "Broker",
}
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


def top_reasons(grouped, count=3, direction=1):
    """Select up to three signed reason groups: positive for decline, negative for approval.

    A protective contribution can support approval; only adverse contributions explain a model decline.
    """
    signed = direction * grouped
    order = np.argsort(-signed.to_numpy(), axis=1, kind="stable")[:, :count]
    names = grouped.columns.to_numpy()
    return [tuple(names[i] for i in row if signed.iat[r, i] > 1e-12) for r, row in enumerate(order)]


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


def _passing_changes(pipeline, frame, cutoff):
    """I only show alternatives that pass both the fixed model and the repayment guard."""
    row = frame.iloc[0]
    # Do not generate personal-looking alternatives for amounts/income beyond marginal development support.
    if not (800 <= row.loan_amount_gbp <= 45000 and 6500 <= row.annual_income_gbp <= 171520):
        return []
    candidates = actionable_changes(pipeline, frame, cutoff)
    # An amount found by the score-only search may still reach gross monthly income in principal alone, which the
    # guard declines. I add the largest amount just under that bound, rounded down, and re-score it unchanged.
    capacity = row.annual_income_gbp / 12 * row.loan_term_months
    if np.isfinite(capacity) and capacity > 800:
        amount = np.floor(np.nextafter(min(float(row.loan_amount_gbp), capacity), -np.inf) / 100) * 100
        if amount >= 800:
            candidates.append(dict(input="loan_amount_gbp", value=float(amount)))
    # A nearer term can fail the guard's principal check when a longer one passes, so I try every supported term.
    from src.core.preprocessing import LOAN_TERMS
    for term in sorted(LOAN_TERMS, key=lambda value: (abs(value - row.loan_term_months), value)):
        if term != row.loan_term_months:
            candidates.append(dict(input="loan_term_months", value=term))
    passing = []
    for change in candidates:
        revised = frame.copy()
        revised.at[revised.index[0], change["input"]] = change["value"]
        risk = float(pipeline.predict_proba(revised)[0, 1])
        if application_decision(revised.iloc[0].to_dict(), risk, cutoff)["application_status"] == "Approved":
            # Keep the largest passing amount, and one entry per changed field.
            existing = next((item for item in passing if item["input"] == change["input"]), None)
            if existing is None:
                passing.append({**change, "risk": risk})
            elif change["input"] == "loan_amount_gbp" and change["value"] > existing["value"]:
                existing.update(change, risk=risk)
    return passing


def assess(record, pipeline=None, policy=None, seed_models=None):
    """Score the frozen model, then apply the separately declared application policy.

    SHAP explains the model output; a repayment-guard decline has its own plain reason.
    No live call fits the predictor or reads applicant datasets.
    """
    for name in NUMERIC_COLUMNS:
        if isinstance(record.get(name), (bool, np.bool_)):
            raise ValueError(f"{name} must be a number, not Yes or No.")
    try:
        frame = _prepare_record(record)
    except (OverflowError, TypeError) as error:
        raise ValueError("Application numbers must be finite, supported amounts.") from error
    # Validate arithmetic before attempting any model transformation.
    application_decision(frame.iloc[0].to_dict(), 0.0, 0.5)
    pipeline = load_final_model() if pipeline is None else pipeline
    policy = load_final_policy() if policy is None else policy
    seed_models = load_seed_models() if seed_models is None else seed_models
    cutoff = float(policy["cutoff"])
    preprocessor, model = pipeline.named_steps["preprocessing"], pipeline.named_steps["model"]
    transformed = preprocessor.transform(frame)
    contributions = np.asarray(model.eval_terms(transformed))[0]
    baseline = float(np.ravel(model.intercept_)[0])
    log_odds = baseline + float(contributions.sum())
    if not isclose(log_odds, float(np.ravel(model.decision_function(transformed))[0]), abs_tol=1e-9):
        raise ValueError("The explanation could not reproduce the model's score.")
    probability = float(pipeline.predict_proba(frame)[0, 1])
    # This stable conversion also handles extreme finite log-odds without exp overflow.
    from scipy.special import expit
    if not isclose(probability, float(expit(log_odds)), abs_tol=1e-9):
        raise ValueError("The converted score does not match the model's probability.")
    terms = input_names(pipeline)
    table = pd.DataFrame({"input": terms, "value_used": transformed[0], "contribution": contributions},
                         columns=CONTRIBUTION_COLUMNS)
    shap_result = explain_ebm(frame, pipeline=pipeline)
    if not isclose(shap_result["log_odds"], log_odds, abs_tol=1e-9):
        raise ValueError("The SHAP explanation does not match the selected model's score.")
    shap_table = pd.DataFrame({"input": terms, "value_used": transformed[0], "contribution": shap_result["values"]},
                              columns=CONTRIBUTION_COLUMNS)
    reasons = (shap_table.assign(reason=shap_table["input"].map(reason_group))
               .groupby("reason", sort=False, as_index=False)["contribution"].sum()
               .sort_values("contribution", ascending=False, kind="stable").reset_index(drop=True))
    decision = application_decision(frame.iloc[0].to_dict(), probability, cutoff)
    declined = decision["application_status"] == "Declined"
    model_declined = probability >= cutoff
    prepared = preprocessor.named_steps["features"].transform(frame)
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    filled = []
    if pd.isna(frame.at[0, "savings_balance_gbp"]):
        filled.append(f"You did not give your savings balance, so we used a typical figure for people with a savings "
                      f"account (£{prepared.at[0, 'savings_balance_gbp']:,.0f}). If you tell us the real figure, we can "
                      "check your application again.")
    if pd.isna(frame.at[0, "years_at_current_address"]):
        typical = numeric.named_steps["imputer"].statistics_[list(numeric.feature_names_in_).index("years_at_current_address")]
        prepared.at[0, "years_at_current_address"] = typical
        filled.append(f"You did not tell us how long you have lived at your current address, so we used a typical "
                      f"figure ({typical:g} years). If you tell us the real figure, we can check your application again.")
    for column in BINARY_COLUMNS:
        prepared[column] = frame[column]
    row, words = prepared.iloc[0], _reason_words(prepared.iloc[0])
    # Approval uses protective factors, while a MODEL decline uses adverse factors.
    direction = 1 if model_declined else -1
    ordered = reasons.sort_values("contribution", ascending=direction < 0, kind="stable")
    reference = list(ordered.loc[direction * ordered["contribution"] > 1e-12].head(3)["reason"])
    seed_tops = [top_reasons(grouped_contributions(refit, frame), direction=direction)[0]
                 for refit in seed_models.values()]
    stable = [reason for reason in reference if all(reason in top for top in seed_tops)]
    changes = _passing_changes(pipeline, frame, cutoff) if declined else []
    seed_probabilities = [probability, *[float(refit.predict_proba(frame)[0, 1]) for refit in seed_models.values()]]
    sensitivity = dict(probabilities=seed_probabilities, minimum=min(seed_probabilities), maximum=max(seed_probabilities),
                       decision_agreement=all((value >= cutoff) == model_declined for value in seed_probabilities),
                       model_count=len(seed_probabilities))
    support_warnings = []
    if not 800 <= row.loan_amount_gbp <= 45000:
        support_warnings.append("The requested loan is outside the £800–£45,000 range observed in development data. EBM endpoint bins can plateau; the probability is not validated for this amount.")
    if not 6500 <= row.annual_income_gbp <= 171520:
        support_warnings.append("Declared income is outside the £6,500–£171,520 development range; the probability is not validated for this income.")
    loan = f"£{row.loan_amount_gbp:,.0f} over {int(row.loan_term_months)} months"
    # UK GDPR Article 22C safeguards start with telling the person that a decision was made automatically.
    lines = [f"Your application to borrow {loan} is {'declined' if declined else 'approved'} in this demonstration.",
             "This result was produced automatically by a computer system from the information you entered."]
    guard = decision["repayment_guard"]
    if guard["principal_reaches_income"]:
        lines += ["Repaying the amount borrowed would take all of your income or more.",
                  f"Repaying £{row.loan_amount_gbp:,.0f} over {int(row.loan_term_months)} months would take "
                  f"£{guard['monthly_principal']:,.2f} a month before any interest or fees, and your income before tax "
                  f"is £{guard['gross_monthly_income']:,.2f} a month."]
    outside, unusual = guard["outside_development_range"], guard["unusual_for_employment"]
    if outside or unusual:
        limits, parts = guard["development_range"], []
        if "income_below_range" in outside:
            parts.append(f"your yearly income is below £{limits['income_min']:,.0f}")
        if "income_above_range" in outside:
            parts.append(f"your yearly income is above £{limits['income_max']:,.0f}")
        if "loan_above_range" in outside:
            parts.append(f"the amount you asked to borrow is above £{limits['loan_max']:,.0f}")
        # A combination the model never saw, such as an unemployed applicant with a high income, is treated the same way.
        group = str(guard["employment_status"]).lower()
        if "income_unusual_for_employment" in unusual:
            parts.append(f"no {group} applicant in the data it was built on declared a yearly income like yours "
                         f"(£{row.annual_income_gbp:,.0f})")
        if "loan_unusual_for_employment" in unusual:
            # "That data" only reads well after the income clause has named the data.
            source = "that data" if "income_unusual_for_employment" in unusual else "the data it was built on"
            parts.append(f"no {group} applicant in {source} asked to borrow more than "
                         f"£{guard['employment_range']['loan_max']:,.0f}")
        lines += ["This demonstration cannot assess your application automatically because " + " and ".join(parts) + ". "
                  "It was only built and checked on applications like the ones it learned from. A real lender would pass an "
                  "application like this to a person to assess, rather than decide it automatically."]
    if (not declined) or model_declined:
        lines += ["", "These parts of your application supported the decision:"]
        if stable:
            lines.extend(f"- {words[name]}." for name in stable)
        else:
            lines.append("The decision reflects your application as a whole; no single detail was consistently among the strongest reasons.")
    lines += ["", "If any information you entered is wrong, correct it and calculate again."]
    if declined:
        lines.append("In a real application, you could also ask for a person to review this decision.")
    if changes:
        lines += ["", "Possible changes for another check",
                  "With the other information unchanged, each of these examples would pass both checks in this demonstration:"]
        lines.extend(f"- {_change_words(change, row)}" for change in changes)
        caveat = "This is not a promise of a loan or a recommendation to borrow. These examples exclude interest, fees and tax."
        # I only mention the existing-debt assumption when one of the listed changes is to existing debt.
        if any(change["input"] == "existing_debt_gbp" for change in changes):
            caveat += " Changing existing debt assumes your other figures, including savings, stay the same."
        lines.append(caveat)
    if not declined:
        lines += ["", "This demonstration does not fully check whether you can afford the loan. A real lender would "
                  "also check your income after tax, your regular spending and the cost of interest and fees."]
    lines += ["", "This is a learning demonstration. No loan is offered or application sent."]
    if filled:
        lines += ["", *filled]
    return dict(probability=probability, declined=declined, model_declined=model_declined, cutoff=cutoff,
                baseline=baseline, log_odds=log_odds, contributions=table, reasons=reasons, changes=changes,
                filled=filled, shap=shap_result, shap_contributions=shap_table, shap_reasons=reasons,
                seed_sensitivity=sensitivity, support_warnings=support_warnings, **decision, requires_review=False, review_reasons=[],
                notice="\n".join(lines).rstrip(), draft_decline_notice="", reference_reasons=reference,
                stable_reasons=stable, unstable_reasons=[r for r in reference if r not in stable],
                notice_reasons=stable if (not declined or model_declined) else [])


def technical_summary(result):
    """Explain the frozen probability and the separate binary application policy, in labelled sections an auditor can scan."""
    total = result["contributions"]["contribution"].sum()
    guard = result["repayment_guard"]
    limits, status_limits = guard["development_range"], guard["employment_range"]
    outside = ", ".join(item.replace("_", " ") for item in guard["outside_development_range"] + guard["unusual_for_employment"]) or "none"
    status_text = (f"; for {str(guard['employment_status']).lower()} applicants, income £{status_limits['income_min']:,.0f} "
                   f"to £{status_limits['income_max']:,.0f} and loan up to £{status_limits['loan_max']:,.0f}") if status_limits else ""
    input_range = ("; ".join(result["support_warnings"]) or
                   "Loan amount and income are each within the development ranges, which does not show the combination is typical.")
    return "\n".join([
        "Model: additive Explainable Boosting Machine, repayment-to-income ratio, nine monotone constraints.",
        "",
        "SCORE",
        "- Output scale: log-odds of recorded default within 24 months, converted by the logistic function.",
        f"- Native baseline: {result['baseline']:+.6f} log-odds, the mean fitted development log-odds; "
        "neither mean probability nor an average applicant's prediction.",
        f"- Baseline plus {len(result['contributions'])} contributions ({total:+.6f}) equals "
        f"{result['log_odds']:+.6f} log-odds = {result['probability']:.4%}.",
        f"- Fixed cut-off: {result['cutoff']:.4%}. Model-only decision: {result['model_decision']}.",
        "",
        "EXACT EXPLANATION (LIVE SHAP)",
        f"- Method: {result['shap']['method']}; all {result['shap']['background_rows']:,} transformed development records.",
        f"- SHAP baseline {result['shap']['baseline']:+.6f} plus all 48 effects reconstructs the same score.",
        "- Positive effects raise default log-odds; negative effects lower them.",
        "",
        "REASONS USED IN THE NOTICE",
        f"- Stable signed reasons in every seed version's top three: {', '.join(result['stable_reasons']) or 'none'}.",
        f"- Left out of the notice as unstable: {', '.join(result['unstable_reasons']) or 'none'}.",
        "",
        "REPAYMENT GUARD (SEPARATE FROM THE MODEL)",
        f"- Loan principal £{guard['monthly_principal']:,.2f} a month against £{guard['gross_monthly_income']:,.2f} "
        f"gross monthly income ({'reaches it: decline' if guard['principal_reaches_income'] else 'below it: pass'}).",
        f"- Development range: income £{limits['income_min']:,.0f} to £{limits['income_max']:,.0f} and loan up to "
        f"£{limits['loan_max']:,.0f}{status_text}; outside: {outside}.",
        "- Any failure causes decline, regardless of the model score; a real lender would refer an out-of-range "
        "application to a person, but this demonstration has no review stage.",
        "- On the 4,800 development applications the guard adds no declines. It is not an affordability assessment: "
        "it does not use tax, interest, fees, declared expenses or unreported costs.",
        "",
        "INPUT RANGE",
        f"- {input_range}",
        "",
        "LIMITS",
        "- This explains the predictor, not causes of default.",
        "- Independent masking does not preserve every relationship among ratios and categories.",
        "- SHAP and LIME explain the model, not this separate repayment guard.",
        "",
        f"Application status: {result['application_status']}.",
    ])
