"""I score one application and explain the saved logistic model's calculation.

This was the app's scorer until 23 November and is kept as comparison evidence. The final model still uses three
things from here: FIELD_LABELS (the form labels), FICTIONAL_APPLICANTS (the starting examples) and _prepare_record.
"""

from functools import lru_cache
from math import isclose

import joblib
import numpy as np
import pandas as pd

from src.core.config import MODELS_DIR
from src.explain.what_if import actionable_changes
from src.core.preprocessing import (
    BINARY_COLUMNS, CATEGORIES, NUMERIC_COLUMNS, select_model_inputs,
)


DEFAULT_CUTOFF = 0.5
MODEL_PATH = MODELS_DIR / "logistic_baseline.joblib"
FIELD_LABELS = {
    "num_dependents": "Number of dependants",
    "months_in_current_job": "Months in current job",
    "annual_income_gbp": "Annual income (£)",
    "monthly_expenses_gbp": "Monthly expenses (£)",
    "years_at_current_address": "Years at current address",
    "existing_debt_gbp": "Existing debt (£)",
    "num_existing_credit_lines": "Number of existing credit lines",
    "num_late_payments_24m": "Late payments in the last two years",
    "savings_balance_gbp": "Savings balance (£)",
    "loan_amount_gbp": "Requested loan amount (£)",
    "loan_term_months": "Loan term in months",
    "has_savings_account": "Savings account",
    "has_guarantor": "Guarantor",
    "previous_application_declined": "Previous application declined",
    "region": "Region",
    "employment_status": "Employment status",
    "credit_history": "Credit history",
    "checking_account_status": "Current account status",
    "loan_purpose": "Loan purpose",
    "application_channel": "Application channel",
}
WHOLE_NUMBER_COLUMNS = [
    "num_dependents", "months_in_current_job", "num_existing_credit_lines",
    "num_late_payments_24m", "loan_term_months",
]
# The largest figure the form accepts for each number. Every limit is at least twice the largest development value,
# so they only stop absurd entries, such as a loan of £10^308: the guard would decline it anyway, but the notice
# could not print the amount sensibly and LIME's self-check could fail.
FORM_LIMITS = {
    "annual_income_gbp": 10_000_000, "monthly_expenses_gbp": 1_000_000, "existing_debt_gbp": 10_000_000,
    "savings_balance_gbp": 10_000_000, "loan_amount_gbp": 10_000_000, "num_dependents": 20,
    "months_in_current_job": 720, "years_at_current_address": 100, "num_existing_credit_lines": 100,
    "num_late_payments_24m": 100,
}
CONTRIBUTION_COLUMNS = ["feature", "transformed_value", "coefficient", "contribution"]
FICTIONAL_APPLICANTS = {
    "Flagged example": {
        "num_dependents": 1, "months_in_current_job": 14, "annual_income_gbp": 36000,
        "monthly_expenses_gbp": 2000, "years_at_current_address": 3,
        "existing_debt_gbp": 19000, "num_existing_credit_lines": 3,
        "num_late_payments_24m": 3, "savings_balance_gbp": 600,
        "loan_amount_gbp": 13000, "loan_term_months": 48,
        "has_savings_account": "Yes", "has_guarantor": "No",
        "previous_application_declined": "Yes", "region": "London",
        "employment_status": "Fixed-term", "credit_history": "Past delays",
        "checking_account_status": "Overdrawn", "loan_purpose": "Debt consolidation",
        "application_channel": "Online",
    },
}
FICTIONAL_APPLICANTS["Lower-score example"] = {
    **FICTIONAL_APPLICANTS["Flagged example"], "existing_debt_gbp": 5000,
}


@lru_cache(maxsize=1)
def load_pipeline():
    """I load the existing local artifact without fitting or reading applicant data."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "The saved logistic model is missing. Run python -m src.model.train_baseline "
            "from the project folder before starting the app."
        )
    return joblib.load(MODEL_PATH)


def _prepare_record(record):
    """I turn one form submission into a one-row table, with numbers checked and whole-number fields enforced.

    Fuller checks against the data dictionary happen in the pipeline itself (src/core/preprocessing.py).
    """
    frame = select_model_inputs(pd.DataFrame([record]))
    for column in NUMERIC_COLUMNS:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{FIELD_LABELS[column]} must be a number.") from exc
    for column in WHOLE_NUMBER_COLUMNS:
        value = frame.at[0, column]
        if np.isfinite(value) and value != int(value):
            raise ValueError(f"{FIELD_LABELS[column]} must be a whole number.")
    for column, limit in FORM_LIMITS.items():
        value = frame.at[0, column]
        if np.isfinite(value) and value > limit:
            shown = f"£{limit:,}" if column.endswith("_gbp") else f"{limit:,}"
            raise ValueError(f"{FIELD_LABELS[column]} must be no more than {shown}; larger figures are not supported.")
    return frame


def _group_name(feature):
    # Each term belongs to one group, including ratios and related repayment inputs.
    """I map a transformed logistic input to its reason group for the earlier notice."""
    column = feature.split("__", 1)[1]
    if column in {"existing_debt_gbp", "debt_to_annual_income"}:
        return "Debt compared with income"
    if column in {"monthly_expenses_gbp", "expenses_to_monthly_income"}:
        return "Expenses compared with income"
    if column == "num_late_payments_24m" or column.startswith("credit_history_"):
        return "Repayment history"
    if feature.startswith("categorical__"):
        column = next(name for name in CATEGORIES if column.startswith(name + "_"))
    return FIELD_LABELS[column]


def _reason_descriptions(row):
    """This gives me wording for each reason in the earlier logistic notice, using the applicant's own figures."""
    debt_ratio = row.existing_debt_gbp / row.annual_income_gbp
    expenses_ratio = row.monthly_expenses_gbp / (row.annual_income_gbp / 12)
    return {
        "Debt compared with income": (
            f"Your existing debt is £{row.existing_debt_gbp:,.0f}, about {debt_ratio:.0%} "
            f"of your annual income of £{row.annual_income_gbp:,.0f}."
        ),
        "Expenses compared with income": (
            f"Your monthly expenses are £{row.monthly_expenses_gbp:,.0f}, about "
            f"{expenses_ratio:.0%} of your monthly income before tax."
        ),
        "Repayment history": (
            f"Your recorded credit history is {row.credit_history.lower()}, with "
            f"{int(row.num_late_payments_24m)} late payments in the last two years."
        ),
        "Number of dependants": f"Your application records {int(row.num_dependents)} dependants.",
        "Months in current job": f"Your application records {int(row.months_in_current_job)} months in your current job.",
        "Annual income (£)": f"Your annual income before tax is £{row.annual_income_gbp:,.0f}.",
        "Years at current address": f"Your recorded time at your current address is {row.years_at_current_address:g} years.",
        "Number of existing credit lines": f"Your application records {int(row.num_existing_credit_lines)} existing credit lines.",
        "Savings balance (£)": f"The savings balance used for this estimate is £{row.savings_balance_gbp:,.0f}.",
        "Requested loan amount (£)": f"You requested a loan of £{row.loan_amount_gbp:,.0f}.",
        "Loan term in months": f"The requested loan term is {int(row.loan_term_months)} months.",
        "Savings account": f"The savings-account entry in your application is {row.has_savings_account}.",
        "Guarantor": f"The guarantor entry in your application is {row.has_guarantor}.",
        "Previous application declined": f"The previous-decline entry in your application is {row.previous_application_declined}.",
        "Region": f"Your application records your region as {row.region}.",
        "Employment status": f"Your recorded employment status is {row.employment_status.lower()}.",
        "Current account status": f"Your recorded current-account status is {row.checking_account_status.lower()}.",
        "Loan purpose": f"The recorded purpose of the loan is {row.loan_purpose.lower()}.",
        "Application channel": f"Your application channel is {row.application_channel.lower()}.",
    }


def assess_applicant(record, cutoff=DEFAULT_CUTOFF, pipeline=None, shap_reference=None):
    """This gives me the prediction, exact score terms and a draft applicant notice."""
    try:
        cutoff = float(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("The risk cutoff must be between zero and one.") from exc
    if not np.isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError("The risk cutoff must be between zero and one.")
    frame = _prepare_record(record)
    pipeline = load_pipeline() if pipeline is None else pipeline
    preprocessor = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("The saved model must use class 1 for default within two years.")
    # The saved pipeline applies the same validation, imputation and scaling as training.
    transformed = preprocessor.transform(frame)[0]
    coefficients = model.coef_[0]
    contributions = pd.DataFrame({
        "feature": preprocessor.get_feature_names_out(),
        "transformed_value": transformed,
        "coefficient": coefficients,
        "contribution": transformed * coefficients,
    }, columns=CONTRIBUTION_COLUMNS)
    intercept = float(model.intercept_[0])
    log_odds = float(intercept + contributions["contribution"].sum())
    probability = float(pipeline.predict_proba(frame)[0, 1])
    if not isclose(log_odds, float(pipeline.decision_function(frame)[0]), abs_tol=1e-10):
        raise ValueError("The explanation could not reproduce the saved model's score.")
    reasons = contributions.assign(reason=contributions["feature"].map(_group_name))
    reasons = reasons.groupby("reason", sort=False, as_index=False)["contribution"].sum()
    reasons = reasons.sort_values("contribution", ascending=False, kind="stable").reset_index(drop=True)

    # The exact coefficient calculation and SHAP have different reference points.
    shap_explanation = None
    notice_reasons = reasons
    if shap_reference is not None:
        from src.explain.explain_shap import explain_application

        shap_explanation = explain_application(pipeline, frame, shap_reference)
        shap_reasons = shap_explanation["values"].assign(
            reason=shap_explanation["values"]["feature"].map(_group_name),
        ).groupby("reason", sort=False, as_index=False)["shap_value"].sum()
        shap_reasons = shap_reasons.sort_values(
            "shap_value", ascending=False, kind="stable",
        ).reset_index(drop=True)
        shap_explanation["reasons"] = shap_reasons
        notice_reasons = shap_reasons.rename(columns={"shap_value": "contribution"})

    # I show the values actually substituted by the fitted pipeline for this application.
    prepared = preprocessor.named_steps["features"].transform(frame)
    address_imputer = preprocessor.named_steps["columns"].named_transformers_["numeric"].named_steps["imputer"]
    address_index = NUMERIC_COLUMNS.index("years_at_current_address")
    imputation_notes = []
    if pd.isna(frame.at[0, "savings_balance_gbp"]):
        imputation_notes.append(
            f"Your savings balance was missing. The prototype used £{prepared.at[0, 'savings_balance_gbp']:,.2f}, "
            "the median observed balance among account holders in the development data."
        )
    if pd.isna(frame.at[0, "years_at_current_address"]):
        prepared.at[0, "years_at_current_address"] = address_imputer.statistics_[address_index]
        imputation_notes.append(
            f"Your time at your current address was missing. The prototype used {prepared.at[0, 'years_at_current_address']:g} "
            "years, the median in the development data."
        )
    # I restore the applicant's binary wording after the pipeline's 0/1 conversion.
    for column in BINARY_COLUMNS:
        prepared[column] = frame[column]
    descriptions = _reason_descriptions(prepared.iloc[0])
    flagged = probability >= cutoff
    changes = []
    if flagged:
        notice_lines = [
            f"In this prototype, we would decline this application because its estimated risk of "
            f"default within two years is {probability:.2%}, at or above the provisional {cutoff:.2%} cutoff.",
        ]
        positive = notice_reasons.loc[notice_reasons["contribution"] > 1e-12].head(3)
        if not positive.empty:
            comparison = " compared with the development reference" if shap_explanation is not None else ""
            notice_lines.extend(["", f"These entries in your application raised the model score the most{comparison}."])
        else:
            notice_lines.extend(["", "The estimate comes from the model's starting score and the combined application entries."])
        notice_lines.extend(f"- {descriptions[name]}" for name in positive["reason"])
        if imputation_notes:
            notice_lines.extend(["", *imputation_notes])
        # I re-score with one actionable input changed at a time, so each suggestion is checked.
        changes = actionable_changes(pipeline, frame, cutoff)
        notice_lines.extend(["", "What could change this result"])
        if changes:
            notice_lines.append(
                "Using this model's calculation, any one of these changes on its own would bring the "
                "estimated risk below the cutoff, with the rest of the application unchanged:"
            )
            notice_lines.extend(f"- {change['text']}" for change in changes)
            notice_lines.append(
                "This describes the model's calculation. It is not a promise that a new application would be approved."
            )
        else:
            notice_lines.append(
                "No single change to the requested amount, loan term, existing debt or guarantor would "
                "bring the estimated risk below the cutoff on its own."
            )
        notice_lines.extend([
            "", "You can ask for a member of staff to review this decision. You can also tell us if "
            "any information in your application is wrong.",
        ])
    else:
        notice_lines = [
            f"The estimated risk of default within two years is {probability:.2%}, below the "
            f"provisional {cutoff:.2%} cutoff. This application passes the prototype's risk cutoff."
        ]
        notice_lines.extend(["", *imputation_notes])
    return {
        "probability": probability, "flagged": flagged, "cutoff": float(cutoff),
        "log_odds": log_odds, "intercept": intercept,
        "contributions": contributions, "reasons": reasons,
        "shap": shap_explanation, "notice_reasons": notice_reasons, "changes": changes,
        "notice": "\n".join(notice_lines).rstrip(), "imputation_notes": imputation_notes,
    }
