"""Local applicant form with a saved logistic prediction and score explanation."""

import gradio as gr
import pandas as pd

from src.predict_applicant import (
    CONTRIBUTION_COLUMNS, FIELD_LABELS, FICTIONAL_APPLICANTS, assess_applicant,
)
from src.preprocessing import CATEGORIES, INPUT_COLUMNS, LOAN_TERMS


def check(*values):
    """Return this application's outputs, clearing any previous result on error."""
    try:
        if len(values) != len(INPUT_COLUMNS):
            raise ValueError("Please supply all twenty application fields.")
        result = assess_applicant(dict(zip(INPUT_COLUMNS, values)))
    except (ValueError, TypeError) as exc:
        message = str(exc)
        for name, label in FIELD_LABELS.items():
            message = message.replace(name, label)
        return (
            "", f"Please check the application\n{message}", message,
            pd.DataFrame(columns=CONTRIBUTION_COLUMNS), "",
        )
    except (FileNotFoundError, OSError):
        return (
            "", "Saved model unavailable",
            "Check that models/logistic_baseline.joblib is present and restart the local app.",
            pd.DataFrame(columns=CONTRIBUTION_COLUMNS), "",
        )

    decision = "Flagged at the provisional cutoff" if result["flagged"] else "Below the provisional cutoff"
    technical = (
        f"The saved unweighted logistic model estimates default within two years. "
        f"The provisional cutoff is {result['cutoff']:.0%}.\n\n"
        f"Intercept {result['intercept']:+.8f}. "
        f"Sum of feature contributions {result['contributions']['contribution'].sum():+.8f}. "
        f"Total log-odds {result['log_odds']:+.8f}. "
        f"Converting the total log-odds to a probability gives {result['probability']:.6%}.\n\n"
        "Each table row is a transformed value multiplied by its fitted coefficient. "
        "Positive contributions raise log-odds and negative contributions lower them. "
        "Numeric values are measured relative to the fitted means after scaling. "
        "Categories use the documented reference levels. Related repayment-history terms "
        "and the debt and expense ratios are grouped when selecting notice reasons."
    )
    if result["imputation_notes"]:
        technical += "\n\n" + "\n\n".join(result["imputation_notes"])
    if result["flagged"]:
        selected_reasons = result["reasons"].loc[result["reasons"]["contribution"] > 1e-12].head(3)
        technical += "\n\nNotice reason totals in log-odds\n" + "\n".join(
            f"{row.reason} {row.contribution:+.8f}" for row in selected_reasons.itertuples(index=False)
        )
    return (
        f"{result['probability']:.2%}", decision, technical,
        result["contributions"], result["notice"],
    )


def clear_result():
    """Keep a result attached to the application that was actually scored."""
    return (
        "", "Application changed. Calculate the updated result.", "",
        pd.DataFrame(columns=CONTRIBUTION_COLUMNS), "",
    )


def load_example(name):
    record = FICTIONAL_APPLICANTS[name]
    values = [record[column] for column in INPUT_COLUMNS]
    return (*values, *check(*values))


with gr.Blocks(title="CreditSense prototype", analytics_enabled=False) as demo:
    gr.Markdown(
        "# CreditSense\n"
        "Explore a fictional loan application using the saved logistic model. "
        "The model and 50% cutoff are provisional. This learning prototype uses synthetic "
        "development data and illustrates how a risk flag could lead to a decline."
    )
    controls = {}
    starting = FICTIONAL_APPLICANTS["Flagged example"]
    with gr.Row():
        with gr.Column():
            gr.Markdown("## Income and finances")
            for field in ["annual_income_gbp", "monthly_expenses_gbp", "existing_debt_gbp",
                          "num_existing_credit_lines", "savings_balance_gbp"]:
                controls[field] = gr.Number(value=starting[field], label=FIELD_LABELS[field])
            controls["has_savings_account"] = gr.Dropdown(
                choices=["Yes", "No"], value=starting["has_savings_account"], label=FIELD_LABELS["has_savings_account"],
            )
        with gr.Column():
            gr.Markdown("## Loan and repayment record")
            controls["loan_amount_gbp"] = gr.Number(
                value=starting["loan_amount_gbp"], label=FIELD_LABELS["loan_amount_gbp"],
            )
            controls["loan_term_months"] = gr.Dropdown(
                choices=list(LOAN_TERMS), value=starting["loan_term_months"], label=FIELD_LABELS["loan_term_months"],
            )
            controls["num_late_payments_24m"] = gr.Number(
                value=starting["num_late_payments_24m"], label=FIELD_LABELS["num_late_payments_24m"],
            )
            for field in ["credit_history", "checking_account_status", "loan_purpose"]:
                controls[field] = gr.Dropdown(choices=CATEGORIES[field], value=starting[field], label=FIELD_LABELS[field])
            for field in ["has_guarantor", "previous_application_declined"]:
                controls[field] = gr.Dropdown(choices=["Yes", "No"], value=starting[field], label=FIELD_LABELS[field])
    with gr.Row():
        with gr.Column():
            gr.Markdown("## Employment and household")
            controls["employment_status"] = gr.Dropdown(
                choices=CATEGORIES["employment_status"], value=starting["employment_status"], label=FIELD_LABELS["employment_status"],
            )
            for field in ["months_in_current_job", "num_dependents", "years_at_current_address"]:
                controls[field] = gr.Number(value=starting[field], label=FIELD_LABELS[field])
        with gr.Column():
            gr.Markdown("## Application details")
            for field in ["region", "application_channel"]:
                controls[field] = gr.Dropdown(choices=CATEGORIES[field], value=starting[field], label=FIELD_LABELS[field])
            gr.Markdown(
                "Leave savings balance or time at the current address blank when unknown. "
                "The saved model supplies a typical development value and reports it below. "
                "A person without a savings account needs a recorded zero savings balance. "
                "An unemployed applicant needs zero months in the current job."
            )
    inputs = [controls[name] for name in INPUT_COLUMNS]
    submit = gr.Button("Calculate risk and explanation", variant="primary")
    with gr.Row():
        risk = gr.Textbox(label="Estimated default risk within two years", interactive=False)
        flag = gr.Textbox(label="Prototype result", interactive=False, lines=3)
    notice = gr.Textbox(label="Applicant message", interactive=False, lines=7)
    with gr.Accordion("Technical explanation", open=False):
        technical = gr.Textbox(label="Score calculation and substituted values", interactive=False, lines=9)
        contribution_table = gr.Dataframe(
            headers=CONTRIBUTION_COLUMNS, datatype=["str", "number", "number", "number"],
            label="All model contributions in log-odds", interactive=False, wrap=True,
        )
    outputs = [risk, flag, technical, contribution_table, notice]
    gr.on(
        triggers=[control.input for control in inputs],
        fn=clear_result,
        inputs=[], outputs=outputs, concurrency_limit=1,
        concurrency_id="application", api_visibility="private",
    )
    submit.click(
        check, inputs=inputs, outputs=outputs, api_name="assess_applicant",
        concurrency_limit=1, concurrency_id="application",
    )
    with gr.Row():
        example_choice = gr.Dropdown(
            choices=list(FICTIONAL_APPLICANTS), value="Flagged example", label="Fictional example",
        )
        example_button = gr.Button("Load example and calculate")
    example_button.click(
        load_example, inputs=example_choice, outputs=[*inputs, *outputs],
        concurrency_limit=1, concurrency_id="application", api_visibility="private",
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, run_history=False)
