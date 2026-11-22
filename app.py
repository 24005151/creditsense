"""Local applicant form with a saved logistic prediction and score explanation."""

from functools import lru_cache

import gradio as gr
import pandas as pd

from src.model.app_policy import load_app_policy
from src.explain.explain_shap import SHAP_COLUMNS, load_reference
from src.model.predict_applicant import (
    CONTRIBUTION_COLUMNS, FIELD_LABELS, FICTIONAL_APPLICANTS, assess_applicant, load_pipeline,
)
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS, LOAN_TERMS


POLICY = load_app_policy()
CANDIDATE_POLICY = f"Fewer false flags: {POLICY['cutoff']:.2%} (provisional)"
REFERENCE_POLICY = f"Earlier reference: {POLICY['reference_cutoff']:.2%}"
CUTOFF_CHOICES = {
    CANDIDATE_POLICY: POLICY["cutoff"], REFERENCE_POLICY: POLICY["reference_cutoff"],
}
BAR_COLUMNS = ["reason", "shap_value", "direction"]


@lru_cache(maxsize=1)
def load_app_reference():
    return load_reference(load_pipeline())


def empty_outputs(decision, technical=""):
    return (
        "", decision, technical, pd.DataFrame(columns=CONTRIBUTION_COLUMNS), "", "",
        pd.DataFrame(columns=SHAP_COLUMNS), pd.DataFrame(columns=BAR_COLUMNS),
    )


def check(*values):
    """Return this application's outputs, clearing any previous result on error."""
    try:
        if len(values) == len(INPUT_COLUMNS) + 1:
            values, policy_name = values[:-1], values[-1]
        else:
            policy_name = CANDIDATE_POLICY
        if len(values) != len(INPUT_COLUMNS):
            raise ValueError("Please supply all twenty application fields.")
        if policy_name not in CUTOFF_CHOICES:
            raise ValueError("Please choose one of the two documented risk cutoffs.")
        result = assess_applicant(
            dict(zip(INPUT_COLUMNS, values)), cutoff=CUTOFF_CHOICES[policy_name],
            pipeline=load_pipeline(), shap_reference=load_app_reference(),
        )
    except (ValueError, TypeError) as exc:
        message = str(exc)
        for name, label in FIELD_LABELS.items():
            message = message.replace(name, label)
        return empty_outputs(f"Please check the application\n{message}", message)
    except (FileNotFoundError, OSError):
        return empty_outputs(
            "Saved model or explanation unavailable",
            "Check the saved model and SHAP reference files, then restart the local app.",
        )

    decision = "Flagged at the provisional cutoff" if result["flagged"] else "Below the provisional cutoff"
    technical = (
        f"The saved unweighted logistic model estimates default within two years. "
        f"The provisional cutoff is {result['cutoff']:.2%} (exact probability {result['cutoff']:.10f}).\n\n"
        f"Intercept {result['intercept']:+.8f}. "
        f"Sum of feature contributions {result['contributions']['contribution'].sum():+.8f}. "
        f"Total log-odds {result['log_odds']:+.8f}. "
        f"Converting the total log-odds to a probability gives {result['probability']:.6%}.\n\n"
        "Each table row is a transformed value multiplied by its fitted coefficient. "
        "Positive contributions raise log-odds and negative contributions lower them. "
        "Numeric values are measured relative to the fitted means after scaling. "
        "Categories use the documented reference levels. Related repayment-history terms "
        "and the debt and expense ratios are grouped in both explanations. "
        "These coefficient terms are distinct from the SHAP values shown above. "
        "The applicant message selects its reasons using grouped SHAP values. "
        "Its suggested changes re-score the application through the saved model with one "
        "actionable input changed at a time and everything else held fixed."
    )
    if result["imputation_notes"]:
        technical += "\n\n" + "\n\n".join(result["imputation_notes"])
    if result["flagged"]:
        selected_reasons = result["notice_reasons"].loc[result["notice_reasons"]["contribution"] > 1e-12].head(3)
        technical += "\n\nNotice SHAP reason totals in log-odds\n" + "\n".join(
            f"{row.reason} {row.contribution:+.8f}" for row in selected_reasons.itertuples(index=False)
        )
    explanation = result["shap"]
    shap_summary = (
        "SHAP compares this application with a fixed development-data reference. "
        "Positive values raise the model score relative to that reference; negative values lower it.\n\n"
        f"Reference log-odds {explanation['base_value']:+.8f} + "
        f"SHAP total {explanation['values']['shap_value'].sum():+.8f} = "
        f"application log-odds {result['log_odds']:+.8f}, giving risk {result['probability']:.6%}.\n\n"
        "The chart shows the ten largest grouped effects by absolute size. The full table below "
        "contains every transformed feature. Values are log-odds, not percentage-point changes. "
        "The reference is the mean of the 4,800 transformed development applications. "
        "This independent-feature explanation does not preserve correlations between inputs, "
        "including income and its ratios. Grouped effects describe the fitted model; they do not establish causes."
    )
    bars = explanation["reasons"].copy()
    bars = bars.loc[bars["shap_value"].abs().sort_values(ascending=False, kind="stable").head(10).index]
    bars["direction"] = bars["shap_value"].map(lambda value: "Raises score" if value >= 0 else "Lowers score")
    return (
        f"{result['probability']:.2%}", decision, technical,
        result["contributions"], result["notice"], shap_summary, explanation["values"], bars[BAR_COLUMNS],
    )


def clear_result():
    """Keep a result attached to the application that was actually scored."""
    return empty_outputs("Application or cutoff changed. Calculate the updated result.")


def load_example(name, policy_name=CANDIDATE_POLICY):
    record = FICTIONAL_APPLICANTS[name]
    values = [record[column] for column in INPUT_COLUMNS]
    return (*values, *check(*values, policy_name))


with gr.Blocks(title="CreditSense prototype", analytics_enabled=False) as demo:
    gr.Markdown(
        "# CreditSense\n"
        "Explore a fictional loan application using the saved logistic model. "
        "The model and cutoff are provisional. This learning prototype uses synthetic "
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
    cutoff_choice = gr.Dropdown(
        choices=list(CUTOFF_CHOICES), value=CANDIDATE_POLICY, label="Provisional risk cutoff",
    )
    gr.Markdown(
        "Across the 4,800 held-out development predictions, the 55.75% candidate gives "
        "178 false flags and misses 750 defaults. The earlier 50% reference gives 246 false flags "
        "and misses 662 defaults. That is 68 fewer false flags and 88 more missed defaults. "
        "The candidate was chosen on these predictions; these are development results, "
        "not final-test estimates or a guarantee for new applicants."
    )
    submit = gr.Button("Calculate risk and explanation", variant="primary")
    with gr.Row():
        risk = gr.Textbox(label="Estimated default risk within two years", interactive=False)
        flag = gr.Textbox(label="Prototype result", interactive=False, lines=3)
    notice = gr.Textbox(label="Applicant message", interactive=False, lines=16)
    gr.Markdown("## SHAP explanation")
    shap_summary = gr.Textbox(label="How this application compares with the reference", interactive=False, lines=8)
    shap_chart = gr.BarPlot(
        x="shap_value", y="reason", color="direction",
        color_map={"Raises score": "#b74535", "Lowers score": "#247e79"},
        x_title="Grouped SHAP value (log-odds)", y_title="Application factor",
        color_title="Effect on score", colors_in_legend=["Raises score", "Lowers score"],
        label="Largest SHAP effects", height=400, tooltip="all",
    )
    with gr.Accordion("All 47 SHAP values", open=False):
        shap_table = gr.Dataframe(
            headers=SHAP_COLUMNS, datatype=["str", "number", "number", "number"],
            label="SHAP values relative to the fixed development reference", interactive=False, wrap=True,
        )
    with gr.Accordion("Technical explanation", open=False):
        technical = gr.Textbox(label="Score calculation and substituted values", interactive=False, lines=9)
        contribution_table = gr.Dataframe(
            headers=CONTRIBUTION_COLUMNS, datatype=["str", "number", "number", "number"],
            label="All model contributions in log-odds", interactive=False, wrap=True,
        )
    outputs = [risk, flag, technical, contribution_table, notice, shap_summary, shap_table, shap_chart]
    gr.on(
        triggers=[control.input for control in [*inputs, cutoff_choice]],
        fn=clear_result,
        inputs=[], outputs=outputs, concurrency_limit=1,
        concurrency_id="application", api_visibility="private",
    )
    submit.click(
        check, inputs=[*inputs, cutoff_choice], outputs=outputs, api_name="assess_applicant",
        concurrency_limit=1, concurrency_id="application",
    )
    with gr.Row():
        example_choice = gr.Dropdown(
            choices=list(FICTIONAL_APPLICANTS), value="Flagged example", label="Fictional example",
        )
        example_button = gr.Button("Load example and calculate")
    example_button.click(
        load_example, inputs=[example_choice, cutoff_choice], outputs=[*inputs, *outputs],
        concurrency_limit=1, concurrency_id="application", api_visibility="private",
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, run_history=False)
