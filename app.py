"""This is my local applicant form for the selected model: decision, exact technical explanation and applicant notice.

The app only loads what training saved: the final EBM, its four seed refits and the cutoff policy. It never fits a
model or reads the data files, so every click scores one application with the same pipeline used in training.
Run from the project root with python app.py, then open http://127.0.0.1:7860.
"""

import gradio as gr
import pandas as pd

from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS, LOAN_TERMS
from src.model.assess_final import CONTRIBUTION_COLUMNS, FINAL_EXAMPLES, assess, technical_summary
from src.model.final_model import load_final_model, load_final_policy, load_seed_models
from src.model.predict_applicant import FIELD_LABELS


# I load the cutoff once at start-up; this refuses to start if the policy belongs to a different model file.
POLICY = load_final_policy()
HELD_OUT = POLICY["held_out"]
BAR_COLUMNS = ["reason", "contribution", "direction"]  # the columns the chart expects


def empty_outputs(decision, technical=""):
    """I blank every output except the decision box, which carries the message."""
    # I remove the plot while clearing, so its axes and colour scale rebuild for the next result.
    return ("", decision, "", technical, None, pd.DataFrame(columns=CONTRIBUTION_COLUMNS))


def check(*values):
    """I score one application and return all six outputs, or a clear message and blank outputs if it is invalid."""
    try:
        if len(values) != len(INPUT_COLUMNS):
            raise ValueError("Please supply all twenty application fields.")
        result = assess(dict(zip(INPUT_COLUMNS, values)), pipeline=load_final_model(),
                        policy=POLICY, seed_models=load_seed_models())
    except (ValueError, TypeError) as exc:
        # Validation errors name the field, e.g. annual_income_gbp; swap in the label shown on the form.
        message = str(exc)
        for name, label in FIELD_LABELS.items():
            message = message.replace(name, label)
        return empty_outputs(f"Please check the application\n{message}", message)
    # A missing model file gets a fix-it message rather than a crash.
    except (FileNotFoundError, OSError):
        return empty_outputs("Saved model unavailable",
                             "Run python -m src.model.train_final_model, then restart the local app.")
    decision = (f"Declined: estimated risk is at or above the {result['cutoff']:.2%} cutoff"
                if result["declined"] else f"Approved: estimated risk is below the {result['cutoff']:.2%} cutoff")
    # The chart shows the ten reason groups with the largest effect either way, coloured by direction.
    bars = result["reasons"].copy()
    bars = bars.loc[bars["contribution"].abs().sort_values(ascending=False, kind="stable").head(10).index]
    bars["direction"] = bars["contribution"].map(lambda value: "Raises risk" if value >= 0 else "Lowers risk")
    # The risk and decision are for staff; the applicant notice deliberately contains no numbers.
    return (f"{result['probability']:.2%}", decision, result["notice"], technical_summary(result),
            bars[BAR_COLUMNS], result["contributions"])


def clear_result():
    """I clear the outputs whenever a field changes, so a result is never shown beside a different application."""
    return empty_outputs("Application changed. Calculate the updated result.")


def load_example(name):
    """I fill the form with a fictional example and score it in one step."""
    record = FINAL_EXAMPLES[name]
    values = [record[column] for column in INPUT_COLUMNS]
    return (*values, *check(*values))


# The page layout. Analytics are off so nothing about the session is sent anywhere.
with gr.Blocks(title="CreditSense prototype", analytics_enabled=False) as demo:
    gr.Markdown(
        "# CreditSense\n"
        "Score a fictional loan application with the selected model: an additive Explainable Boosting Machine with a "
        "loan affordability ratio and monotone constraints. This learning prototype uses synthetic data. "
        f"Held-out development results at the {POLICY['cutoff']:.2%} cutoff: {HELD_OUT['tp']} of {HELD_OUT['defaults']:,} "
        f"defaults caught, {HELD_OUT['fp']} of {HELD_OUT['non_defaults']:,} non-defaulters wrongly declined. "
        "These are development results, not final-test estimates."
    )
    # One control per input, grouped as an applicant would think about them; the form opens on the declined example.
    controls = {}
    starting = FINAL_EXAMPLES["Declined example"]
    with gr.Row():
        with gr.Column():
            gr.Markdown("## Income and finances")
            for field in ["annual_income_gbp", "monthly_expenses_gbp", "existing_debt_gbp",
                          "num_existing_credit_lines", "savings_balance_gbp"]:
                controls[field] = gr.Number(value=starting[field], label=FIELD_LABELS[field])
            controls["has_savings_account"] = gr.Dropdown(
                choices=["Yes", "No"], value=starting["has_savings_account"], label=FIELD_LABELS["has_savings_account"])
        with gr.Column():
            gr.Markdown("## Loan and repayment record")
            controls["loan_amount_gbp"] = gr.Number(value=starting["loan_amount_gbp"], label=FIELD_LABELS["loan_amount_gbp"])
            controls["loan_term_months"] = gr.Dropdown(
                choices=list(LOAN_TERMS), value=starting["loan_term_months"], label=FIELD_LABELS["loan_term_months"])
            controls["num_late_payments_24m"] = gr.Number(
                value=starting["num_late_payments_24m"], label=FIELD_LABELS["num_late_payments_24m"])
            for field in ["credit_history", "checking_account_status", "loan_purpose"]:
                controls[field] = gr.Dropdown(choices=CATEGORIES[field], value=starting[field], label=FIELD_LABELS[field])
            for field in ["has_guarantor", "previous_application_declined"]:
                controls[field] = gr.Dropdown(choices=["Yes", "No"], value=starting[field], label=FIELD_LABELS[field])
    with gr.Row():
        with gr.Column():
            gr.Markdown("## Employment and household")
            controls["employment_status"] = gr.Dropdown(
                choices=CATEGORIES["employment_status"], value=starting["employment_status"],
                label=FIELD_LABELS["employment_status"])
            for field in ["months_in_current_job", "num_dependents", "years_at_current_address"]:
                controls[field] = gr.Number(value=starting[field], label=FIELD_LABELS[field])
        with gr.Column():
            gr.Markdown("## Application details")
            for field in ["region", "application_channel"]:
                controls[field] = gr.Dropdown(choices=CATEGORIES[field], value=starting[field], label=FIELD_LABELS[field])
            gr.Markdown(
                "Leave savings balance or time at the current address blank when unknown; the notice says which typical "
                "value was used. A person without a savings account needs a recorded zero savings balance. An unemployed "
                "applicant needs zero months in the current job."
            )
    # I put the controls in the model's input order, so values line up with INPUT_COLUMNS in check().
    inputs = [controls[name] for name in INPUT_COLUMNS]
    submit = gr.Button("Calculate decision and explanations", variant="primary")
    with gr.Row():
        risk = gr.Textbox(label="Estimated risk of default within two years (staff view)", interactive=False)
        decision = gr.Textbox(label="Decision (staff view)", interactive=False, lines=2)
    notice = gr.Textbox(label="Applicant notice", interactive=False, lines=18)
    gr.Markdown("## Technical explanation")
    technical = gr.Textbox(label="Baseline, scale, total and stability", interactive=False, lines=12)
    chart = gr.BarPlot(
        x="contribution", y="reason", color="direction",
        color_map={"Raises risk": "#b74535", "Lowers risk": "#247e79"},
        x_title="Contribution (log-odds)", y_title="Part of the application",
        color_title="Effect on risk", colors_in_legend=["Raises risk", "Lowers risk"],
        label="Largest contributions, grouped", height=400, tooltip="all",
    )
    with gr.Accordion("All input contributions", open=False):
        table = gr.Dataframe(headers=CONTRIBUTION_COLUMNS, datatype=["str", "number", "number"],
                             label="Each transformed input, the value used and its contribution in log-odds",
                             interactive=False, wrap=True)
    outputs = [risk, decision, notice, technical, chart, table]
    # Editing any field clears the result. The shared queue ("application") runs clearing, scoring and loading
    # an example one at a time, so a slow calculation can never overwrite a newer clear.
    gr.on(triggers=[control.input for control in inputs], fn=clear_result, inputs=[], outputs=outputs,
          concurrency_limit=1, concurrency_id="application", api_visibility="private")
    submit.click(check, inputs=inputs, outputs=outputs, api_name="assess_applicant",
                 concurrency_limit=1, concurrency_id="application")
    with gr.Row():
        example_choice = gr.Dropdown(choices=list(FINAL_EXAMPLES), value="Declined example", label="Fictional example")
        example_button = gr.Button("Load example and calculate")
    example_button.click(load_example, inputs=[example_choice], outputs=[*inputs, *outputs],
                         concurrency_limit=1, concurrency_id="application", api_visibility="private")


if __name__ == "__main__":
    # Local only: bound to this computer, no public share link.
    demo.launch(server_name="127.0.0.1", share=False, run_history=False)
