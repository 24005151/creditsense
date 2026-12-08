"""Local customer demonstration with binary decisions and optional technical evidence.

The frozen model predicts default risk. A separate narrow repayment guard can veto approval when
the loan principal alone reaches gross income or the request is outside the development range.
SHAP and LIME explain the predictor, not the guard. Run python app.py.
"""
from functools import lru_cache
import json
import tempfile

import gradio as gr
import pandas as pd

from src.core.config import ROOT
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS, LOAN_TERMS
from src.explain.ui_charts import lime_bars, native_bars, seed_sensitivity_plot, shap_bars
from src.model.assess_final import CONTRIBUTION_COLUMNS, FINAL_EXAMPLES, assess, reason_group, technical_summary
from src.model.final_model import load_final_model, load_final_policy, load_seed_models
from src.model.predict_applicant import FIELD_LABELS, _prepare_record
from src.model.application_policy import application_decision

POLICY = load_final_policy()
HELD_OUT = POLICY["held_out"]
BAR_COLUMNS = ["reason", "contribution", "direction"]
ALTERNATIVE_COLUMNS = ["Input changed", "Current value", "Alternative", "Original estimate",
                       "Alternative estimate", "Model-only decision", "Application decision"]
FAIRNESS_PATH = ROOT / "reports" / "17_fairness_extensions" / "summary.json"
CURVES_PATH = ROOT / "reports" / "technical-report-assets" / "04-ebm-term-curves.png"
RESERVED_METRICS_PATH = ROOT / "reports" / "19_final_test" / "metrics.json"
PROXY_PATH = ROOT / "reports" / "16_proxy_fairness" / "proxy_combined.csv"
# Plain names for the five audit attributes, so the tables do not show code names.
# Headings in the fairness tables use the page font and break only between words, so they fit their columns.
TABLE_CSS = (".fairness-table th, .fairness-table th * {font-family: var(--font) !important; "
             "overflow-wrap: normal !important; word-break: normal !important;}")
AUDIT_LABELS = {"age_years": "Age band", "sex": "Sex", "marital_status": "Marital status",
                "residency_status": "Residency", "housing_status": "Housing"}


def empty_outputs(decision, technical=""):
    """I keep the six diagnostic outputs available to the software checks."""
    return ("", decision, "", technical, None, pd.DataFrame(columns=CONTRIBUTION_COLUMNS))


def _assess_values(values):
    """I score the twenty form values with the saved model, its cut-off policy and the seed refits."""
    if len(values) != len(INPUT_COLUMNS):
        raise ValueError("Please supply all twenty application fields.")
    return assess(dict(zip(INPUT_COLUMNS, values)), pipeline=load_final_model(),
                  policy=POLICY, seed_models=load_seed_models())


def _message(error):
    """I swap any internal field name in an error message for the label shown on the form."""
    message = str(error)
    for name, label in FIELD_LABELS.items():
        message = message.replace(name, label)
    return message


def _system_explanation_error(error):
    """I tell a fault in the saved explanation files apart from a mistake in the applicant's entries."""
    message = str(error).lower()
    return any(word in message for word in ["shap", "explanation", "converted score", "cutoff policy", "seed refits"])


def _explanation_repair_message(error):
    """I say how to rebuild the SHAP reference, and warn against retraining the model just to repair a file."""
    return (f"{error}\n\nSystem check: use the matching saved model and SHAP reference. Rebuild the reference "
            "from development data with python -m src.explain.explain_ebm_shap. "
            "Do not retrain the credit model just to repair an explanation file.")


def _native_bars(result):
    """I group the native EBM terms into the notice's 20 reasons and show every one, largest first, like the SHAP chart."""
    terms = result["contributions"]
    bars = (terms.assign(reason=terms["input"].map(reason_group))
            .groupby("reason", as_index=False, sort=False)["contribution"].sum())
    bars = bars.loc[bars["contribution"].abs().sort_values(ascending=False, kind="stable").index]
    bars["direction"] = bars["contribution"].map(lambda value: "Raises risk" if value >= 0 else "Lowers risk")
    return bars[BAR_COLUMNS]


def _display_table(table):
    """I show the largest contributions first, rounded for reading; the exact values stay in the calculation."""
    order = table["contribution"].abs().sort_values(ascending=False, kind="stable").index
    return table.loc[order].round({"value_used": 4, "contribution": 4}).reset_index(drop=True)


def _model_recommendation(result):
    """I state the model-only decision against the cut-off, separately from the final application result."""
    direction = "at or above" if result["model_declined"] else "below"
    name = result["model_decision"]
    return f"{name}: estimated risk is {direction} the {result['cutoff']:.2%} cut-off"


def check(*values):
    """I return the six diagnostic outputs without changing the model's calculation."""
    try:
        result = _assess_values(values)
    except (ValueError, TypeError, OverflowError) as error:
        if _system_explanation_error(error):
            return empty_outputs("Saved explanation unavailable", _explanation_repair_message(error))
        return empty_outputs(f"Please check the application\n{_message(error)}", _message(error))
    except (FileNotFoundError, OSError, ImportError) as error:
        return empty_outputs("Saved model or explanation unavailable", _explanation_repair_message(error))
    return (f"{result['probability']:.2%}", _model_recommendation(result), result["notice"],
            technical_summary(result), native_bars(_native_bars(result)), _display_table(result["contributions"]))


def clear_result():
    """I blank the six diagnostic outputs after an edit, so an old result never sits beside new inputs."""
    return empty_outputs("Application changed. Calculate the updated result.")


def load_example(name):
    """I fill the form with a saved example and score it, for the six-output software checks."""
    values = [FINAL_EXAMPLES[name][column] for column in INPUT_COLUMNS]
    return (*values, *check(*values))


def application_summary(result):
    """I give the application result as the heading and say that no loan is offered."""
    return f"## {result['application_status']}\nYour notice and its reasons are below."


def sensitivity_summary(result):
    """I report the risk range across the saved seed refits as sensitivity, not as a confidence interval."""
    sensitivity = result["seed_sensitivity"]
    return (f"Seed sensitivity across {sensitivity['model_count']} saved versions: "
            f"{sensitivity['minimum']:.2%} to {sensitivity['maximum']:.2%}. "
            + ("All versions give the same model recommendation. " if sensitivity["decision_agreement"]
               else "The versions disagree about the model-only decision. ")
            + "This is sensitivity to training seeds, not a confidence interval or a guarantee about the outcome.")


def alternative_comparison(result, record):
    """I compare each re-scored alternative with this application's original estimate."""
    rows = []
    for change in result["changes"]:
        changed = {**record, change["input"]: change["value"]}
        risk = float(change["risk"])
        workflow = application_decision(changed, risk, result["cutoff"])
        rows.append([FIELD_LABELS[change["input"]], str(record[change["input"]]), str(change["value"]),
                     f"{result['probability']:.2%}", f"{risk:.2%}",
                     "Declined" if risk >= result["cutoff"] else "Approved", workflow["application_status"]])
    return pd.DataFrame(rows, columns=ALTERNATIVE_COLUMNS)


def field_messages(message):
    """I repeat validation beside the field that needs correcting."""
    lowered = message.lower()
    aliases = {"annual_income_gbp": ["annual income", "yearly income"],
               "monthly_expenses_gbp": ["monthly expenses"], "loan_amount_gbp": ["loan amount"],
               "loan_term_months": ["loan term"]}
    affected = {name for name, label in FIELD_LABELS.items()
                if name in message or label.lower().split(" (")[0] in lowered
                or any(alias in lowered for alias in aliases.get(name, []))}
    if "without a savings account" in message.lower():
        affected.update(["has_savings_account", "savings_balance_gbp"])
    if "unemployed" in message.lower() or "current-job tenure" in message.lower():
        affected.update(["employment_status", "months_in_current_job"])
    return [f"**Check this entry:** {message}" if name in affected else "" for name in INPUT_COLUMNS]


def _empty_ui(summary, technical="", errors=None):
    """I build a blank screen with one message, so no part of an old result stays beside changed or invalid inputs."""
    return (summary, "", "", "", technical, None, pd.DataFrame(columns=CONTRIBUTION_COLUMNS),
            None, pd.DataFrame(columns=CONTRIBUTION_COLUMNS), "", pd.DataFrame(columns=ALTERNATIVE_COLUMNS),
            None, gr.update(interactive=False), gr.update(value=None, interactive=False), None, "",
            pd.DataFrame(columns=CONTRIBUTION_COLUMNS), None, *(errors or [""] * len(INPUT_COLUMNS)))


def clear_ui():
    """I clear every result, chart and download as soon as any field changes."""
    return _empty_ui("## Application changed\nCalculate again to see the updated result.")


def check_ui(*values):
    """Keep notices, charts, download and state tied to the same submitted inputs."""
    try:
        result = _assess_values(values)
        record = dict(zip(INPUT_COLUMNS, values))
        shap_chart = shap_bars(result)
        sensitivity_chart = seed_sensitivity_plot(result, _prepare_record(record), load_final_model(), load_seed_models())
        alternatives = alternative_comparison(result, record)
    except (ValueError, TypeError, OverflowError) as error:
        if _system_explanation_error(error):
            return _empty_ui("## Explanation unavailable\nThe saved files need checking before a result can be displayed.",
                             _explanation_repair_message(error))
        message = _message(error)
        return _empty_ui(f"## Please check the application\n{message}", message, field_messages(message))
    except (FileNotFoundError, OSError, ImportError) as error:
        return _empty_ui("## Explanation unavailable\nThe saved model and its matching SHAP reference are needed.",
                         _explanation_repair_message(error))
    # LIME is a secondary approximation. Its failure must not hide a valid exact SHAP explanation.
    lime_plot, lime_text, lime_values = None, "", pd.DataFrame(columns=CONTRIBUTION_COLUMNS)
    try:
        from src.explain.explain_ebm_lime import explain_ebm_lime
        approximate = explain_ebm_lime(_prepare_record(record), pipeline=load_final_model())
        lime_plot = lime_bars(approximate)
        lime_values = approximate["values"]
        lime_text = (f"LIME approximates the model's default probability near this application. "
                     f"Actual model: {approximate['true_probability']:.2%}; local approximation: "
                     f"{approximate['local_probability']:.2%}; difference: "
                     f"{100 * approximate['absolute_error']:.2f} percentage points. "
                     f"Fit R²: {approximate['weighted_training_r2']:.3f} on its own neighbourhood and "
                     f"{approximate['neighbourhood_weighted_r2']:.3f} on a fresh "
                     f"{approximate['neighbourhood_check_samples']:,}-neighbour sample. "
                     "This measures how well the approximation fits, not predictive accuracy; "
                     "use the exact SHAP explanation for this decision. "
                     + approximate["reference_description"] + " SHAP uses log-odds; LIME uses probability, "
                     "so their bar sizes cannot be compared directly. LIME's chart uses the same 20 reasons as SHAP, but LIME changes "
                     "the original inputs, so a change to income or the loan also moves the ratios built from them; "
                     "loan repayment compared with income therefore has no separate LIME value. "
                     "Neither chart includes the separate repayment guard.")
    except (ValueError, TypeError, OverflowError, FileNotFoundError, OSError, ImportError) as error:
        lime_text = f"LIME comparison unavailable: {error}. The exact SHAP explanation above remains available."
    return (application_summary(result), f"{result['probability']:.2%}", _model_recommendation(result),
            result["notice"], technical_summary(result), native_bars(_native_bars(result)), _display_table(result["contributions"]),
            shap_chart, _display_table(result["shap_contributions"]), sensitivity_summary(result), alternatives, result,
            gr.update(interactive=True), gr.update(value=None, interactive=False), lime_plot, lime_text,
            lime_values, sensitivity_chart, *([""] * len(INPUT_COLUMNS)))


def load_example_ui(name):
    """I fill the form with the chosen example and calculate the full result screen."""
    values = [FINAL_EXAMPLES[name][column] for column in INPUT_COLUMNS]
    return (*values, *check_ui(*values))


def prepare_notice_download(result):
    """I create a temporary text file only after the user requests it."""
    if not result or not result.get("notice"):
        return gr.update(value=None, interactive=False)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", prefix="creditsense-applicant-notice-",
                                     suffix=".txt", delete=False) as output:
        output.write(result["notice"] + "\n")
        return gr.update(value=output.name, interactive=True)


@lru_cache(maxsize=1)
def fairness_evidence():
    """I load saved audit results without reading applicant CSVs or running a study."""
    if not FAIRNESS_PATH.is_file():
        return {}
    return json.loads(FAIRNESS_PATH.read_text(encoding="utf-8"))


def intersection_table():
    """I lay out the saved sex-by-housing audit with denominators and intervals; small groups are marked inconclusive."""
    rows = []
    for row in fairness_evidence().get("intersections", []):
        rows.append([f"{row['sex']} / {row['housing_status']}", row["applicants"],
                     _share(row["defaults"], row["applicants"]), _share(row["declines"], row["applicants"]),
                     f"{row['false_flags']} / {row['non_defaults']}",
                     _interval(row["false_positive_rate"], row["fpr_lower"], row["fpr_upper"]),
                     f"{row['missed_defaults']} / {row['defaults']}",
                     _interval(row["false_negative_rate"], row["fnr_lower"], row["fnr_upper"]),
                     "Inconclusive: small group" if row["small_group"] else "Development evidence"])
    return pd.DataFrame(rows, columns=["Sex and housing", "Applicants", "Default rate", "Decline rate",
                                      "False flags / non-defaults", "False-flag rate (95% interval)", "Missed / defaults",
                                      "Missed-default rate (95% interval)", "Evidence status"])


def _share(part, whole):
    """I give part of a group as a rate, or say it is not available for an empty group."""
    return "Not available" if not whole else f"{part / whole:.1%}"


def _interval(value, lower, upper):
    """I format a rate with its 95% interval, or say it is not available."""
    if any(v is None for v in (value, lower, upper)):
        return "Not available"
    return f"{value:.1%} ({lower:.1%} to {upper:.1%})"


def _rate(value):
    """I format a rate, or say it is not available."""
    return "Not available" if value is None else f"{value:.1%}"


def calibration_table(attribute):
    """I show predicted against observed default rates by risk band for the chosen audit attribute."""
    rows = []
    for row in fairness_evidence().get("calibration", []):
        if row["attribute"] != attribute:
            continue
        gap, lower, upper = row["observed_minus_predicted"], row["gap_lower"], row["gap_upper"]
        gap_text = ("Not available" if any(value is None for value in [gap, lower, upper])
                    else f"{gap * 100:+.1f} ({lower * 100:+.1f} to {upper * 100:+.1f})")
        rows.append([row["group"], row["band"], row["applicants"], _rate(row["mean_predicted"]),
                     _interval(row["observed_default_rate"], row["observed_lower"], row["observed_upper"]),
                     gap_text,
                     "Inconclusive: small group" if row["small_group"] else "Development evidence"])
    return pd.DataFrame(rows, columns=["Group", "Risk band", "Applicants", "Mean predicted",
                                      "Observed default rate (95% interval)",
                                      "Observed minus predicted (pp; 95% interval)", "Evidence status"])


@lru_cache(maxsize=1)
def application_policy_evidence():
    """I load the current policy's saved development audit (study 26) without reading applicants."""
    from hashlib import sha256
    path = ROOT / "reports" / "26_repayment_guard" / "repayment_guard.json"
    saved = json.loads(path.read_text())
    if (saved["model_sha256"] != sha256((ROOT/"models/ebm_final.joblib").read_bytes()).hexdigest()
            or saved["application_policy_sha256"] != sha256((ROOT/"src/model/application_policy.py").read_bytes()).hexdigest()
            or saved["test_set_used"] is not False):
        raise ValueError("The saved application-policy audit does not match this version.")
    return saved


def application_policy_group_table():
    """I list the current application's errors (model plus repayment guard) for all five audit attributes.

    For each group: size, recorded default rate, decline rate, false-flag rate and missed-default rate, with the
    denominators behind each error rate, as the assessment guidance asks.
    """
    rows = []
    for row in application_policy_evidence()["groups"]:
        if row["policy"] == "repayment_guard":
            rows.append([AUDIT_LABELS.get(row["attribute"], row["attribute"]), row["group"], row["applicants"],
                         _share(row["defaults"], row["applicants"]), _share(row["declines"], row["applicants"]),
                         f"{row['fp']} / {row['non_defaults']}", _interval(row["false_positive_rate"], row["fpr_lower"], row["fpr_upper"]),
                         f"{row['fn']} / {row['defaults']}", _share(row["fn"], row["defaults"]),
                         "Small class: inconclusive" if row["small_group"] else "Development only"])
    return pd.DataFrame(rows, columns=["Audit attribute", "Group", "Applicants", "Default rate", "Decline rate",
                                      "False flags / non-defaults", "False-flag rate (95% interval)",
                                      "Missed defaults / defaults", "Missed-default rate", "Evidence scope"])


@lru_cache(maxsize=1)
def fairness_overview():
    """I summarise the fairness findings from saved results, so the tab matches the report without re-running anything.

    The before-and-after gaps come from the repayment-guard audit (study 26), the reserved-test gaps from the frozen
    final evaluation (study 19, read only, not re-scored) and the proxy result from the proxy check (study 16).
    """
    gaps = application_policy_evidence()["gaps_percentage_points"]
    reserved = {(g["attribute"], g["metric"]): g for g in
                json.loads(RESERVED_METRICS_PATH.read_text(encoding="utf-8"))["selected_group_gaps"]}
    housing, sex = reserved[("housing_status", "false_positive_rate")], reserved[("sex", "false_positive_rate")]
    proxy = pd.read_csv(PROXY_PATH).set_index("audit_attribute").loc["housing_status", "logistic_auc"]
    return (
        "## What this tab shows\n"
        "**The measure I prioritise:** the gap in false-flag rates, the share of people who would have repaid but are "
        "declined (predictive equality, the false-flag half of equalised odds). A wrongful decline falls on someone who "
        "would have repaid, so I rank it above equal decline rates (demographic parity), which ignore who would repay.\n\n"
        f"**What I changed because of it:** the broad repayment rule I added on 27 November widened the renting minus "
        f"mortgage gap to {gaps['broad_rule_27_nov']['renting_minus_mortgage']:.2f} points on development data. On "
        f"6 December I replaced it with the narrow guard, which brings the gap back to "
        f"{gaps['repayment_guard']['renting_minus_mortgage']:.2f} points, the model's own gap.\n\n"
        f"**On the 1,200 reserved records (tested once):** renting minus mortgage "
        f"{housing['difference'] * 100:+.2f} points (95% interval {housing['lower'] * 100:+.2f} to "
        f"{housing['upper'] * 100:+.2f}){'; the mortgage group has under 50 recorded defaults, so treat it as indicative' if housing['small_group'] else ''}; "
        f"female minus male {sex['difference'] * 100:+.2f} points "
        f"({sex['lower'] * 100:+.2f} to {sex['upper'] * 100:+.2f}).\n\n"
        f"**Why leaving housing out was not enough:** the other inputs predict housing with an AUC of {proxy:.3f}, "
        "mostly through expenses compared with income, so the model can still pick it up.\n\n"
        "**Next step, tested but not adopted:** on development data, controlling for housing in training and removing "
        "its effect when scoring declined fewer renters who repaid at the same number of false flags. It needs a fresh "
        "test set before use (decision log Entry 62). Equal rates would not prove the decisions lawful; that needs a "
        "proportionality case under the Equality Act 2010."
    )


HELP = {
    "annual_income_gbp": "Required. Total yearly gross income before tax, in pounds. It is divided by 12 for the repayment guard.",
    "monthly_expenses_gbp": "Required. Regular monthly spending, in pounds.",
    "existing_debt_gbp": "Required. Total existing debt, in pounds.",
    "savings_balance_gbp": "Optional when an account holder's balance is unknown. With no savings account, enter 0.",
    "years_at_current_address": "Optional. Leave blank if unknown; the notice will say which typical value was used.",
    "months_in_current_job": "Required whole months. Enter 0 for an unemployed applicant.",
    "num_dependents": "Required whole number of people financially dependent on the applicant.",
    "num_existing_credit_lines": "Required whole number of existing credit accounts.",
    "num_late_payments_24m": "Required whole number over the last 24 months.",
    "loan_amount_gbp": "Required. Amount requested, in pounds.",
}


with gr.Blocks(title="CreditSense prototype", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
    gr.Markdown("# CreditSense\nA local learning prototype for fictional loan applications. No real application is submitted.")
    session_result = gr.State(None)
    with gr.Tab("Application", id="application"):
        gr.Markdown("Enter an application or load one of the three examples. Fields marked optional may be left blank.")
        with gr.Row():
            example_choice = gr.Dropdown(choices=[name for name in FINAL_EXAMPLES if name != "Development false flag"],
                                         value="Declined example", label="Demonstration example")
            example_button = gr.Button("Load example and calculate", variant="secondary")
        with gr.Row():
            approved_button = gr.Button("Try approved example", size="sm")
            declined_button = gr.Button("Try declined example", size="sm")
            failure_button = gr.Button("Try a case the model gets wrong", size="sm")
        controls, errors = {}, {}
        starting = FINAL_EXAMPLES["Declined example"]

        def add_control(name):
            """I add the right control for one field, labelled required or optional, with a space for its error message."""
            label = FIELD_LABELS[name] + (" (optional)" if name in {"savings_balance_gbp", "years_at_current_address"} else " (required)")
            if name in {"has_savings_account", "has_guarantor", "previous_application_declined"}:
                controls[name] = gr.Dropdown(choices=["Yes", "No"], value=starting[name], label=label)
            elif name == "loan_term_months":
                controls[name] = gr.Dropdown(choices=list(LOAN_TERMS), value=starting[name], label=label,
                                            info="Choose one of the supported loan terms.")
            elif name in CATEGORIES:
                controls[name] = gr.Dropdown(choices=CATEGORIES[name], value=starting[name], label=label)
            else:
                controls[name] = gr.Number(value=starting[name], label=label, info=HELP.get(name))
            errors[name] = gr.Markdown("", elem_classes="field-error")

        with gr.Row():
            with gr.Column():
                with gr.Accordion("Income and finances", open=True):
                    for name in ["annual_income_gbp", "monthly_expenses_gbp", "existing_debt_gbp",
                                 "num_existing_credit_lines", "has_savings_account", "savings_balance_gbp"]:
                        add_control(name)
            with gr.Column():
                with gr.Accordion("Loan and repayment record", open=True):
                    for name in ["loan_amount_gbp", "loan_term_months", "num_late_payments_24m", "credit_history",
                                 "checking_account_status", "loan_purpose", "has_guarantor", "previous_application_declined"]:
                        add_control(name)
        with gr.Row():
            with gr.Column():
                with gr.Accordion("Employment and household", open=False):
                    for name in ["employment_status", "months_in_current_job", "num_dependents", "years_at_current_address"]:
                        add_control(name)
            with gr.Column():
                with gr.Accordion("Application details", open=False):
                    for name in ["region", "application_channel"]:
                        add_control(name)
        inputs = [controls[name] for name in INPUT_COLUMNS]
        submit = gr.Button("Calculate application result", variant="primary")
        status = gr.Markdown("## Ready to calculate\nThe application will be checked when you press Calculate.", elem_id="application-status")
        notice = gr.Textbox(label="Applicant notice", interactive=False, lines=12)
        with gr.Row():
            prepare_download = gr.Button("Prepare notice download", interactive=False)
            download_notice = gr.DownloadButton("Download applicant notice", interactive=False)
        gr.Markdown("Your notice explains the result in everyday words. Open the Technical explanation tab for SHAP, LIME and the full calculation.")
    with gr.Tab("Technical explanation", id="technical"):
        gr.Markdown("## Your technical explanation\nBoth approved and declined applications receive explanations. SHAP and LIME describe the model; the separate repayment guard can also cause a decline.")
        with gr.Row():
            risk = gr.Textbox(label="Estimated default risk within 24 months", interactive=False)
            decision = gr.Textbox(label="Model recommendation", interactive=False, lines=2)
        technical = gr.Textbox(label="Calculation, reference population and output scale", interactive=False, lines=26)
        shap_chart = gr.Plot(label="SHAP contributions for this application", format="png")
        gr.Markdown("All 20 reason groups are shown, largest first: the same 20 as the native EBM, LIME and global SHAP "
                    "charts. Red raises risk and teal lowers it. Each value is a change in default log-odds. The exact "
                    "calculation above and the full table below include all 48 contributions.")
        sensitivity = gr.Textbox(label="Sensitivity to the saved training seeds", interactive=False, lines=3)
        sensitivity_plot = gr.Plot(label="Sensitivity to the training seed", format="png")
        gr.Markdown("Each dot is one saved version of the model: the one the app uses and four refits that differ only in "
                    "their training seed. The left panel shows whether the decision holds in every version; the right "
                    "panel shows how much each main reason moves. A reason only appears in the notice if every version "
                    "has it among its three strongest. This is sensitivity to training, not a confidence interval.")
        with gr.Accordion("Every SHAP contribution", open=False):
            shap_table = gr.Dataframe(headers=CONTRIBUTION_COLUMNS, interactive=False, wrap=True)
        with gr.Accordion("Native EBM calculation for comparison", open=False):
            gr.Markdown("These are native EBM terms. The SHAP calculation above uses its own declared reference; both must reconstruct the same model output.")
            chart = gr.Plot(label="Native EBM reason groups (all 20)", format="png")
            table = gr.Dataframe(headers=CONTRIBUTION_COLUMNS, interactive=False, wrap=True)
        with gr.Accordion("Check the changes suggested in the notice", open=False):
            gr.Markdown("Each row changes one input and re-runs the saved pipeline. This describes the calculation, not a guaranteed or affordable personal action. Repayment estimates exclude interest and fees; longer terms can cost more overall.")
            alternatives = gr.Dataframe(headers=ALTERNATIVE_COLUMNS, interactive=False, wrap=True)
        with gr.Accordion("LIME comparison for your application", open=False):
            lime_plot = gr.Plot(label="LIME local approximation of default probability", format="png")
            lime_text = gr.Textbox(label="Approximation quality, reference and limitations", interactive=False, lines=6)
            lime_table = gr.Dataframe(headers=CONTRIBUTION_COLUMNS, interactive=False, wrap=True)
        with gr.Accordion("The model's own curves: its logic without SHAP or LIME", open=False):
            # The model is additive, so its own learned curves are the global explanation; no approximation is needed.
            gr.Image(value=str(CURVES_PATH), interactive=False, show_label=False, label="Six learned EBM terms")
            gr.Markdown("Six of the saved model's 48 terms, drawn straight from its learned bins with nothing refitted. "
                        "Each moves risk in one direction only, as my constraint requires. An applicant's score is the "
                        "baseline plus the value of every term at their inputs; the tables above list all 48. The x-axes "
                        "cover the middle 98% of development applications. This describes the model, not causes of default.")
        with gr.Accordion("Global SHAP: patterns across development applications", open=False):
            try:
                from src.explain.global_ebm_shap import load_global_evidence
                global_evidence = load_global_evidence()
                global_path = ROOT / "reports" / "22_feedback" / "global_shap.png"
                # The chart carries its own title, so I hide the image label that would otherwise sit over it.
                gr.Image(value=str(global_path), interactive=False, show_label=False,
                         label="Global mean absolute grouped SHAP (development)")
                gr.Markdown("The largest average absolute grouped effects across all 4,800 development applications. "
                            "Effects are grouped within each application before averaging their absolute sizes. "
                            "This describes model behaviour, not causes or the reason for one individual's outcome. "
                            "The output scale is log-odds. The individual SHAP chart shows the same 20 reasons for your application.")
            except (ValueError, OSError, ImportError) as error:
                gr.Markdown(f"Global SHAP evidence unavailable: {error}")
    with gr.Tab("Fairness evidence", id="fairness"):
        current_policy = application_policy_evidence()
        current, broad = current_policy["policies"]["repayment_guard"], current_policy["policies"]["broad_rule_27_nov"]
        gr.Markdown(fairness_overview())
        gr.Markdown(f"## Current application policy: development evidence\nThe model plus the repayment guard detects "
                    f"{current['tp']} defaults with {current['fp']} false flags across 4,800 development records. "
                    f"False-flag rate: {current['false_positive_rate']:.2%}; recall: {current['recall']:.2%}. "
                    f"The guard adds {current['extra_declines']} declines here, so it keeps the model's 5% allowance. "
                    f"The broader rule it replaced on 6 December gave {broad['tp']} defaults and {broad['fp']} false flags "
                    f"({broad['false_positive_rate']:.2%}). The guard has not been tested on requests outside the development "
                    "range. This uses saved out-of-fold model scores, not independent validation.")
        # Fixed widths stop the headings breaking mid-word and keep the evidence label readable.
        gr.Dataframe(value=application_policy_group_table(), interactive=False, wrap=True,
                     column_widths=["10%", "10%", "10%", "8%", "8%", "10%", "14%", "10%", "8%", "12%"], elem_classes=["fairness-table"],
                     label="Current application (model plus repayment guard): all five audit attributes")
        gr.Markdown(f"## Selected-model development evidence\nAt the saved {POLICY['cutoff']:.2%} cut-off, the model detects {HELD_OUT['tp']} of {HELD_OUT['defaults']:,} recorded defaults and falsely flags {HELD_OUT['fp']} of {HELD_OUT['non_defaults']:,} non-defaulters. These are development findings, not the reserved-test evaluation.")
        gr.Markdown("The existing Female minus Male false-positive-rate gap is 2.95 percentage points; Renting minus Mortgage is 8.31 points. These results describe the frozen model-only decisions; on development data the repayment guard adds no declines, so they also describe the application.")
        gr.Markdown("### Sex and housing intersections\nSmall groups are marked inconclusive. Error rates use the appropriate default or non-default denominator; intervals describe fixed-score sampling uncertainty.")
        intersection_grid = gr.Dataframe(value=intersection_table(), interactive=False, wrap=True,
                                         column_widths=["15%", "10%", "8%", "8%", "9%", "13%", "8%", "15%", "14%"], elem_classes=["fairness-table"],
                                         label="Intersectional development audit")
        gr.Markdown("### Calibration within risk bands\nCompare predicted and observed default rates within a group and band. Similar group-wide averages alone do not establish calibration throughout the score range.")
        calibration_attribute = gr.Dropdown(choices=[(label, name) for name, label in AUDIT_LABELS.items()], value="sex", label="Audit attribute")
        calibration_grid = gr.Dataframe(value=calibration_table("sex"), interactive=False, wrap=True, label="Risk-band calibration")
        with gr.Accordion("Saved calibration figure", open=False):
            figure_path = ROOT / "reports" / "17_fairness_extensions" / "calibration_by_group.png"
            gr.Image(value=str(figure_path) if figure_path.is_file() else None, interactive=False,
                     label="Development reliability plots and fixed-score intervals")
        gr.Markdown("Audit attributes are excluded from prediction inputs. Intersections and small cells are exploratory; many comparisons and synthetic labels limit the conclusions. The common cut-off was selected on the same pooled out-of-fold scores. None of these results establishes fairness for a real population or validates the repayment guard.")
        calibration_attribute.change(calibration_table, [calibration_attribute], [calibration_grid], api_visibility="private")
    outputs = [risk, decision, notice, technical, chart, table]
    ui_outputs = [status, risk, decision, notice, technical, chart, table, shap_chart, shap_table, sensitivity,
                  alternatives, session_result, prepare_download, download_notice, lime_plot, lime_text, lime_table, sensitivity_plot,
                  *[errors[name] for name in INPUT_COLUMNS]]
    gr.on(triggers=[control.input for control in inputs], fn=clear_ui, inputs=[], outputs=ui_outputs,
          concurrency_limit=1, concurrency_id="application", api_visibility="private")
    submit.click(check_ui, inputs=inputs, outputs=ui_outputs, api_name="assess_applicant",
                 concurrency_limit=1, concurrency_id="application", scroll_to_output=True)
    example_button.click(load_example_ui, inputs=[example_choice], outputs=[*inputs, *ui_outputs],
                         concurrency_limit=1, concurrency_id="application", api_visibility="private", scroll_to_output=True)
    for button, name in [(approved_button, "Approved example"), (declined_button, "Declined example"),
                         (failure_button, "Model-only false flag (APP-005602)")]:
        button.click(lambda example=name: load_example_ui(example), inputs=[], outputs=[*inputs, *ui_outputs],
                     concurrency_limit=1, concurrency_id="application", api_visibility="private", scroll_to_output=True)
    prepare_download.click(prepare_notice_download, [session_result], [download_notice],
                           concurrency_limit=1, concurrency_id="application", api_visibility="private")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False, run_history=False, css=TABLE_CSS)
