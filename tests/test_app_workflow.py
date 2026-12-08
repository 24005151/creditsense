"""I check the displayed workflow, notices and session state stay together."""

from pathlib import Path
import re

import pytest

import app
from src.model.assess_final import FINAL_EXAMPLES, assess


def values(name="Declined example"):
    return [FINAL_EXAMPLES[name][field] for field in app.INPUT_COLUMNS]


def test_three_views_separate_the_applicant_notice_from_technical_details():
    components = app.demo.get_config_file()["components"]
    labels = [component["props"].get("label") for component in components if component["type"] == "tabitem"]
    assert labels == ["Application", "Technical explanation", "Fairness evidence"]
    assert set(app.controls) == set(app.INPUT_COLUMNS)
    assert all("required" in control.label or "optional" in control.label for control in app.controls.values())


@pytest.mark.parametrize("name,probability,status", [
    ("Approved example", "42.01%", "Approved"),
    ("Declined example", "59.16%", "Declined"),
    ("Development false flag", "55.54%", "Declined"),
    ("Model-only false flag (APP-005602)", "60.58%", "Declined"),
])
def test_result_shows_the_original_model_risk_and_separate_application_status(name, probability, status):
    shown = app.check_ui(*values(name))
    assert len(shown) == len(app.ui_outputs)
    assert shown[0].startswith("## " + status)
    assert shown[1] == probability
    assert shown[11]["application_status"] == status
    assert shown[7] is not None and len(shown[8]) == 48
    assert "not a confidence interval" in shown[9]
    assert f"is {status.lower()} in this demonstration" in shown[3]
    assert not re.search(r"\b(?:staff|pending)\b", shown[3], flags=re.IGNORECASE)
    assert not shown[11]["requires_review"]


def test_editing_clears_every_notice_plot_download_and_comparison():
    config = app.demo.get_config_file()
    event = next(event for event in config["dependencies"] if event.get("api_name") == "clear_ui")
    assert set(map(tuple, event["targets"])) == {(control._id, "input") for control in app.inputs}
    cleared = app.clear_ui()
    assert len(cleared) == len(app.ui_outputs)
    assert cleared[1] == cleared[2] == cleared[3] == cleared[4] == ""
    assert cleared[5] is None and cleared[7] is None and cleared[11] is None
    assert cleared[6].empty and cleared[8].empty and cleared[10].empty
    assert cleared[12]["interactive"] is False
    assert cleared[13]["value"] is None and cleared[13]["interactive"] is False
    assert cleared[14] is None and cleared[15] == "" and cleared[16].empty
    assert all(message == "" for message in cleared[18:])


@pytest.mark.parametrize("field,value", [
    ("annual_income_gbp", 0), ("monthly_expenses_gbp", -1),
    ("loan_amount_gbp", 0), ("loan_term_months", 18),
])
def test_invalid_cashflow_field_has_an_inline_message_and_no_old_result(field, value):
    record = dict(FINAL_EXAMPLES["Declined example"], **{field: value})
    shown = app.check_ui(*[record[column] for column in app.INPUT_COLUMNS])
    assert "Please check" in shown[0]
    assert shown[1] == shown[3] == "" and shown[7] is None and shown[11] is None
    field_index = app.INPUT_COLUMNS.index(field)
    assert "Check this entry" in shown[18 + field_index]
    assert sum(bool(text) for text in shown[18:]) == 1
    assert app.check_ui(*values("Approved example"))[1] == "42.01%"


def test_mismatched_explanation_is_a_system_error_and_clears_the_application(monkeypatch):
    def mismatched(*args, **kwargs):
        raise ValueError("The selected-model SHAP reference does not match this model; rebuild it.")

    monkeypatch.setattr(app, "assess", mismatched)
    shown = app.check_ui(*values())
    assert shown[0].startswith("## Explanation unavailable")
    assert shown[1] == shown[3] == "" and shown[11] is None
    assert shown[5] is None and shown[7] is None and shown[13]["value"] is None
    assert "python -m src.explain.explain_ebm_shap" in shown[4]
    assert shown[14] is None and shown[16].empty
    assert all(message == "" for message in shown[18:])


def test_alternatives_show_the_saved_rescores_without_retraining():
    record = FINAL_EXAMPLES["Declined example"]
    exact = assess(record)
    shown = app.alternative_comparison(exact, record)
    assert len(shown) == len(exact["changes"]) > 0
    for row, change in zip(shown.to_dict("records"), exact["changes"]):
        assert row["Original estimate"] == f"{exact['probability']:.2%}"
        assert row["Alternative estimate"] == f"{change['risk']:.2%}"
        assert change["risk"] < exact["cutoff"]
        assert row["Application decision"] == "Approved"
        assert row["Model-only decision"] == "Approved"
        revised = {**record, change["input"]: change["value"]}
        assert assess(revised)["application_status"] == "Approved"


def test_customer_interface_has_no_pending_outcome_or_staff_override_controls():
    components = app.demo.get_config_file()["components"]
    labels = [component["props"].get("label", "") or "" for component in components]
    assert not any("staff outcome" in label.lower() or "reason for the staff" in label.lower() for label in labels)
    assert not hasattr(app, "complete_review")
    handlers = {function.fn.__name__ for function in app.demo.fns.values()}
    assert "complete_review" not in handlers


def test_lime_diagram_and_exact_shap_are_available_for_an_approved_customer():
    shown = app.check_ui(*values("Approved example"))
    assert shown[0].startswith("## Approved")
    assert shown[7] is not None and shown[14] is not None
    assert "R²" in shown[15] and "not predictive accuracy" in shown[15]
    assert len(shown[8]) == 48 and len(shown[16]) == 20
    assert "SHAP uses log-odds; LIME uses probability" in shown[15]
    assert shown[11]["notice_reasons"]


@pytest.mark.parametrize("field,value", [
    ("annual_income_gbp", True), ("monthly_expenses_gbp", False),
    ("loan_amount_gbp", True), ("num_dependents", True),
    ("num_dependents", 1.5), ("loan_amount_gbp", 10**400),
])
def test_malformed_numeric_inputs_clear_previous_success_and_both_explanations(field, value):
    record = dict(FINAL_EXAMPLES["Approved example"], **{field: value})
    shown = app.check_ui(*[record[column] for column in app.INPUT_COLUMNS])
    assert shown[0].startswith("## Please check the application")
    assert shown[1] == shown[2] == shown[3] == ""
    assert shown[5] is None and shown[7] is None and shown[14] is None
    assert shown[6].empty and shown[8].empty and shown[16].empty
    assert shown[11] is None and shown[13]["value"] is None


@pytest.mark.parametrize("term", [12, 72])
def test_large_loan_decline_shows_the_guard_reason_even_when_the_model_approves(term):
    record = dict(FINAL_EXAMPLES["Approved example"], num_dependents=0, months_in_current_job=120,
                  annual_income_gbp=13000, monthly_expenses_gbp=500, existing_debt_gbp=0,
                  num_existing_credit_lines=1, num_late_payments_24m=0, savings_balance_gbp=1000,
                  loan_amount_gbp=1000000, loan_term_months=term, previous_application_declined="No",
                  employment_status="Permanent", credit_history="All paid on time",
                  checking_account_status="500 GBP or more")
    shown = app.check_ui(*[record[column] for column in app.INPUT_COLUMNS])
    assert shown[0].startswith("## Declined")
    assert shown[2].startswith("Approved")
    assert "would take all of your income or more" in shown[3]
    assert "Application status: Declined" in shown[4]
    assert "Model-only decision: Approved" in shown[4]
    assert shown[11]["decision_reasons"] == ["principal_reaches_income", "outside_development_range"]
    assert shown[11]["notice_reasons"] == []
    assert shown[7] is not None


def test_download_is_created_only_on_request_and_matches_the_current_notice():
    assert app.prepare_notice_download(None)["value"] is None
    exact = assess(FINAL_EXAMPLES["Approved example"])
    prepared = app.prepare_notice_download(exact)
    path = Path(prepared["value"])
    try:
        assert path.is_file() and prepared["interactive"]
        assert path.read_text() == exact["notice"] + "\n"
        assert app.clear_ui()[13]["value"] is None
    finally:
        path.unlink(missing_ok=True)


def test_fairness_view_formats_saved_intersections_and_band_calibration():
    table = app.intersection_table()
    assert len(table) == 8
    assert len(table.columns) == 9 and "False flags / non-defaults" in table
    assert table["Default rate"].str.endswith("%").all() and table["Decline rate"].str.endswith("%").all()
    assert sum(table["Evidence status"].str.startswith("Inconclusive")) == 2
    calibration = app.calibration_table("sex")
    assert len(calibration) > 0
    assert set(calibration["Group"]) == {"Female", "Male"}
    assert calibration["Observed default rate (95% interval)"].str.contains("%").all()


@pytest.mark.parametrize("attribute", ["age_years", "sex", "marital_status", "residency_status", "housing_status"])
def test_every_audit_attribute_can_be_selected_for_calibration(attribute):
    table = app.calibration_table(attribute)
    assert not table.empty and len(table.columns) == 7


def test_empty_calibration_cells_are_labelled_without_making_up_a_rate(monkeypatch):
    monkeypatch.setattr(app, "fairness_evidence", lambda: {"calibration": [{
        "attribute": "sex", "group": "Female", "band": "Empty example", "applicants": 0,
        "mean_predicted": None, "observed_default_rate": None, "observed_lower": None,
        "observed_upper": None, "observed_minus_predicted": None, "gap_lower": None,
        "gap_upper": None, "small_group": True,
    }]})
    table = app.calibration_table("sex")
    assert table.iloc[0]["Mean predicted"] == "Not available"
    assert table.iloc[0]["Observed minus predicted (pp; 95% interval)"] == "Not available"
