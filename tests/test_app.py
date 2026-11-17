"""Checks for the applicant flow and cleared results after invalid input."""

from copy import deepcopy

import pandas as pd

import app
from src.predict_applicant import FICTIONAL_APPLICANTS
from src.preprocessing import INPUT_COLUMNS


def values_for(example):
    return [example[column] for column in INPUT_COLUMNS]


def test_app_scores_both_fictional_examples_with_the_saved_model():
    flagged = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]))
    lower = app.check(*values_for(FICTIONAL_APPLICANTS["Lower-score example"]))
    assert len(flagged) == len(lower) == 5
    assert "58.45" in flagged[0]
    assert "43.27" in lower[0]
    assert flagged[1] != lower[1]
    assert isinstance(flagged[3], pd.DataFrame)
    assert len(flagged[3]) == 47
    assert flagged[2] and flagged[4]
    assert lower[2] and lower[4]


def test_invalid_application_clears_previous_results_and_next_application_recovers():
    application = deepcopy(FICTIONAL_APPLICANTS["Flagged example"])
    assert "58.45" in app.check(*values_for(application))[0]
    application["annual_income_gbp"] = 0
    risk, decision, technical, terms, notice = app.check(*values_for(application))
    assert risk == notice == ""
    assert decision.startswith("Please check the application")
    assert technical
    assert isinstance(terms, pd.DataFrame) and terms.empty
    recovered = app.check(*values_for(FICTIONAL_APPLICANTS["Lower-score example"]))
    assert "43.27" in recovered[0]
    assert recovered[4]


def test_editing_any_application_field_clears_the_displayed_result():
    config = app.demo.get_config_file()
    clear_event = next(
        event for event in config["dependencies"]
        if event.get("api_name") == "clear_result"
    )
    assert set(map(tuple, clear_event["targets"])) == {
        (control._id, "input") for control in app.inputs
    }
    assert clear_event["api_visibility"] == "private"
    risk, decision, technical, terms, notice = app.clear_result()
    assert risk == technical == notice == ""
    assert "calculate" in decision.lower()
    assert isinstance(terms, pd.DataFrame) and terms.empty


def test_scoring_editing_and_examples_share_one_queue():
    functions = app.demo.fns.values()
    handlers = {function.fn.__name__: function for function in functions}
    for name in ["check", "clear_result", "load_example"]:
        assert handlers[name].concurrency_id == "application"
        assert handlers[name].concurrency_limit == 1


def test_loan_term_control_offers_only_supported_terms():
    config = app.controls["loan_term_months"].get_config()
    assert [value for label, value in config["choices"]] == [12, 24, 36, 48, 60, 72]
    assert config["allow_custom_value"] is False


def test_unsupported_loan_term_returns_a_clear_message_without_a_score():
    application = deepcopy(FICTIONAL_APPLICANTS["Flagged example"])
    application["loan_term_months"] = 18
    risk, decision, technical, terms, notice = app.check(*values_for(application))
    assert risk == notice == ""
    assert "Loan term in months" in decision
    assert "12, 24, 36, 48, 60 or 72" in decision
    assert terms.empty
