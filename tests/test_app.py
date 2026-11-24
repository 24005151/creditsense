"""My tests for the applicant flow with the selected model, and cleared results after invalid input."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd

import app
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES, assess


def values_for(example):
    """This gives me an example's values in the order the form passes them."""
    return [example[column] for column in INPUT_COLUMNS]


def test_app_scores_both_fictional_examples_with_the_selected_model():
    """I check both examples give six outputs with the expected risk and decision from the final model."""
    declined = app.check(*values_for(FINAL_EXAMPLES["Declined example"]))
    approved = app.check(*values_for(FINAL_EXAMPLES["Approved example"]))
    assert len(declined) == len(approved) == 6
    assert declined[0] == "59.16%" and declined[1].startswith("Declined")
    assert approved[0] == "42.01%" and approved[1].startswith("Approved")
    assert "cannot approve" in declined[2] and "passed our credit check" in approved[2]
    assert "Baseline" in declined[3] and "log-odds" in declined[3]
    assert len(declined[4]) == 10 and len(declined[5]) == 48


def test_app_shows_exactly_what_the_scoring_module_returns():
    """I check the app shows exactly what the scoring code returns, with nothing recalculated."""
    record = FINAL_EXAMPLES["Declined example"]
    exact = assess(record)
    result = app.check(*values_for(record))
    assert result[0] == f"{exact['probability']:.2%}"
    assert result[2] == exact["notice"]
    pd.testing.assert_frame_equal(result[5], exact["contributions"])


def test_invalid_application_clears_previous_results_and_next_application_recovers():
    """I check an invalid entry clears the old result and a corrected one scores again."""
    application = deepcopy(FINAL_EXAMPLES["Declined example"])
    assert app.check(*values_for(application))[0] == "59.16%"
    application["annual_income_gbp"] = 0
    risk, decision, notice, technical, chart, table = app.check(*values_for(application))
    assert risk == notice == ""
    assert decision.startswith("Please check the application")
    assert technical and chart is None and table.empty
    assert app.check(*values_for(FINAL_EXAMPLES["Approved example"]))[0] == "42.01%"


def test_editing_any_application_field_clears_the_displayed_result():
    """I check editing any field clears the result, so it never sits beside a different application."""
    config = app.demo.get_config_file()
    clear_event = next(event for event in config["dependencies"] if event.get("api_name") == "clear_result")
    assert set(map(tuple, clear_event["targets"])) == {(control._id, "input") for control in app.inputs}
    assert clear_event["api_visibility"] == "private"
    risk, decision, notice, technical, chart, table = app.clear_result()
    assert risk == notice == technical == ""
    assert "calculate" in decision.lower() and chart is None and table.empty


def test_scoring_editing_and_examples_share_one_queue():
    """I check scoring, clearing and loading examples run one at a time in the same queue."""
    handlers = {function.fn.__name__: function for function in app.demo.fns.values()}
    for name in ["check", "clear_result", "load_example"]:
        assert handlers[name].concurrency_id == "application"
        assert handlers[name].concurrency_limit == 1


def test_loan_term_control_offers_only_supported_terms():
    """I check the loan term box offers only the six allowed terms."""
    config = app.controls["loan_term_months"].get_config()
    assert [value for label, value in config["choices"]] == [12, 24, 36, 48, 60, 72]
    assert config["allow_custom_value"] is False


def test_unsupported_loan_term_returns_a_clear_message_without_a_score():
    """I check an unsupported term gets a clear message and no score."""
    application = dict(FINAL_EXAMPLES["Declined example"], loan_term_months=18)
    risk, decision, notice, technical, chart, table = app.check(*values_for(application))
    assert risk == notice == ""
    assert "Loan term in months" in decision and "12, 24, 36, 48, 60 or 72" in decision
    assert chart is None and table.empty


def test_examples_load_their_record_and_result():
    """I check loading an example fills the form and scores it."""
    result = app.load_example("Declined example")
    assert list(result[:len(INPUT_COLUMNS)]) == values_for(FINAL_EXAMPLES["Declined example"])
    assert result[len(INPUT_COLUMNS)] == "59.16%"


def test_live_scoring_does_not_read_csv_or_refit_the_model(monkeypatch):
    """I check scoring an application never reads a data file or refits the model."""
    from interpret.glassbox import ExplainableBoostingClassifier

    def refuse(*args, **kwargs):
        """I make the test fail if live scoring reads data or refits."""
        raise AssertionError("Live scoring must not read applicant datasets or refit the credit model.")

    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(ExplainableBoostingClassifier, "fit", refuse)
    result = app.check(*values_for(FINAL_EXAMPLES["Declined example"]))
    assert result[0] == "59.16%"
    assert np.isfinite(result[5]["contribution"]).all()


def test_missing_model_clears_every_result(monkeypatch):
    """I check a missing model file gives a fix-it message and blanks every output."""
    def missing():
        """This pretends the model file is missing."""
        raise FileNotFoundError("Missing model")

    monkeypatch.setattr(app, "load_final_model", missing)
    risk, decision, notice, technical, chart, table = app.check(*values_for(FINAL_EXAMPLES["Declined example"]))
    assert risk == notice == "" and "unavailable" in decision
    assert chart is None and table.empty


def test_app_runs_without_shap_or_lime_in_a_fresh_process():
    # A fresh process checks import-time dependencies as well as the scoring path.
    """I check the app starts and scores without SHAP or LIME installed, since the EBM explains itself."""
    script = textwrap.dedent("""
        import importlib.abc
        import json
        import sys

        class NoPostHocExplainers(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"shap", "lime"}:
                    raise ImportError("The selected model explains itself without SHAP or LIME")
                return None

        sys.meta_path.insert(0, NoPostHocExplainers())
        import app
        from src.model.assess_final import FINAL_EXAMPLES
        from src.core.preprocessing import INPUT_COLUMNS
        record = FINAL_EXAMPLES["Declined example"]
        result = app.check(*(record[name] for name in INPUT_COLUMNS))
        assert result[1].startswith("Declined")
        print(json.dumps({"risk": result[0], "terms": len(result[5])}))
    """)
    completed = subprocess.run([sys.executable, "-B", "-c", script], cwd=Path(app.__file__).resolve().parent,
                               capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == {"risk": "59.16%", "terms": 48}
