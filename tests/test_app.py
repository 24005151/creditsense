"""Checks for the applicant flow and cleared results after invalid input."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pandas as pd
import numpy as np

import app
from src.model.predict_applicant import FICTIONAL_APPLICANTS
from src.core.preprocessing import INPUT_COLUMNS


def values_for(example):
    return [example[column] for column in INPUT_COLUMNS]


def test_app_scores_both_fictional_examples_with_the_saved_model():
    flagged = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]))
    lower = app.check(*values_for(FICTIONAL_APPLICANTS["Lower-score example"]))
    assert len(flagged) == len(lower) == 8
    assert "58.45" in flagged[0]
    assert "43.27" in lower[0]
    assert flagged[1] != lower[1]
    assert isinstance(flagged[3], pd.DataFrame)
    assert len(flagged[3]) == 47
    assert flagged[2] and flagged[4]
    assert lower[2] and lower[4]
    assert "SHAP" in flagged[5]
    assert len(flagged[6]) == 47
    assert len(flagged[7]) == 10


def test_invalid_application_clears_previous_results_and_next_application_recovers():
    application = deepcopy(FICTIONAL_APPLICANTS["Flagged example"])
    assert "58.45" in app.check(*values_for(application))[0]
    application["annual_income_gbp"] = 0
    risk, decision, technical, terms, notice, summary, shap_terms, bars = app.check(*values_for(application))
    assert risk == notice == ""
    assert decision.startswith("Please check the application")
    assert technical
    assert isinstance(terms, pd.DataFrame) and terms.empty
    assert summary == ""
    assert shap_terms.empty and bars.empty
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
        (control._id, "input") for control in [*app.inputs, app.cutoff_choice]
    }
    assert clear_event["api_visibility"] == "private"
    risk, decision, technical, terms, notice, summary, shap_terms, bars = app.clear_result()
    assert risk == technical == notice == ""
    assert "calculate" in decision.lower()
    assert isinstance(terms, pd.DataFrame) and terms.empty
    assert summary == "" and shap_terms.empty and bars.empty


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
    risk, decision, technical, terms, notice, summary, shap_terms, bars = app.check(*values_for(application))
    assert risk == notice == ""
    assert "Loan term in months" in decision
    assert "12, 24, 36, 48, 60 or 72" in decision
    assert terms.empty
    assert summary == "" and shap_terms.empty and bars.empty


def test_policy_changes_a_boundary_flag_without_changing_score_or_explanation():
    from src.core.config import ROOT
    record = pd.read_csv(ROOT / "reports" / "11_failure_case" / "failure_case_inputs.csv").iloc[0].to_dict()
    candidate = app.check(*values_for(record), app.CANDIDATE_POLICY)
    reference = app.check(*values_for(record), app.REFERENCE_POLICY)
    assert candidate[0] == reference[0] == "51.02%"
    assert candidate[1].startswith("Below")
    assert reference[1].startswith("Flagged")
    assert "55.75%" in candidate[4]
    assert "50.00%" in reference[4]
    pd.testing.assert_frame_equal(candidate[3], reference[3])
    pd.testing.assert_frame_equal(candidate[6], reference[6])


def test_live_scoring_does_not_read_csv_or_refit_the_credit_model(monkeypatch):
    from sklearn.linear_model import LogisticRegression
    from src.model.predict_applicant import load_pipeline

    def refuse(*args, **kwargs):
        raise AssertionError("Live scoring must not read applicant datasets or refit the credit model.")

    load_pipeline.cache_clear()
    app.load_app_reference.cache_clear()
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(LogisticRegression, "fit", refuse)
    result = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]))
    assert result[0] == "58.45%"
    assert len(result[6]) == 47
    assert np.isfinite(result[6]["shap_value"]).all()


def test_unknown_policy_clears_every_explanation_output():
    result = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]), "Unknown cutoff")
    assert result[0] == result[4] == result[5] == ""
    assert result[3].empty and result[6].empty and result[7].empty


def test_missing_shap_artifact_clears_every_result(monkeypatch):
    def missing():
        raise FileNotFoundError("Missing reference")

    monkeypatch.setattr(app, "load_app_reference", missing)
    result = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]))
    assert result[0] == result[4] == result[5] == ""
    assert result[3].empty and result[6].empty and result[7].empty
    assert "unavailable" in result[1]


def test_shap_notice_uses_positive_grouped_shap_reasons():
    result = app.check(*values_for(FICTIONAL_APPLICANTS["Flagged example"]))
    assert "development reference" in result[4]
    assert "past delays" in result[4]
    assert "existing debt" in result[4]
    assert "previous-decline" in result[4]
    assert "overdrawn" not in result[4]
    assert "Notice SHAP reason totals" in result[2]


def test_examples_use_the_selected_cutoff_and_return_all_outputs():
    result = app.load_example("Flagged example", app.REFERENCE_POLICY)
    assert len(result) == len(INPUT_COLUMNS) + 8
    assert "50.00%" in result[len(INPUT_COLUMNS) + 4]


def test_shap_chart_keeps_the_signed_numeric_axis_in_ascending_order():
    config = app.shap_chart.get_config()
    assert config["x"] == "shap_value"
    assert config["sort"] is None
    assert config["color_map"]["Raises score"] != config["color_map"]["Lowers score"]


def test_app_displays_the_saved_model_risk_and_matching_shap_notice():
    from src.model.predict_applicant import assess_applicant
    record = FICTIONAL_APPLICANTS["Flagged example"]
    exact = assess_applicant(
        record, cutoff=app.POLICY["cutoff"], shap_reference=app.load_app_reference(),
    )
    result = app.check(*values_for(record))
    assert result[0] == f"{exact['probability']:.2%}"
    assert result[1].startswith("Flagged")
    assert result[4] == exact["notice"]
    pd.testing.assert_frame_equal(result[6], exact["shap"]["values"])


def test_app_runs_without_lime_or_its_reference_and_does_not_fit_a_surrogate():
    # A fresh process checks import-time dependencies as well as the scoring path.
    script = textwrap.dedent("""
        import importlib.abc
        import json
        from pathlib import Path
        import sys

        class NoLime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "lime" or fullname.startswith("lime."):
                    raise ImportError("LIME is not installed for this app check")
                if fullname in {"src.explain.explain_lime", "src.explain.compare_explanations"}:
                    raise ImportError("The live app must not depend on offline comparisons")
                return None

        sys.meta_path.insert(0, NoLime())
        original_open = Path.open
        def without_lime_reference(self, *args, **kwargs):
            if self.name == "logistic_baseline_lime_reference.json":
                raise FileNotFoundError("The optional LIME reference is absent")
            return original_open(self, *args, **kwargs)
        Path.open = without_lime_reference

        from sklearn.linear_model import LogisticRegression, Ridge
        def refuse_fit(*args, **kwargs):
            raise AssertionError("Live SHAP scoring must not fit a predictor or local surrogate")
        LogisticRegression.fit = refuse_fit
        Ridge.fit = refuse_fit

        import app
        from src.model.predict_applicant import FICTIONAL_APPLICANTS
        from src.core.preprocessing import INPUT_COLUMNS
        record = FICTIONAL_APPLICANTS["Flagged example"]
        result = app.check(*(record[name] for name in INPUT_COLUMNS))
        assert result[0] == "58.45%"
        assert result[1].startswith("Flagged")
        assert len(result) == 8 and len(result[6]) == 47
        assert "development reference" in result[4]
        assert "src.explain.explain_lime" not in sys.modules
        assert "src.explain.compare_explanations" not in sys.modules
        print(json.dumps({"risk": result[0], "shap_terms": len(result[6])}))
    """)
    completed = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=Path(app.__file__).resolve().parent,
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result == {"risk": "58.45%", "shap_terms": 47}
