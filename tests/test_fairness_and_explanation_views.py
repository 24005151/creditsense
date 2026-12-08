"""I check the 8 December additions to the app: the fuller fairness table and overview, the model's own curves, the
notice saying the result was automatic, and the technical summary in labelled sections."""

import json

import gradio as gr
import pytest

import app
from src.core.config import ROOT
from src.core.preprocessing import INPUT_COLUMNS
from src.model.assess_final import FINAL_EXAMPLES, assess, technical_summary

AUTOMATIC = "This result was produced automatically by a computer system from the information you entered."
TECHNICAL_WORDS = ["probability", "score", "model", "log-odds", "cutoff", "risk", "shap", "contribution",
                   "baseline", "development", "algorithm", "percent"]


def test_group_table_gives_every_measure_the_guidance_asks_for_with_plain_names():
    """I check size, default rate, decline rate, false-flag rate and missed-default rate, with readable attribute names."""
    table = app.application_policy_group_table()
    for column in ["Applicants", "Default rate", "Decline rate", "False flags / non-defaults",
                   "False-flag rate (95% interval)", "Missed defaults / defaults", "Missed-default rate"]:
        assert column in table
    assert set(table["Audit attribute"]) == {"Age band", "Sex", "Marital status", "Residency", "Housing"}
    saved = {(r["attribute"], r["group"]): r for r in app.application_policy_evidence()["groups"] if r["policy"] == "repayment_guard"}
    renters = table[(table["Audit attribute"] == "Housing") & (table["Group"] == "Renting")].iloc[0]
    row = saved[("housing_status", "Renting")]
    assert renters["Default rate"] == f"{row['defaults'] / row['applicants']:.1%}"
    assert renters["Decline rate"] == f"{row['declines'] / row['applicants']:.1%}"
    assert renters["Missed-default rate"] == f"{row['fn'] / row['defaults']:.1%}"


def test_fairness_overview_matches_the_saved_studies():
    """I check the overview's numbers come from the guard audit, the frozen evaluation and the proxy check."""
    text = app.fairness_overview()
    gaps = app.application_policy_evidence()["gaps_percentage_points"]
    assert f"{gaps['broad_rule_27_nov']['renting_minus_mortgage']:.2f}" == "33.10" and "33.10 points" in text
    assert f"{gaps['repayment_guard']['renting_minus_mortgage']:.2f} points" in text
    reserved = json.loads((ROOT / "reports" / "19_final_test" / "metrics.json").read_text())["selected_group_gaps"]
    housing = next(g for g in reserved if g["attribute"] == "housing_status" and g["metric"] == "false_positive_rate")
    assert f"{housing['difference'] * 100:+.2f} points" in text and "+8.25" in text
    assert "0.876" in text
    assert "predictive equality" in text and "demographic parity" in text


def test_the_models_own_curves_are_shown_in_the_technical_tab():
    """I check the curves figure exists and the app shows it as an image."""
    assert app.CURVES_PATH.is_file()
    images = [block for block in app.demo.blocks.values()
              if isinstance(block, gr.Image) and block.label == "Six learned EBM terms"]
    assert len(images) == 1


@pytest.mark.parametrize("record", [
    FINAL_EXAMPLES["Approved example"],
    FINAL_EXAMPLES["Model-only false flag (APP-005602)"],
    {**FINAL_EXAMPLES["Model-only false flag (APP-005602)"], "annual_income_gbp": 13000, "loan_amount_gbp": 1_000_000},
], ids=["approved", "model decline", "guard decline"])
def test_every_notice_says_the_result_was_automatic_without_technical_words(record):
    """I check approvals, model declines and guard declines all say the result was automatic, in plain words."""
    notice = assess(record)["notice"]
    assert notice.splitlines()[1] == AUTOMATIC
    assert all(word not in notice.lower() for word in TECHNICAL_WORDS)


def test_technical_summary_is_in_labelled_sections_and_keeps_the_reconstruction():
    """I check the summary's sections appear in order and the score still rebuilds from the baseline."""
    result = app._assess_values([FINAL_EXAMPLES["Model-only false flag (APP-005602)"][c] for c in INPUT_COLUMNS])
    text = technical_summary(result)
    headings = ["SCORE", "EXACT EXPLANATION (LIVE SHAP)", "REASONS USED IN THE NOTICE",
                "REPAYMENT GUARD (SEPARATE FROM THE MODEL)", "INPUT RANGE", "LIMITS"]
    positions = [text.index(h) for h in headings]
    assert positions == sorted(positions)
    assert "- Baseline plus 48 contributions (+1.906842) equals +0.429773 log-odds = 60.5819%." in text
    assert text.rstrip().endswith("Application status: Declined.")
