"""I use these tests to make sure the selected model's explanations are exact and its notice follows the guidance."""

from copy import deepcopy
import re

import numpy as np
import pandas as pd
import pytest

from src.core.config import PROCESSED_DIR
from src.core.preprocessing import select_model_inputs
from src.explain.what_if import STEP_GBP
from src.model.assess_final import (
    FINAL_EXAMPLES, GROUPS, _reason_words, assess, grouped_contributions, reason_group, top_reasons,
)
from src.model.final_model import input_names, load_final_model, load_final_policy
from src.model.predict_applicant import _prepare_record


CUTOFF = load_final_policy()["cutoff"]
# Words that belong in the technical view, not in a notice an applicant receives.
TECHNICAL_WORDS = ["probability", "score", "model", "log-odds", "cutoff", "risk", "shap", "contribution",
                   "baseline", "development", "algorithm", "percent"]


def rescore(record, **changes):
    """I score the record again with some fields changed."""
    return float(load_final_model().predict_proba(_prepare_record({**record, **changes}))[0, 1])


def test_baseline_plus_contributions_reproduces_the_score_exactly():
    """I check the baseline plus the contributions gives exactly the model's own score."""
    result = assess(FINAL_EXAMPLES["Declined example"])
    model = load_final_model()
    transformed = model.named_steps["preprocessing"].transform(_prepare_record(FINAL_EXAMPLES["Declined example"]))
    assert result["baseline"] + result["contributions"]["contribution"].sum() == pytest.approx(
        float(np.ravel(model.named_steps["model"].decision_function(transformed))[0]), abs=1e-12)
    assert result["probability"] == pytest.approx(1 / (1 + np.exp(-result["log_odds"])), abs=1e-12)
    assert len(result["contributions"]) == 48


def test_baseline_is_the_average_development_applicant():
    """I check the contributions average zero over the development data, so the baseline is the average applicant."""
    data = pd.read_csv(PROCESSED_DIR / "train.csv")
    model = load_final_model()
    contributions = model.named_steps["model"].eval_terms(
        model.named_steps["preprocessing"].transform(select_model_inputs(data)))
    assert np.abs(np.asarray(contributions).mean(axis=0)).max() < 1e-9


def test_declined_notice_has_no_scores_probabilities_or_field_names():
    """I check the declined notice has no percentages, scores, technical words or field names."""
    notice = assess(FINAL_EXAMPLES["Declined example"])["notice"]
    assert notice.startswith("We are sorry, but we cannot approve")
    assert "%" not in notice
    lowered = notice.lower()
    for word in TECHNICAL_WORDS:
        assert word not in lowered, word
    assert not re.search(r"\b[a-z]+_[a-z_]+\b", notice), "A raw field name reached the notice."


def test_declined_notice_offers_review_correction_and_checked_changes():
    """I check the notice offers review and correction, and each suggested change really leads to approval."""
    record = FINAL_EXAMPLES["Declined example"]
    result = assess(record)
    assert "ask for a member of our staff to review this decision" in result["notice"]
    assert "information in your application is wrong" in result["notice"]
    assert "not a promise" in result["notice"]
    assert result["changes"]
    for change in result["changes"]:
        assert rescore(record, **{change["input"]: change["value"]}) < CUTOFF
        if change["input"] in {"loan_amount_gbp", "existing_debt_gbp"}:
            assert rescore(record, **{change["input"]: change["value"] + STEP_GBP}) >= CUTOFF


def test_notice_reasons_are_the_largest_positive_groups_that_every_seed_agrees_on():
    """I check the notice reasons are the largest risk-raising groups that every seed refit agrees on."""
    record = FINAL_EXAMPLES["Declined example"]
    result = assess(record)
    largest = list(result["reasons"].loc[result["reasons"]["contribution"] > 0].head(3)["reason"])
    assert result["reference_reasons"] == largest
    assert set(result["stable_reasons"]) <= set(largest)
    words = _reason_words(_prepare_record(record).iloc[0])
    for reason in result["stable_reasons"]:
        assert f"- {words[reason]}." in result["notice"]


def test_a_reason_one_seed_disagrees_with_is_left_out_of_the_notice():
    """I check a reason that one seed refit disagrees with is left out of the notice."""
    record = FINAL_EXAMPLES["Declined example"]
    reference = assess(record)
    top = reference["reference_reasons"][0]
    disagreeing = deepcopy(load_final_model())
    for index, name in enumerate(input_names(disagreeing)):
        if reason_group(name) == top:
            disagreeing.named_steps["model"].term_scores_[index][:] = 0
    result = assess(record, seed_models={43: load_final_model(), 44: disagreeing})
    assert top not in result["stable_reasons"] and top in result["unstable_reasons"]
    words = _reason_words(_prepare_record(record).iloc[0])
    assert words[top] not in result["notice"]


def test_approved_application_gets_no_reasons_or_review_section():
    """I check an approved application gets a short notice with no reasons or review section."""
    result = assess(FINAL_EXAMPLES["Approved example"])
    assert not result["declined"] and result["changes"] == [] and result["notice_reasons"] == []
    assert result["notice"].startswith("Your application to borrow")
    assert "review this decision" not in result["notice"]


def test_missing_savings_is_explained_in_plain_words():
    """I check a blank savings balance is explained in plain words, without technical terms."""
    record = dict(FINAL_EXAMPLES["Declined example"], savings_balance_gbp=None)
    result = assess(record)
    assert any("You did not give your savings balance" in note for note in result["filled"])
    assert "median" not in result["notice"].lower()


def test_every_input_has_a_reason_group_and_everyday_wording():
    """I check every model input belongs to a reason group that has everyday wording."""
    words = _reason_words(_prepare_record(FINAL_EXAMPLES["Declined example"]).iloc[0])
    groups = {reason_group(name) for name in input_names(load_final_model())}
    assert groups <= set(words)
    assert set(GROUPS.values()) | {"Repayment history"} == groups


def test_grouping_and_top_reasons_keep_only_positive_groups_in_order():
    """I check only risk-raising groups become reasons, largest first."""
    grouped = pd.DataFrame([[0.5, -0.2, 0.1, 0.3], [-0.1, -0.2, -0.3, -0.4]], columns=list("abcd"))
    assert top_reasons(grouped) == [("a", "d", "c"), ()]
    model = load_final_model()
    frame = _prepare_record(FINAL_EXAMPLES["Declined example"])
    total = grouped_contributions(model, frame).to_numpy().sum()
    assert total == pytest.approx(assess(FINAL_EXAMPLES["Declined example"])["contributions"]["contribution"].sum())
