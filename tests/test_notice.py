"""I use these tests to make sure the applicant notice matches the model and that its suggested changes hold."""

from copy import deepcopy

import pytest

from src.explain.explain_shap import load_reference
from src.explain.what_if import ACTIONABLE_INPUTS, LOAN_AMOUNT_FLOOR, STEP_GBP, actionable_changes
from src.model.app_policy import load_app_policy
from src.model.predict_applicant import (
    FICTIONAL_APPLICANTS, _prepare_record, _reason_descriptions, assess_applicant, load_pipeline,
)


CUTOFF = load_app_policy()["cutoff"]


def rescore(record, column, value):
    """I score the record again with one field changed."""
    changed = dict(record, **{column: value})
    return float(load_pipeline().predict_proba(_prepare_record(changed))[0, 1])


def reason_bullets(notice):
    """This gives me the reason lines from an earlier logistic notice."""
    lines = notice.splitlines()
    return [line[2:] for line in lines[:lines.index("What could change this result")] if line.startswith("- ")]


def change_bullets(notice):
    """This gives me the suggested-change lines from an earlier logistic notice."""
    lines = notice.splitlines()
    return [line[2:] for line in lines[lines.index("What could change this result"):] if line.startswith("- ")]


def test_notice_reasons_are_the_largest_positive_shap_groups_in_order():
    """I check the earlier logistic notice used the largest positive SHAP groups, in order."""
    record = FICTIONAL_APPLICANTS["Flagged example"]
    pipeline = load_pipeline()
    result = assess_applicant(record, cutoff=CUTOFF, shap_reference=load_reference(pipeline))
    shap = result["shap"]
    # The grouped SHAP values must add up to the model's own score before they are used as reasons.
    assert shap["base_value"] + shap["reasons"]["shap_value"].sum() == pytest.approx(result["log_odds"], abs=1e-9)
    expected = shap["reasons"].loc[shap["reasons"]["shap_value"] > 0].nlargest(3, "shap_value")["reason"].tolist()
    descriptions = _reason_descriptions(_prepare_record(record).iloc[0])
    assert reason_bullets(result["notice"]) == [descriptions[name] for name in expected]


def test_each_suggested_change_brings_the_saved_model_below_the_cutoff_and_is_the_smallest_step():
    """I check each suggested change passes the cutoff and one more £100 would not."""
    record = FICTIONAL_APPLICANTS["Flagged example"]
    result = assess_applicant(record, cutoff=CUTOFF)
    assert result["flagged"] and result["changes"]
    assert {change["input"] for change in result["changes"]} <= set(ACTIONABLE_INPUTS)
    for change in result["changes"]:
        assert rescore(record, change["input"], change["value"]) == pytest.approx(change["risk"], abs=1e-12)
        assert change["risk"] < CUTOFF
        if change["input"] in {"loan_amount_gbp", "existing_debt_gbp"}:
            assert change["value"] % STEP_GBP == 0 and change["value"] < record[change["input"]]
            # One more £100 would no longer pass, so the suggestion is not needlessly large.
            assert rescore(record, change["input"], change["value"] + STEP_GBP) >= CUTOFF
        if change["input"] == "loan_amount_gbp":
            assert change["value"] >= LOAN_AMOUNT_FLOOR
    assert change_bullets(result["notice"]) == [change["text"] for change in result["changes"]]


def test_flagged_notice_offers_human_review_and_says_changes_are_not_a_promise():
    """I check the flagged notice offers review and correction and says changes are not a promise."""
    result = assess_applicant(FICTIONAL_APPLICANTS["Flagged example"], cutoff=CUTOFF)
    assert "ask for a member of staff to review this decision" in result["notice"]
    assert "tell us if any information in your application is wrong" in result["notice"]
    assert "not a promise" in result["notice"]


def test_no_change_is_invented_when_no_input_can_move_the_score():
    """I check no change is suggested when none could move the score."""
    pipeline = deepcopy(load_pipeline())
    model = pipeline.named_steps["model"]
    model.coef_[:] = 0
    model.intercept_[:] = 2
    record = FICTIONAL_APPLICANTS["Flagged example"]
    assert actionable_changes(pipeline, _prepare_record(record), CUTOFF) == []
    result = assess_applicant(record, cutoff=CUTOFF, pipeline=pipeline)
    assert result["flagged"] and result["changes"] == []
    assert "No single change" in result["notice"]
    assert "\n- " not in result["notice"]


def test_applications_below_the_cutoff_get_no_change_or_review_section():
    """I check an application below the cutoff gets no changes or review section."""
    result = assess_applicant(FICTIONAL_APPLICANTS["Lower-score example"], cutoff=CUTOFF)
    assert not result["flagged"] and result["changes"] == []
    assert "What could change" not in result["notice"]
    assert "review this decision" not in result["notice"]


def test_guarantor_is_not_suggested_when_one_is_already_recorded():
    """I check a guarantor is not suggested to someone who already has one."""
    record = dict(FICTIONAL_APPLICANTS["Flagged example"], has_guarantor="Yes", existing_debt_gbp=40000)
    result = assess_applicant(record, cutoff=CUTOFF)
    assert result["flagged"]
    assert "has_guarantor" not in {change["input"] for change in result["changes"]}
