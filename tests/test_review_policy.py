"""I check the referral boundaries and the separation between model and staff decisions."""

from copy import deepcopy

import pytest

from src.model.review_policy import PENDING_NOTICE, review_application, reviewed_application


@pytest.mark.parametrize("probability,employment,required,status", [
    (0.549, "Permanent", False, "Approved"),
    (0.55, "Permanent", True, "Awaiting staff review"),
    (0.65 - 1e-9, "Permanent", True, "Awaiting staff review"),
    (0.65, "Permanent", False, "Declined"),
    (0.90, "Unemployed", True, "Awaiting staff review"),
    (0.90, "Zero-hours", True, "Awaiting staff review"),
    (0.54, "Unemployed", False, "Approved"),
])
def test_review_boundaries(probability, employment, required, status):
    result = review_application({"employment_status": employment}, probability, 0.55)
    assert result["requires_review"] is required and result["application_status"] == status
    assert result["review_completed"] is False and result["staff_outcome"] is None


def test_overlapping_referral_reasons_do_not_create_two_applications():
    result = review_application({"employment_status": "Unemployed"}, 0.60, 0.55)
    assert result["requires_review"] and len(result["review_reasons"]) == 2


@pytest.mark.parametrize("probability,cutoff", [(float("nan"), 0.55), (float("inf"), 0.55), (-0.1, 0.55),
                                                    (1.1, 0.55), (True, 0.55), (0.6, 0), (0.6, 1), (0.6, float("nan"))])
def test_invalid_scores_are_refused(probability, cutoff):
    with pytest.raises(ValueError):
        review_application({}, probability, cutoff)


def pending_result():
    return {**review_application({"employment_status": "Permanent"}, 0.6, 0.55),
            "probability": 0.6, "declined": True, "model_decision": "Declined", "notice": PENDING_NOTICE,
            "draft_decline_notice": "We cannot approve your application because of the reasons below."}


@pytest.mark.parametrize("outcome,status", [("Approve", "Approved"), ("Decline", "Declined")])
def test_manual_review_changes_workflow_but_preserves_the_model(outcome, status):
    original = pending_result()
    before = deepcopy(original)
    result = reviewed_application(original, outcome, "Checked the supplied information with the applicant.")
    assert original == before
    assert result["application_status"] == result["staff_outcome"] == status
    assert result["review_completed"] and result["review_state"] == "Completed"
    assert result["probability"] == 0.6 and result["declined"] is True and result["model_decision"] == "Declined"
    assert "score" not in result["notice"].lower() and "%" not in result["notice"]


@pytest.mark.parametrize("reason", ["", "   ", None])
def test_staff_cannot_finalise_without_a_reason(reason):
    with pytest.raises(ValueError, match="staff reason"):
        reviewed_application(pending_result(), "Approve", reason)


def test_pending_review_is_not_a_final_decision():
    result = reviewed_application(pending_result(), "Keep pending", "")
    assert result["application_status"] == "Awaiting staff review" and not result["review_completed"]
    assert result["notice"] == PENDING_NOTICE and result["staff_outcome"] is None
    with pytest.raises(ValueError, match="not been referred"):
        reviewed_application(review_application({}, 0.3, 0.55), "Approve", "Checked")
