"""I separate the model recommendation from the prototype's staff-review workflow."""

from math import isfinite


BAND_WIDTH = 0.10
REVIEW_SEGMENTS = ("Unemployed", "Zero-hours")
PENDING_NOTICE = (
    "A member of our staff needs to review your application before we can give you a final decision.\n\n"
    "If any information in your application is wrong, please tell us so that we can check it."
)


def review_application(record, probability, cutoff):
    """I apply the saved review proposal without changing the predictor or its cut-off."""
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The review policy needs a finite probability between zero and one.")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError("The review policy needs a finite cut-off between zero and one.")
    declined = probability >= cutoff
    reasons = []
    if declined and probability < cutoff + BAND_WIDTH:
        reasons.append("The application is close to the decision cut-off.")
    if declined and record.get("employment_status") in REVIEW_SEGMENTS:
        reasons.append("The employment information needs a staff check.")
    required = bool(reasons)
    return {
        "requires_review": required,
        "review_reasons": reasons,
        "application_status": "Awaiting staff review" if required else "Declined" if declined else "Approved",
        "review_state": "Pending" if required else "Not required",
        "review_completed": False,
        "staff_outcome": None,
        "staff_review_reason": "",
    }


def reviewed_application(result, outcome, reviewer_reason):
    """I record a manual demonstration outcome, keeping the model recommendation intact.

    This returns a new result only. It does not save a review, notify anyone or measure
    whether the staff decision improves predictive outcomes.
    """
    if not result.get("requires_review"):
        raise ValueError("This application has not been referred for staff review.")
    outcomes = {"Approve": "Approved", "Approved": "Approved", "Decline": "Declined", "Declined": "Declined"}
    updated = dict(result)
    if outcome == "Keep pending":
        updated.update(application_status="Awaiting staff review", review_state="Pending", review_completed=False,
                       staff_outcome=None, staff_review_reason="", notice=PENDING_NOTICE)
        return updated
    if outcome not in outcomes:
        raise ValueError("Choose Approve, Decline or Keep pending.")
    if not isinstance(reviewer_reason, str) or not reviewer_reason.strip():
        raise ValueError("A staff reason is required before a final review decision.")
    status = outcomes[outcome]
    if status == "Approved":
        notice = (
            "Following a staff review, your application has passed our credit check. "
            "We will contact you about the next steps."
        )
    else:
        draft = result.get("draft_decline_notice")
        notice = ("A member of staff has reviewed your application.\n\n" + draft) if draft else (
            "Following a staff review, we cannot approve your application.\n\n"
            "If any information in your application is wrong, tell us and we will look at it again. "
            "You can ask a member of staff to explain this decision."
        )
    updated.update(application_status=status, review_state="Completed", review_completed=True,
                   staff_outcome=status, staff_review_reason=reviewer_reason.strip(), notice=notice)
    return updated
