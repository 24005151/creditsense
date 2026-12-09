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
from src.model.predict_applicant import FORM_LIMITS, _prepare_record
from src.model.application_policy import application_decision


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


def test_native_baseline_is_the_mean_fitted_development_log_odds():
    """I check the centred terms and baseline without inventing an average applicant."""
    data = pd.read_csv(PROCESSED_DIR / "train.csv")
    model = load_final_model()
    contributions = model.named_steps["model"].eval_terms(
        model.named_steps["preprocessing"].transform(select_model_inputs(data)))
    assert np.abs(np.asarray(contributions).mean(axis=0)).max() < 1e-9
    transformed = model.named_steps["preprocessing"].transform(select_model_inputs(data))
    mean_log_odds = model.named_steps["model"].decision_function(transformed).mean()
    assert float(np.ravel(model.named_steps["model"].intercept_)[0]) == pytest.approx(mean_log_odds, abs=1e-9)


def test_declined_notice_has_no_scores_probabilities_or_field_names():
    """I check the declined notice has no percentages, scores, technical words or field names."""
    notice = assess(FINAL_EXAMPLES["Declined example"])["notice"]
    assert notice.startswith("Your application to borrow")
    assert "is declined in this demonstration" in notice
    assert not re.search(r"\b(?:staff|pending)\b", notice, flags=re.IGNORECASE)
    assert "%" not in notice
    lowered = notice.lower()
    for word in TECHNICAL_WORDS:
        assert word not in lowered, word
    assert not re.search(r"\b[a-z]+_[a-z_]+\b", notice), "A raw field name reached the notice."


def test_only_a_declined_notice_offers_a_person_review_and_it_promises_no_staff_contact():
    """The guidance asks the notice to say a declined applicant can ask a person to review the decision."""
    declined = assess(FINAL_EXAMPLES["Declined example"])["notice"]
    approved = assess(FINAL_EXAMPLES["Approved example"])["notice"]
    assert "ask for a person to review this decision" in declined
    assert "review this decision" not in approved
    assert not re.search(r"\b(?:staff|pending)\b", declined, flags=re.IGNORECASE)


def test_declined_notice_offers_correction_and_changes_that_pass_both_checks():
    """I check suggested changes pass both the score and the separate repayment guard."""
    record = FINAL_EXAMPLES["Declined example"]
    result = assess(record)
    assert "information you entered is wrong" in result["notice"]
    assert "not a promise" in result["notice"]
    assert result["changes"]
    for change in result["changes"]:
        revised = {**record, change["input"]: change["value"]}
        risk = rescore(revised)
        assert risk < CUTOFF
        assert application_decision(revised, risk, CUTOFF)["application_status"] == "Approved"
        if change["input"] in {"loan_amount_gbp", "existing_debt_gbp"}:
            next_amount = {**record, change["input"]: change["value"] + STEP_GBP}
            next_risk = rescore(next_amount)
            assert application_decision(next_amount, next_risk, CUTOFF)["application_status"] == "Declined"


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


def test_approved_application_explains_its_protective_factors_in_plain_words():
    """Approval needs an explanation too; adverse terms cannot be listed as protective."""
    result = assess(FINAL_EXAMPLES["Approved example"])
    assert not result["declined"] and result["changes"] == []
    negative = result["reasons"].loc[result["reasons"]["contribution"] < -1e-12].sort_values("contribution")
    assert result["reference_reasons"] == list(negative.head(3)["reason"])
    assert result["notice_reasons"] == result["stable_reasons"]
    assert result["notice_reasons"], "The saved approval example has stable protective reasons to explain."
    assert result["notice"].startswith("Your application to borrow")
    assert "is approved in this demonstration" in result["notice"]
    words = _reason_words(_prepare_record(FINAL_EXAMPLES["Approved example"]).iloc[0])
    for name in result["notice_reasons"]:
        assert f"- {words[name]}." in result["notice"]
    assert "staff" not in result["notice"].lower()
    # An approval must not read as an affordability promise.
    assert "does not fully check whether you can afford the loan" in result["notice"]
    assert "We will contact you" not in result["notice"]
    assert "%" not in result["notice"]
    assert all(word not in result["notice"].lower() for word in TECHNICAL_WORDS)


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
    assert top_reasons(grouped, direction=-1) == [("b",), ("d", "c", "b")]
    model = load_final_model()
    frame = _prepare_record(FINAL_EXAMPLES["Declined example"])
    total = grouped_contributions(model, frame).to_numpy().sum()
    assert total == pytest.approx(assess(FINAL_EXAMPLES["Declined example"])["contributions"]["contribution"].sum())


def test_actual_shap_and_native_calculations_agree_for_the_selected_model():
    result = assess(FINAL_EXAMPLES["Development false flag"])
    assert result["shap"]["background_rows"] == 4800
    assert result["shap"]["baseline"] + result["shap_contributions"]["contribution"].sum() == pytest.approx(
        result["log_odds"], abs=1e-9)
    assert np.allclose(result["shap_contributions"]["contribution"], result["contributions"]["contribution"], atol=1e-9)
    assert result["probability"] == pytest.approx(0.5553563768215575, abs=1e-12)


def test_former_review_example_now_gets_a_binary_decision_without_altering_its_score():
    result = assess(FINAL_EXAMPLES["Development false flag"])
    assert result["declined"] and result["model_decision"] == "Declined"
    assert result["application_status"] == "Declined" and result["model_declined"]
    assert not result["requires_review"] and not result["review_reasons"]
    assert "is declined in this demonstration" in result["notice"]
    assert result["probability"] == pytest.approx(0.5553563768215575, abs=1e-12)


@pytest.mark.parametrize("term,expected_probability", [(12, 0.18807852472847078), (72, 0.12698113551393553)])
def test_million_pound_request_with_thirteen_thousand_income_is_declined_for_the_actual_rule(term, expected_probability):
    record = dict(FINAL_EXAMPLES["Approved example"], num_dependents=0, months_in_current_job=120,
                  annual_income_gbp=13000, monthly_expenses_gbp=500, existing_debt_gbp=0,
                  num_existing_credit_lines=1, num_late_payments_24m=0, savings_balance_gbp=1000,
                  loan_amount_gbp=1000000, loan_term_months=term, previous_application_declined="No",
                  employment_status="Permanent", credit_history="All paid on time",
                  checking_account_status="500 GBP or more")
    result = assess(record)
    assert result["probability"] == pytest.approx(expected_probability, abs=1e-12)
    assert result["model_decision"] == "Approved" and not result["model_declined"]
    assert result["application_status"] == "Declined" and result["declined"]
    assert result["decision_reasons"] == ["principal_reaches_income", "outside_development_range"]
    assert result["notice_reasons"] == []
    assert "would take all of your income or more" in result["notice"]
    assert "the amount you asked to borrow is above £45,000" in result["notice"]
    assert "These parts of your application supported" not in result["notice"]
    assert "before any interest or fees" in result["notice"]
    assert result["changes"] == [], "Do not suggest personal-looking alternatives outside development support."
    assert any("£800–£45,000" in warning for warning in result["support_warnings"])
    for change in result["changes"]:
        revised = {**record, change["input"]: change["value"]}
        assert application_decision(revised, rescore(revised), CUTOFF)["application_status"] == "Approved"


def test_absurd_amounts_are_refused_and_amounts_at_the_form_limits_stay_finite():
    """I check a £10^308 loan is refused with a plain message, and the largest accepted amounts still score safely."""
    absurd = dict(FINAL_EXAMPLES["Approved example"], annual_income_gbp=1e307,
                  monthly_expenses_gbp=0, loan_amount_gbp=1e308, loan_term_months=72)
    with pytest.raises(ValueError, match="must be no more than £10,000,000"):
        assess(absurd)
    record = dict(absurd, annual_income_gbp=FORM_LIMITS["annual_income_gbp"], loan_amount_gbp=FORM_LIMITS["loan_amount_gbp"])
    result = assess(record)
    assert result["application_status"] == "Declined"
    assert "outside_development_range" in result["decision_reasons"]
    assert "£10,000,000 over 72 months" in result["notice"]
    assert np.isfinite(result["probability"])
    for change in result["changes"]:
        assert np.isfinite(change["risk"])
        if isinstance(change["value"], (int, float)):
            assert np.isfinite(change["value"])


def test_seed_disagreement_is_descriptive_and_does_not_change_the_saved_prediction():
    record = FINAL_EXAMPLES["Approved example"]
    changed = deepcopy(load_final_model())
    changed.named_steps["model"].intercept_ += 20
    result = assess(record, seed_models={43: changed})
    assert not result["declined"] and result["application_status"] == "Approved"
    assert not result["seed_sensitivity"]["decision_agreement"]
    assert result["seed_sensitivity"]["model_count"] == 2
    assert result["seed_sensitivity"]["minimum"] == result["probability"]
    assert result["seed_sensitivity"]["maximum"] > result["cutoff"]


def test_model_only_false_flag_is_declined_by_the_model_while_passing_the_repayment_guard():
    """I check APP-005602, which has no recorded default, is declined by the model and not by the guard."""
    result = assess(FINAL_EXAMPLES["Model-only false flag (APP-005602)"])
    assert result["model_declined"] and result["declined"]
    assert result["repayment_guard"]["passes_guard"]
    assert result["decision_reasons"] == ["model_risk_at_or_above_cutoff"]
    assert result["probability"] == pytest.approx(0.6058194950157041, abs=1e-9)


def test_an_unusual_combination_is_declined_with_wording_that_a_person_would_assess_it():
    """I check an unemployed applicant declaring £32,000 gets a plain notice saying a real lender would pass it to a person."""
    result = assess(dict(FINAL_EXAMPLES["Approved example"], employment_status="Unemployed", months_in_current_job=0))
    assert result["model_decision"] == "Approved" and result["application_status"] == "Declined"
    assert "unusual_for_employment_status" in result["decision_reasons"]
    assert "no unemployed applicant in the data it was built on declared a yearly income like yours (£32,000)" in result["notice"]
    assert "A real lender would pass an application like this to a person to assess" in result["notice"]
    assert "These parts of your application supported" not in result["notice"]


def test_a_loan_unusual_for_employment_names_the_data_it_was_built_on():
    """I check the notice says which data it means when only the loan is unusual for the applicant's employment."""
    result = assess(dict(FINAL_EXAMPLES["Approved example"], employment_status="Unemployed", months_in_current_job=0,
                         annual_income_gbp=20000, loan_amount_gbp=20000))
    assert result["application_status"] == "Declined"
    assert "no unemployed applicant in the data it was built on asked to borrow more than £10,200" in result["notice"]
    assert "that data" not in result["notice"]
    assert "applications like the ones it learned from" in result["notice"]


def test_form_limits_are_far_above_every_development_value():
    """I check each upper limit is at least twice the largest development value, so no real-looking application is refused."""
    development = pd.read_csv(PROCESSED_DIR / "train.csv")
    for column, limit in FORM_LIMITS.items():
        assert development[column].max() * 2 < limit, column

