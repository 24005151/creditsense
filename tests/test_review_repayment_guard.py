"""I check the before-and-after audit of the repayment guard, and that the app reads an audit of this exact version."""
from hashlib import sha256
import json

import pandas as pd
import pytest

from src.core.config import ROOT, TARGET
from src.model.assess_final import FINAL_EXAMPLES
from src.studies.review_repayment_guard import REPORT_DIR, calculate, main


def test_in_range_records_show_the_guard_adds_nothing_while_the_broad_rule_adds_declines():
    """I check four invented in-range records: only the broad rule declines the high-expense pair the model approves."""
    base = dict(FINAL_EXAMPLES["Approved example"], annual_income_gbp=12000, monthly_expenses_gbp=100,
                loan_amount_gbp=1200, loan_term_months=12, age_years=40, sex="Female", marital_status="Single",
                residency_status="UK Citizen", housing_status="Renting")
    rows = [dict(base, probability=.8, **{TARGET: 1}),
            dict(base, probability=.1, **{TARGET: 0}),
            dict(base, probability=.1, monthly_expenses_gbp=950, **{TARGET: 0}),
            dict(base, probability=.1, monthly_expenses_gbp=950, **{TARGET: 1})]
    summary, groups, intersections = calculate(pd.DataFrame(rows), .55)
    assert (summary["model_only"]["tp"], summary["model_only"]["fp"]) == (1, 0)
    assert (summary["broad_rule_27_nov"]["tp"], summary["broad_rule_27_nov"]["fp"]) == (2, 1)
    assert summary["broad_rule_27_nov"]["extra_declines"] == 2
    assert summary["repayment_guard"] == {**summary["model_only"], "extra_declines": 0}
    assert set(groups.policy) == {"model_only", "broad_rule_27_nov", "repayment_guard"}
    assert intersections.small_group.all()


def test_reserved_path_is_rejected_before_any_csv_is_read(monkeypatch, tmp_path):
    """I check the audit refuses the reserved split before opening any data."""
    def refuse(*args, **kwargs):
        raise AssertionError("A reserved input must be refused before opening data.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    with pytest.raises(ValueError):
        main(tmp_path / "test.csv")


def test_saved_audit_belongs_to_this_policy_and_model_and_matches_the_model_alone():
    """I check the saved audit the app shows was made from the current policy file and model, without the reserved split."""
    saved = json.loads((REPORT_DIR / "repayment_guard.json").read_text())
    assert saved["application_policy_sha256"] == sha256((ROOT / "src/model/application_policy.py").read_bytes()).hexdigest()
    assert saved["model_sha256"] == sha256((ROOT / "models/ebm_final.joblib").read_bytes()).hexdigest()
    assert saved["test_set_used"] is False and saved["predictor_refitted"] is False
    model, broad, guard = (saved["policies"][name] for name in ("model_only", "broad_rule_27_nov", "repayment_guard"))
    assert (model["tp"], model["fp"]) == (guard["tp"], guard["fp"]) == (511, 178)
    assert (broad["tp"], broad["fp"]) == (810, 704)
    assert guard["extra_declines"] == 0
    assert all(case["application_status"] == "Declined" for case in saved["stress_cases"])
