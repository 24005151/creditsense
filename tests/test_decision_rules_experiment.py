"""Checks for the cashflow rule comparison, using small invented records (no real data, no model)."""
import numpy as np
import pandas as pd
import pytest

from experiments.decision_rules import run as decision_run
from experiments.decision_rules.rules import counts, development_range, group_table, rule_flags, rule_table


def frame():
    """Four invented applications: affordable, exactly at the cashflow limit, over it, and outside the range."""
    return pd.DataFrame({
        "application_id": ["A", "B", "C", "D"],
        "annual_income_gbp": [60000, 6502, 24000, 300000],
        "monthly_expenses_gbp": [1000, 200, 1500, 500],
        "loan_amount_gbp": [12000, 49224, 12000, 20000],
        "loan_term_months": [12, 12, 12, 12],
        "default_within_24m": [0, 1, 0, 1],
        "sex": ["Female", "Male", "Female", "Male"],
        "housing_status": ["Renting", "Mortgage", "Renting", "Mortgage"]})


BOUNDS = {"income_min": 6500.0, "income_max": 171520.0, "loan_max": 45000.0}


def test_current_rule_declines_the_applications_whose_costs_reach_income():
    flags = rule_flags(frame(), BOUNDS)
    assert flags["current"].tolist() == [False, True, True, False]


def test_equality_is_declined_and_one_pound_more_income_passes():
    # Income 4,800 is 400 a month; expenses 100 plus principal 3,600 / 12 = 300 uses all of it, so the application is declined.
    tie = pd.DataFrame({"application_id": ["E", "F"], "annual_income_gbp": [4800, 4812], "monthly_expenses_gbp": [100, 100],
                        "loan_amount_gbp": [3600.0, 3600.0], "loan_term_months": [12, 12], "default_within_24m": [0, 0]})
    assert rule_flags(tie, BOUNDS)["current"].tolist() == [True, False]


def test_repayment_only_ignores_expenses():
    flags = rule_flags(frame(), BOUNDS)
    assert flags["repayment_only"].tolist() == [False, True, False, False]
    assert flags["current"][2] and not flags["repayment_only"][2]


def test_range_guard_flags_values_outside_development_range():
    flags = rule_flags(frame(), BOUNDS)
    assert flags["range_guard"].tolist() == [False, True, False, True]  # B: loan above 45,000; D: income above the range
    assert flags["range_and_repayment"].tolist() == [False, True, False, True]


def test_development_range_never_flags_its_own_records():
    data = frame().iloc[:3]
    assert not rule_flags(data, development_range(data))["range_guard"].any()


def test_counts_and_rule_table_never_reverse_a_model_decline():
    data = frame()
    model = np.array([True, False, False, False])
    table = rule_table(data, model, rule_flags(data, BOUNDS)).set_index("rule")
    assert table.loc["none", ["tp", "fp"]].tolist() == [0, 1]
    assert table.loc["current", "declines"] == 3 and table.loc["current", "extra_declines"] == 2
    assert (table.declines >= table.loc["none", "declines"]).all()
    result = counts([1, 0, 0, 1], [True, True, False, False])
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 1)


def test_group_table_has_a_row_for_each_group_and_rule():
    data = frame()
    groups = group_table(data, np.zeros(4, dtype=bool), rule_flags(data, BOUNDS))
    assert set(groups.attribute) == {"sex", "housing_status"}
    assert len(groups) == 5 * (2 + 2)


def test_only_the_development_split_can_be_read(tmp_path):
    reserved = tmp_path / "test.csv"
    reserved.write_text("application_id\nA\n")
    with pytest.raises(ValueError, match="development split"):
        decision_run.load_development(reserved)


def test_existing_results_are_not_overwritten(tmp_path):
    (tmp_path / "report.md").write_text("earlier")
    with pytest.raises(FileExistsError):
        decision_run.main(tmp_path)
    assert (tmp_path / "report.md").read_text() == "earlier"
