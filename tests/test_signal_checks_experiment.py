"""Checks for the signal-checks study, using small invented data (no real records, no model)."""
import numpy as np
import pandas as pd
import pytest

from experiments.signal_checks import run as signal_checks
from experiments.signal_checks.run import (average_precision, best_two_group_cutoffs, bin_values, equal_rate_cutoffs,
                                           fit_logit_with_offset, group_curve, model_alone_at_matched_flags, rank_gauss,
                                           residual_table, roc_auc)


def test_bin_values_uses_quantiles_levels_and_a_missing_group():
    numeric = pd.Series(np.arange(40, dtype=float))
    assert bin_values(numeric, 4).nunique() == 4
    assert set(bin_values(pd.Series([1, 2, 2, 3, np.nan]), 4)) == {"1.0", "2.0", "3.0", "missing"}  # few values: levels
    assert set(bin_values(pd.Series(["a", "b", "a"]), 4)) == {"a", "b"}


def test_residual_table_z_score():
    table = residual_table([1, 1, 1, 1], [0.5, 0.5, 0.5, 0.5], ["g"] * 4)
    assert table.z[0] == pytest.approx((4 - 2) / np.sqrt(4 * 0.25))  # excess of 2 defaults over a standard deviation of 1
    assert residual_table([1, 0], [0.5, 0.5], ["g", "g"]).z[0] == pytest.approx(0.0)


def test_average_precision_and_auc_on_small_examples():
    assert average_precision([1, 0, 1], [0.9, 0.8, 0.7]) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert roc_auc(np.array([1, 0, 1, 0]), np.array([0.9, 0.8, 0.7, 0.1])) == pytest.approx(0.75)


def test_rank_gauss_is_centred_and_sends_missing_to_zero():
    scores = rank_gauss([1.0, 2.0, 3.0, np.nan, 5.0])
    assert scores[3] == 0.0 and scores[0] < scores[1] < scores[2] < scores[4]
    assert abs(scores[[0, 1, 2, 4]].mean()) < 1e-9


def test_logit_with_offset_recovers_a_known_effect():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    label = (rng.random(20000) < 1 / (1 + np.exp(-0.8 * x))).astype(float)
    coefficient = fit_logit_with_offset(x.reshape(-1, 1), label, np.zeros(20000), ridge=0.0)
    assert coefficient[0] == pytest.approx(0.8, abs=0.1)


def two_groups():
    a = group_curve(np.array([0.9, 0.8, 0.6, 0.5]), np.array([1, 0, 1, 0]))
    b = group_curve(np.array([0.9, 0.7, 0.4, 0.3]), np.array([1, 1, 0, 0]))
    return a, b


def test_best_two_group_cutoffs_stay_inside_the_cap():
    caught, cutoff_a, cutoff_b = best_two_group_cutoffs(*two_groups(), cap=1)
    a_flags, b_flags = np.array([0.9, 0.8, 0.6, 0.5]) >= cutoff_a, np.array([0.9, 0.7, 0.4, 0.3]) >= cutoff_b
    false_flags = (a_flags & (np.array([1, 0, 1, 0]) == 0)).sum() + (b_flags & (np.array([1, 1, 0, 0]) == 0)).sum()
    assert false_flags <= 1 and caught == 4  # both groups' three defaults reachable: 0.9, 0.6 in A and 0.9, 0.7 in B


def test_equal_rate_cutoffs_give_each_group_the_same_false_positive_rate():
    cutoff_a, cutoff_b = equal_rate_cutoffs(*two_groups(), non_defaults_a=2, non_defaults_b=2, cap=2)
    a_fp = ((np.array([0.9, 0.8, 0.6, 0.5]) >= cutoff_a) & (np.array([1, 0, 1, 0]) == 0)).sum()
    b_fp = ((np.array([0.9, 0.7, 0.4, 0.3]) >= cutoff_b) & (np.array([1, 1, 0, 0]) == 0)).sum()
    assert a_fp == b_fp and a_fp + b_fp <= 2


def test_only_the_development_split_can_be_read(tmp_path):
    reserved = tmp_path / "test.csv"
    reserved.write_text("application_id\nA\n")
    with pytest.raises(ValueError, match="development split"):
        signal_checks.load_all_development(reserved)


def test_existing_results_are_not_overwritten(tmp_path):
    (tmp_path / "report.md").write_text("earlier")
    with pytest.raises(FileExistsError):
        signal_checks.main(tmp_path)
    assert (tmp_path / "report.md").read_text() == "earlier"


def test_monthly_surplus_is_negative_for_a_shortfall_and_every_ratio_is_defined():
    data = pd.DataFrame({"annual_income_gbp": [24000.0, 24000.0], "monthly_expenses_gbp": [1500.0, 1800.0],
                         "loan_amount_gbp": [6000.0, 6000.0], "loan_term_months": [12, 12]})
    assert signal_checks.RATIOS["monthly_surplus_gbp"](data).tolist() == [0.0, -300.0]  # 2000 - 1500 - 500, then 2000 - 1800 - 500
    costs = signal_checks.RATIOS["cost_ratio"](data).tolist()
    assert costs[0] == pytest.approx(1.0) and costs[1] == pytest.approx(1.15)  # 2000 and 2300 against 2000 a month
    assert list(signal_checks.RATIO_DEFINITIONS) == list(signal_checks.RATIOS)


def test_matched_comparison_gives_the_model_alone_the_same_budget():
    probability = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    label = np.array([1, 0, 1, 0, 1])  # defaults caught 1, 1, 2, 2, 3 after false flags 0, 1, 1, 2, 2
    assert model_alone_at_matched_flags(probability, label, false_flags=1, caught=3) == (2, 2)
    assert model_alone_at_matched_flags(probability, label, false_flags=2, caught=4)[1] is None  # four defaults cannot be reached


def test_consistency_checks_report_default_rate_and_model_flags():
    data = pd.DataFrame({"application_id": ["A", "B", "C", "D"], "age_years": [30, 40, 50, 60],
                         "months_in_current_job": [12, 24, 36, 48], "years_at_current_address": [1.0, 2.0, np.nan, 4.0],
                         "has_savings_account": ["Yes", "No", "No", "Yes"], "savings_balance_gbp": [100.0, 0.0, np.nan, 50.0],
                         "monthly_expenses_gbp": [3000.0, 1000.0, 1000.0, 1000.0], "annual_income_gbp": [24000.0] * 4,
                         "loan_amount_gbp": [1000.0] * 4, "default_within_24m": [1, 0, 1, 0]})
    table = signal_checks.consistency_checks(data, np.array([0.9, 0.1, 0.8, 0.2])).set_index("check")
    stretched = table.loc["declared expenses above gross monthly income"]  # applicant A only: 3000 against 2000 a month
    assert stretched.records == 1 and stretched.default_rate == 1.0 and stretched.flagged_by_model == 1
    assert stretched.default_rate_others == pytest.approx(1 / 3)
    assert table.loc["missing years at address", "records"] == 1 and table.loc["missing savings balance", "records"] == 1
    assert np.isnan(table.loc["duplicate application ids", "default_rate"])  # nothing picked out, so no rate
