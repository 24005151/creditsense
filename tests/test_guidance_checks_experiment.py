"""Checks for the guidance-checks study, using small invented data (no real records, no model)."""
import math

import numpy as np
import pandas as pd
import pytest

from experiments.guidance_checks import run as guidance_checks
from experiments.guidance_checks.run import (attribute_block, attribute_check, fold_scores, missingness_check,
                                             paired_fold_differences)


def invented_scores():
    """Two folds of four applicants; candidate 'good' ranks every default first, candidate 'poor' puts one default last."""
    rows = []
    for fold in (0, 1):
        for candidate, probabilities in (("good", [0.9, 0.8, 0.2, 0.1]), ("poor", [0.9, 0.2, 0.8, 0.1])):
            for number, (label, probability) in enumerate(zip([1, 1, 0, 0], probabilities)):
                rows.append({"application_id": f"A{fold}{number}", "default_within_24m": label, "fold": fold,
                             "candidate": candidate, "probability": probability})
    return pd.DataFrame(rows)


def test_fold_scores_are_average_precision_per_fold():
    oof = invented_scores()
    assert fold_scores(oof, "good").tolist() == [1.0, 1.0]
    poor = fold_scores(oof, "poor").tolist()  # defaults ranked first and third, so precision 1 then 2/3
    assert poor[0] == pytest.approx((1 / 1 + 2 / 3) / 2) and poor[1] == pytest.approx((1 / 1 + 2 / 3) / 2)
    with pytest.raises(ValueError, match="No saved scores"):
        fold_scores(oof, "missing")


def test_paired_differences_are_reference_minus_other_and_count_folds_ahead():
    table = paired_fold_differences(invented_scores(), "good", ["poor"])
    row = table.iloc[0]
    assert row.mean_difference == pytest.approx(1 - (1 + 2 / 3) / 2) and row.folds_ahead == 2 and row.folds == 2
    assert row.sd_of_differences == pytest.approx(0.0)
    reversed_table = paired_fold_differences(invented_scores(), "poor", ["good"])
    assert reversed_table.iloc[0].folds_ahead == 0 and reversed_table.iloc[0].mean_difference < 0


def test_attribute_block_shapes():
    data = pd.DataFrame({"age_years": [20, 30, 40, 50], "sex": ["F", "M", "F", "M"], "marital_status": ["a", "b", "c", "a"]})
    assert attribute_block(data, ["age_years"]).shape == (4, 1)
    assert attribute_block(data, ["sex"]).shape == (4, 1)  # two levels, first dropped
    assert attribute_block(data, ["marital_status"]).shape == (4, 2)  # three levels, first dropped
    assert attribute_block(data, ["age_years", "sex", "marital_status"]).shape == (4, 4)


def test_an_unrelated_attribute_changes_nothing_much():
    rng = np.random.default_rng(1)
    n = 600
    signal = rng.normal(size=n)
    label = (rng.random(n) < 1 / (1 + np.exp(-signal))).astype(int)
    probability = np.clip(1 / (1 + np.exp(-signal)), 0.01, 0.99)
    data = pd.DataFrame({"default_within_24m": label, "age_years": rng.integers(18, 80, n), "sex": rng.choice(["F", "M"], n),
                         "marital_status": rng.choice(["a", "b", "c"], n), "residency_status": rng.choice(["x", "y"], n),
                         "housing_status": rng.choice(["p", "q", "r"], n)})
    table = attribute_check(data, probability, np.arange(n) % 5)
    assert table.iloc[0].added_on_top_of_the_score.startswith("nothing") and table.iloc[0].average_precision_change == 0
    assert set(table.added_on_top_of_the_score[1:]) == set(guidance_checks.ATTRIBUTES)
    assert table.average_precision_change.abs().max() < 0.05  # attributes that were generated at random add no real signal


def test_missingness_check_matches_a_hand_calculation():
    data = pd.DataFrame({"default_within_24m": [1, 0, 1, 0, 0, 0, 1, 0],
                         "savings_balance_gbp": [np.nan, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 1.0],
                         "years_at_current_address": [1.0] * 8})
    probability = np.array([0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.6, 0.2])
    table = missingness_check(data, probability).set_index("field")
    assert list(table.index) == ["savings_balance_gbp"]  # a field with nothing missing is skipped
    row = table.loc["savings_balance_gbp"]
    assert row.missing == 2 and row.default_rate_missing == 0.5 and row.default_rate_present == pytest.approx(2 / 6)
    assert row.predicted_rate_missing == pytest.approx(0.5)
    assert row.calibration_z == pytest.approx((1 - 1.0) / math.sqrt(0.5))  # one default seen against one expected
    assert 0 < row.p_value <= 1


def test_existing_results_are_not_overwritten(tmp_path):
    (tmp_path / "report.md").write_text("earlier")
    with pytest.raises(FileExistsError):
        guidance_checks.main(tmp_path)
    assert (tmp_path / "report.md").read_text() == "earlier"
