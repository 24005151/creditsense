"""I check explanation comparison without equating different attribution units."""

import numpy as np
import pandas as pd
import pytest

from src.explain.compare_explanations import (
    COMPARE_COLUMNS, compare_explanations, compare_groups, group_contributions, group_lime,
    positive_top_groups, sign_agreement, top_group_agreement,
)


def test_grouping_preserves_every_transformed_term_and_combines_related_inputs():
    """I check grouping keeps every contribution and joins related inputs into one reason."""
    values = pd.DataFrame({
        "feature": ["numeric__existing_debt_gbp", "numeric__debt_to_annual_income",
                    "numeric__num_late_payments_24m", "categorical__credit_history_Past delays",
                    "binary__has_guarantor"],
        "value": [0.3, -0.1, 0.2, 0.1, -0.02],
    })
    grouped = group_contributions(values, "value")
    assert grouped.sum() == pytest.approx(values.value.sum())
    assert grouped["Debt compared with income"] == pytest.approx(0.2)
    assert grouped["Repayment history"] == pytest.approx(0.3)
    assert grouped["Guarantor"] == pytest.approx(-0.02)


def test_top_groups_exclude_negative_and_negligible_values_and_break_ties_by_name():
    """I check top reasons ignore risk-lowering and tiny values, and ties are broken by name."""
    values = pd.Series({"Z": 0.3, "A": 0.3, "B": -1, "C": 1e-12, "D": 0.1})
    assert positive_top_groups(values) == ["A", "Z", "D"]


def test_rank_agreement_is_invariant_to_a_positive_scale_factor():
    """I check reason agreement does not depend on the methods' different units."""
    first = pd.Series({"A": 3, "B": 2, "C": 1, "D": -1})
    result = top_group_agreement(first, first * 0.01)
    assert result["shared_positive_groups"] == 3
    assert result["positive_top_jaccard"] == 1


def test_top_group_jaccard_uses_union_and_is_undefined_for_two_empty_sets():
    """I check the overlap measure is worked out correctly, and left undefined when both sets are empty."""
    first = pd.Series({"A": 3, "B": 2, "C": 1, "D": -1})
    second = pd.Series({"A": 3, "B": -1, "C": 1, "D": 2})
    result = top_group_agreement(first, second)
    assert result["shared_positive_groups"] == 2
    assert result["positive_group_union"] == 4
    assert result["positive_top_jaccard"] == 0.5
    assert top_group_agreement(first * 0, second * 0)["positive_top_jaccard"] is None


def test_signs_are_aligned_by_reason_and_zero_in_only_one_method_disagrees():
    """I check signs are compared reason by reason, and a zero in only one method counts as disagreement."""
    first = pd.Series({"A": 2, "B": -2, "C": 0, "D": 1e-12})
    second = pd.Series({"D": -1e-12, "C": 1, "B": -0.2, "A": 0.2})
    result = sign_agreement(first, second)
    assert result == {"sign_groups_compared": 3, "sign_groups_agree": 2,
                      "group_sign_agreement": 2 / 3}


def test_sign_comparison_refuses_different_group_sets():
    """I check the sign comparison refuses two different sets of reasons."""
    with pytest.raises(ValueError, match="same unique"):
        sign_agreement(pd.Series({"A": 1}), pd.Series({"B": 1}))


@pytest.mark.parametrize("values", [
    pd.DataFrame({"feature": ["numeric__existing_debt_gbp"] * 2, "value": [1, 2]}),
    pd.DataFrame({"feature": ["numeric__existing_debt_gbp"], "value": [np.nan]}),
])
def test_grouping_refuses_duplicate_terms_or_nonfinite_values(values):
    """I check grouping refuses duplicated terms or invalid numbers."""
    with pytest.raises(ValueError):
        group_contributions(values, "value")


def test_live_comparison_preserves_distinct_units_and_excludes_negligible_groups():
    """I check SHAP and LIME values keep their own units and tiny groups are ignored."""
    lime = group_lime(pd.DataFrame({
        "feature": ["numeric__existing_debt_gbp", "numeric__debt_to_annual_income", "binary__has_guarantor"],
        "lime_contribution": [0.1, -0.05, 0],
    }))
    shap = pd.DataFrame({"reason": ["Guarantor", "Debt compared with income"], "shap_value": [0, 0.3]})
    table, result = compare_groups(shap, lime)
    assert table.columns.tolist() == COMPARE_COLUMNS
    debt = table.set_index("reason").loc["Debt compared with income"]
    assert debt.shap_log_odds == 0.3
    assert debt.lime_probability_contribution == pytest.approx(0.05)
    assert result["same_direction_count"] == result["compared_group_count"] == 1
    assert result["positive_top3_overlap"] == 1


def test_real_comparison_reads_only_the_documented_input_csv_and_does_not_refit(tmp_path, monkeypatch):
    """I check the real comparison reads only its documented input and fits no model."""
    import json
    from sklearn.linear_model import LogisticRegression
    from src.core.config import ROOT

    original_read = pd.read_csv
    allowed = ROOT / "reports" / "11_failure_case" / "failure_case_inputs.csv"

    def documented_inputs_only(path, *args, **kwargs):
        """I make the test fail if anything other than the documented input is read."""
        assert path == allowed, "Explanation comparison must not read development or reserved data splits."
        return original_read(path, *args, **kwargs)

    def refuse_fit(*args, **kwargs):
        """I make the test fail if anything is fitted."""
        raise AssertionError("Explanation comparison must not fit the credit-risk model.")

    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_csv", documented_inputs_only)
        patch.setattr(LogisticRegression, "fit", refuse_fit)
        runs = compare_explanations(tmp_path, seeds=(42, 43), num_samples=1000)
    assert len(runs) == 6
    assert runs.shap_absolute_error_pp.max() < 1e-10
    np.testing.assert_allclose(
        runs.lime_absolute_error_pp,
        (runs.model_probability - runs.lime_local_probability).abs() * 100,
        rtol=0, atol=1e-12,
    )
    metadata = json.loads((tmp_path / "explanation_comparison_metadata.json").read_text())
    assert metadata["test_set_used"] is False
    assert metadata["credit_model_refitted"] is False
    assert metadata["neighborhood_check_samples"] == 1000
