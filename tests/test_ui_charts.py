"""I check that the SHAP chart shows the leading effects and validates the full explanation."""

import pandas as pd
import pytest

from src.explain.ui_charts import shap_bars


def test_chart_shows_only_the_eight_largest_reason_groups():
    grouped = pd.DataFrame({"reason": [f"Reason {i}" for i in range(10)],
                            "contribution": [.03, .8, -.4, .3, .2, -.1, .09, -.08, .07, -.04]})
    baseline = -1.2
    result = {"shap": {"baseline": baseline}, "log_odds": baseline + grouped["contribution"].sum(),
              "shap_reasons": grouped}
    axis = shap_bars(result).axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == [f"Reason {i}" for i in range(1, 9)]
    assert [bar.get_width() for bar in axis.patches] == pytest.approx([.8, -.4, .3, .2, -.1, .09, -.08, .07])


@pytest.mark.parametrize("invalid_effect, message", [(float("inf"), "finite"), (.02, "reproduce")])
def test_chart_checks_even_the_effects_it_omits(invalid_effect, message):
    grouped = pd.DataFrame({"reason": [f"Reason {i}" for i in range(9)],
                            "contribution": [.1] * 8 + [invalid_effect]})
    result = {"shap": {"baseline": -1.0}, "log_odds": -.2, "shap_reasons": grouped}
    with pytest.raises(ValueError, match=message):
        shap_bars(result)


def test_signed_effects_are_centred_on_zero_without_a_model_cutoff_line():
    result = {"shap": {"baseline": -1.0}, "log_odds": -.2,
              "shap_reasons": pd.DataFrame({"reason": ["Debt", "Income"], "contribution": [1.0, -.2]})}
    axis = shap_bars(result).axes[0]
    assert axis.get_xlabel() == "Contribution to default log-odds"
    assert [list(line.get_xdata()) for line in axis.lines] == [[0, 0]]
    assert [label.get_text() for label in axis.get_legend().get_texts()] == ["Raises risk", "Lowers risk"]
