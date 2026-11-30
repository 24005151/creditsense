"""I check the displayed waterfall retains the baseline and every contribution."""

import numpy as np
import pandas as pd
import pytest

from src.explain.ui_charts import shap_waterfall, waterfall_steps


def test_remainder_preserves_all_effects_and_reaches_the_final_score():
    grouped = pd.DataFrame({"reason": [f"Reason {i}" for i in range(12)],
                            "contribution": [.8, -.4, .3, .2, -.1, .09, -.08, .07, -.06, .05, .04, -.03]})
    baseline = -1.2
    final_score = baseline + grouped["contribution"].sum()
    steps = waterfall_steps(baseline, grouped, final_score, maximum=8)
    assert len(steps) == 9
    assert steps.iloc[-1]["reason"] == "Other contributions (4 groups)"
    assert steps.iloc[0]["start"] == pytest.approx(baseline)
    assert steps.iloc[-1]["end"] == pytest.approx(final_score)
    assert steps["contribution"].sum() == pytest.approx(grouped["contribution"].sum())
    assert np.allclose(steps["end"].iloc[:-1], steps["start"].iloc[1:])


def test_incorrect_explanation_cannot_be_presented_as_a_waterfall():
    grouped = pd.DataFrame({"reason": ["Debt"], "contribution": [.2]})
    with pytest.raises(ValueError, match="reproduce"):
        waterfall_steps(-1, grouped, .7)


def test_cutoff_and_final_output_share_the_log_odds_scale():
    result = {"shap": {"baseline": -1}, "log_odds": -.2, "cutoff": .55,
              "shap_reasons": pd.DataFrame({"reason": ["Debt", "Income"], "contribution": [1.0, -.2]})}
    figure = shap_waterfall(result)
    axis = figure.axes[0]
    assert "Log-odds" in axis.get_xlabel()
    cutoff_line = next(line for line in axis.lines if line.get_label().startswith("Cut-off"))
    assert np.asarray(cutoff_line.get_xdata(), dtype=float) == pytest.approx(np.log(.55 / .45))
    labels = [item.get_text() for item in axis.get_yticklabels()]
    assert labels[0] == "SHAP baseline" and labels[-1] == "Final model score"
