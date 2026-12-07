"""I check that the SHAP and LIME charts show every reason, largest first, and that the SHAP chart validates the full explanation."""

import numpy as np
import pandas as pd
import pytest

from src.explain.ui_charts import shap_bars


def test_chart_shows_every_reason_group_largest_first():
    grouped = pd.DataFrame({"reason": [f"Reason {i}" for i in range(10)],
                            "contribution": [.03, .8, -.4, .3, .2, -.1, .09, -.08, .07, -.04]})
    baseline = -1.2
    result = {"shap": {"baseline": baseline}, "log_odds": baseline + grouped["contribution"].sum(),
              "shap_reasons": grouped}
    axis = shap_bars(result).axes[0]
    assert [label.get_text() for label in axis.get_yticklabels()] == [f"Reason {i}" for i in [*range(1, 10), 0]]
    assert [bar.get_width() for bar in axis.patches] == pytest.approx([.8, -.4, .3, .2, -.1, .09, -.08, .07, -.04, .03])


@pytest.mark.parametrize("invalid_effect, message", [(float("inf"), "finite"), (.02, "reproduce")])
def test_chart_checks_every_effect_before_drawing(invalid_effect, message):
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


def _declined_result():
    """This gives me the declined example scored through the app, with its prepared record."""
    import app
    from src.core.preprocessing import INPUT_COLUMNS
    from src.model.assess_final import FINAL_EXAMPLES
    from src.model.predict_applicant import _prepare_record
    record = FINAL_EXAMPLES["Declined example"]
    return app._assess_values([record[column] for column in INPUT_COLUMNS]), _prepare_record(record)


def test_seed_sensitivity_plot_matches_the_scored_versions_and_the_shap_chart():
    """I check the sensitivity plot shows every saved version's risk and the SHAP chart's six largest reasons."""
    from src.explain.ui_charts import seed_sensitivity_plot
    from src.model.final_model import load_final_model, load_seed_models
    result, frame = _declined_result()
    left, right = seed_sensitivity_plot(result, frame, load_final_model(), load_seed_models()).axes
    assert list(left.collections[0].get_offsets()[:, 0]) == pytest.approx(result["seed_sensitivity"]["probabilities"])
    reasons = result["shap_reasons"]
    expected = list(reasons.loc[reasons["contribution"].abs().sort_values(ascending=False, kind="stable").index]
                    .head(6)["reason"])
    assert [label.get_text().replace("\n", " ") for label in right.get_yticklabels()] == expected


def test_seed_sensitivity_plot_refuses_numbers_that_differ_from_the_shap_chart():
    """I check the plot stops rather than show contributions that differ from the SHAP explanation."""
    from src.explain.ui_charts import seed_sensitivity_plot
    from src.model.final_model import load_final_model, load_seed_models
    result, frame = _declined_result()
    changed = dict(result, shap_reasons=result["shap_reasons"].assign(contribution=result["shap_reasons"]["contribution"] + .01))
    with pytest.raises(ValueError, match="SHAP explanation"):
        seed_sensitivity_plot(changed, frame, load_final_model(), load_seed_models())


def test_both_shap_charts_use_the_same_reason_groups_for_every_model_input():
    """I check the per-application and global SHAP charts use the same 20 reason groups, covering all 48 inputs."""
    import app
    from src.core.config import ROOT
    from src.core.preprocessing import INPUT_COLUMNS
    from src.model.assess_final import FINAL_EXAMPLES, reason_group
    from src.model.final_model import input_names, load_final_model
    inputs = input_names(load_final_model())
    model_groups = {reason_group(name) for name in inputs}
    assert len(inputs) == 48 and len(model_groups) == 20
    assert set(pd.read_csv(ROOT / "reports" / "22_feedback" / "global_shap.csv")["reason"]) == model_groups
    for record in FINAL_EXAMPLES.values():
        result = app._assess_values([record[column] for column in INPUT_COLUMNS])
        assert set(result["shap_reasons"]["reason"]) == model_groups
        assert set(result["shap_contributions"]["input"]) == set(inputs)


def test_the_app_shows_the_sensitivity_plot_and_clearing_removes_it():
    """I check a valid application gets the sensitivity plot and clearing the form removes it."""
    import app
    from src.core.preprocessing import INPUT_COLUMNS
    from src.model.assess_final import FINAL_EXAMPLES
    shown = app.check_ui(*[FINAL_EXAMPLES["Approved example"][column] for column in INPUT_COLUMNS])
    assert shown[17] is not None and app.clear_ui()[17] is None


def test_every_outcome_on_a_development_sample_comes_with_a_reason():
    """I check each approval and decline on a fixed development sample gives a reason that points the right way."""
    from src.core.config import PROCESSED_DIR
    from src.core.preprocessing import INPUT_COLUMNS
    from src.model.assess_final import assess
    sample = pd.read_csv(PROCESSED_DIR / "train.csv").sample(20, random_state=7)
    for _, row in sample.iterrows():
        result = assess({column: (None if pd.isna(row[column]) else row[column]) for column in INPUT_COLUMNS})
        if result["declined"] and not result["model_declined"]:
            # The repayment guard explains itself with the applicant's own monthly figures or the range it was built on.
            assert ("would take all of your income or more" in result["notice"]
                    or "cannot assess your application" in result["notice"])
            continue
        assert result["notice_reasons"], "Every model approval or decline needs at least one stated reason."
        contributions = result["shap_reasons"].set_index("reason")["contribution"]
        direction = 1 if result["model_declined"] else -1
        assert all(direction * contributions[reason] > 0 for reason in result["notice_reasons"])


def _chart_reasons(figure):
    """The charts wrap long names onto two lines, so I read their labels with the line breaks removed."""
    return [" ".join(label.get_text().split()) for label in figure.axes[0].get_yticklabels()]


def test_lime_chart_adds_its_inputs_into_the_same_20_reasons_as_shap():
    """I check LIME's 20 inputs add into the 20 SHAP reasons, keep LIME's total, and label the ratio LIME cannot separate."""
    from src.core.preprocessing import INPUT_COLUMNS
    from src.explain.ui_charts import LIME_RATIO_ONLY, lime_bars, lime_reasons
    from src.model.assess_final import GROUPS
    contributions = [.01 * (index + 1) * (-1) ** index for index in range(len(INPUT_COLUMNS))]
    values = pd.DataFrame({"input": INPUT_COLUMNS, "value_used": 0, "contribution": contributions})
    grouped = lime_reasons(values)
    assert len(grouped) == 20 and set(grouped.index) == set(GROUPS.values())
    assert grouped.drop(LIME_RATIO_ONLY).sum() == pytest.approx(sum(contributions))
    assert np.isnan(grouped[LIME_RATIO_ONLY])
    by_input = values.set_index("input")["contribution"]
    assert grouped["Repayment history"] == pytest.approx(by_input["credit_history"] + by_input["num_late_payments_24m"])
    reasons = _chart_reasons(lime_bars({"values": values}))
    assert set(reasons) == set(GROUPS.values()) and reasons[-1] == LIME_RATIO_ONLY


def test_every_local_chart_lists_the_same_20_reasons_as_the_global_chart():
    """I check the SHAP, native EBM and LIME charts for the failure case each list the global chart's 20 reasons, largest first."""
    import app
    from src.core.config import ROOT
    from src.core.preprocessing import INPUT_COLUMNS
    from src.model.assess_final import FINAL_EXAMPLES
    shown = app.check_ui(*[FINAL_EXAMPLES["Model-only false flag (APP-005602)"][column] for column in INPUT_COLUMNS])
    global_reasons = set(pd.read_csv(ROOT / "reports" / "22_feedback" / "global_shap.csv")["reason"])
    assert len(global_reasons) == 20
    shap, native, lime = shown[7], shown[5], shown[14]
    for figure in (shap, native, lime):
        assert set(_chart_reasons(figure)) == global_reasons and len(_chart_reasons(figure)) == 20
    # For this additive model the native terms equal the SHAP values, so the two charts list the reasons in the same order.
    assert _chart_reasons(native) == _chart_reasons(shap)
    widths = [abs(bar.get_width()) for bar in native.axes[0].patches]
    assert widths == sorted(widths, reverse=True)


def test_global_shap_image_label_does_not_cover_the_chart_title():
    """I check the global SHAP image hides its label, because the label sat over the chart's own title."""
    import gradio as gr
    import app
    images = [block for block in app.demo.blocks.values()
              if isinstance(block, gr.Image) and block.label == "Global mean absolute grouped SHAP (development)"]
    assert len(images) == 1 and images[0].show_label is False
