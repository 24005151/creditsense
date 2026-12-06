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


def test_lime_chart_uses_the_same_reason_names_as_shap():
    """I check every LIME bar is named after the SHAP reason its input belongs to, with no two bars sharing a name."""
    from src.explain.ui_charts import lime_bars, lime_label
    from src.model.assess_final import GROUPS
    from src.model.predict_applicant import FIELD_LABELS
    labels = {name: lime_label(name) for name in FIELD_LABELS}
    assert len(set(labels.values())) == len(labels) == 20
    shap_reasons = set(GROUPS.values())
    for name, label in labels.items():
        assert label in shap_reasons or label.startswith("Repayment history ("), name
    values = pd.DataFrame({"input": ["credit_history", "loan_term_months", "annual_income_gbp"],
                           "value_used": [0, 48, 32000], "contribution": [.08, -.03, .06]})
    axis = lime_bars({"values": values}).axes[0]
    # The chart wraps long names onto two lines, so I compare them with the line breaks removed.
    assert {" ".join(label.get_text().split()) for label in axis.get_yticklabels()} == {
        "Repayment history (credit record)", "Loan length", "Income"}


def test_global_shap_image_label_does_not_cover_the_chart_title():
    """I check the global SHAP image hides its label, because the label sat over the chart's own title."""
    import gradio as gr
    import app
    images = [block for block in app.demo.blocks.values()
              if isinstance(block, gr.Image) and block.label == "Global mean absolute grouped SHAP (development)"]
    assert len(images) == 1 and images[0].show_label is False
