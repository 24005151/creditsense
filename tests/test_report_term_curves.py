"""I check the report's all-terms figure draws every term once and that its bars mean what the caption says."""

import numpy as np
import pandas as pd
import pytest

from src.core.config import PROCESSED_DIR
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS
from src.model.final_model import input_names, load_final_model
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record
from src.studies import report_term_curves as module


@pytest.fixture(scope="module")
def saved():
    pipeline = load_final_model()
    return pipeline, pipeline.named_steps["model"], input_names(pipeline)


def test_all_terms_figure_draws_each_of_the_48_terms_once(saved):
    pipeline, model, names = saved
    development = pd.read_csv(PROCESSED_DIR / "train.csv").head(400)
    prepared = pipeline.named_steps["preprocessing"].transform(development[INPUT_COLUMNS])
    fig, drawn = module.all_terms_figure(model, names, prepared)
    assert len(names) == 48
    assert sorted(drawn) == sorted(names)
    assert len(drawn) == len(set(drawn))
    assert len(fig.axes) == 15  # 14 numeric curves and one bar chart for the 34 yes/no and category terms


def test_every_curve_has_one_score_per_bin_and_every_switch_two(saved):
    _, model, names = saved
    for index, name in enumerate(names):
        cuts, scores = module.term_curve(model, index)
        assert len(scores) == len(cuts) + 1
        if name not in module.NUMERIC_TITLES:
            assert len(scores) == 2
            assert module.switch_label(name)


def test_a_category_bar_is_the_exact_change_from_the_first_level(saved):
    """Moving one applicant from London to Northern Ireland changes the score by exactly that bar."""
    pipeline, model, names = saved
    assert CATEGORIES["region"][0] == "London"
    record = FICTIONAL_APPLICANTS["Flagged example"]
    london, other = (pipeline.named_steps["preprocessing"].transform(_prepare_record({**record, "region": region}))
                     for region in ("London", "Northern Ireland"))
    change = model.decision_function(other)[0] - model.decision_function(london)[0]
    bar = module.switch_effect(model, names.index("region_Northern Ireland"))
    assert np.isclose(change, bar, rtol=0, atol=1e-10)
    assert module.switch_label("region_Northern Ireland") == "Region: Northern Ireland"
