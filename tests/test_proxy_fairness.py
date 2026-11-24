"""My tests for the proxy and fairness study: its plan, its methods and the saved results."""

import json

import numpy as np
import pandas as pd
import pytest

from src.core.config import PROCESSED_DIR, TARGET
from src.core.preprocessing import select_model_inputs
from src.model import final_model
from src.studies import review_proxy_fairness as study


SAVED = study.REPORT_DIR
METADATA = json.loads((SAVED / "proxy_fairness_metadata.json").read_text())


def test_code_matches_the_saved_plan():
    """I check the code still matches the plan saved before any refit."""
    protocol = study.read_protocol()
    assert protocol["status"] == "plan fixed before any mitigation refit" and protocol["test_set_used"] is False
    assert tuple(protocol["mitigations"]["remove_proxy_input"]["candidates"]) == study.CANDIDATES
    # No input the creditworthiness assessment needs can be chosen for removal.
    kept = set(protocol["mitigations"]["remove_proxy_input"]["kept_for_creditworthiness"])
    assert not kept & set(study.CANDIDATES)


def test_single_input_auc_finds_a_perfect_proxy_and_ignores_noise():
    """I check the proxy measure scores a perfect proxy near 1 and random noise near 0.5."""
    rng = np.random.default_rng(0)
    groups = pd.Series(rng.choice(["A", "B"], 1000))
    assert study.single_input_auc(groups.map({"A": 1.0, "B": 5.0}), groups) > 0.99
    assert study.single_input_auc(groups.map({"A": "x", "B": "y"}), groups) > 0.99
    noise = pd.Series(rng.normal(size=1000))
    noise[::7] = np.nan
    assert 0.4 < study.single_input_auc(noise, groups) < 0.6


def test_score_gap_parts_add_up_to_the_gap_in_mean_log_odds():
    """I check the reason-group parts of a score gap add up exactly to the gap."""
    data = pd.read_csv(PROCESSED_DIR / "train.csv").head(400)
    X, model = select_model_inputs(data), final_model.load_final_model()
    parts, gap = study.score_gap(model, X, data.housing_status.to_numpy(), "Renting", "Mortgage")
    log_odds = model.decision_function(X)
    expected = log_odds[data.housing_status.eq("Renting").to_numpy()].mean() - log_odds[data.housing_status.eq("Mortgage").to_numpy()].mean()
    assert parts.sum() == pytest.approx(gap, abs=1e-9) and gap == pytest.approx(expected, abs=1e-12)


def test_separate_cutoffs_keep_each_group_within_its_own_allowance():
    """I check the rejected separate cutoffs keep each group within its own allowance."""
    rng = np.random.default_rng(1)
    scores, labels = rng.random(2000), rng.integers(0, 2, 2000)
    groups = rng.choice(["A", "B", "C"], 2000)
    flags, cutoffs = study.group_cutoffs(scores, labels, groups)
    for name in ["A", "B", "C"]:
        members = groups == name
        assert (flags[members] & (labels[members] == 0)).sum() <= (labels[members] == 0).sum() * 5 // 100
        assert np.array_equal(flags[members], scores[members] >= cutoffs[name])


def test_review_band_starts_at_the_cutoff_and_stops_ten_points_above():
    """I check the review band includes the cutoff itself and stops ten points above it."""
    data = pd.DataFrame({TARGET: [0, 0, 1, 0], "sex": ["Female", "Male", "Female", "Male"],
                         "housing_status": ["Renting"] * 4, "employment_status": ["Permanent"] * 3 + ["Unemployed"]})
    scores = np.array([0.5, 0.6 - 1e-9, 0.6, 0.9])
    table = study.review_workload(data, scores, 0.5).set_index(["audit_attribute", "group"])
    everyone = table.loc[("all", "All applicants")]
    assert everyone.declines == 4 and everyone.close_declines == 2 and everyone.segment_declines == 1
    assert everyone.reviewed == 3 and everyone.false_flags_reviewed == 3 and everyone.defaults_reviewed == 0


def test_a_neutralised_input_contributes_nothing_and_the_constraint_still_holds():
    """I check a neutralised input contributes nothing and the model still passes its constraint test."""
    data = pd.read_csv(PROCESSED_DIR / "train.csv").head(800)
    X = study.neutralise(select_model_inputs(data), "years_at_current_address")
    model = final_model.fit_final(X, data[TARGET])
    term = final_model.input_names(model).index("years_at_current_address")
    assert np.all(model.named_steps["model"].term_scores_[term] == 0)
    assert final_model.check_constraint(model)["passed"]


def test_the_reserved_test_split_is_refused():
    """I check the study refuses the test file."""
    with pytest.raises(ValueError, match="reserved test split"):
        study.run(train_file=PROCESSED_DIR / "test.csv")


def test_saved_results_follow_the_plan():
    """I check the saved results follow the plan, including the removal rule and the adoption test."""
    assert METADATA["test_set_used"] is False and METADATA["live_app_changed"] is False
    assert METADATA["baseline_reproduction_max_difference"] <= 1e-9
    single = pd.read_csv(SAVED / "proxy_single_inputs.csv")
    housing = single.loc[single.audit_attribute.eq("housing_status")].set_index("input").auc
    assert METADATA["removed_input"] == max(study.CANDIDATES, key=lambda column: housing[column])
    summary = pd.read_csv(SAVED / "mitigation_summary.csv").set_index("variant")
    before, after = summary.loc["selected model"], summary.loc[f"without {METADATA['removed_input']}"]
    policy = final_model.load_final_policy()
    assert (before.tp, before.fp) == (policy["held_out"]["tp"], policy["held_out"]["fp"])
    assert (summary.fp <= METADATA["false_flag_budget"]).all()
    passes = (before.housing_status_fpr_gap - after.housing_status_fpr_gap >= study.MIN_GAP_REDUCTION
              and before.tp - after.tp <= study.MAX_LOST_DEFAULTS and METADATA["after_constraint_passed"])
    assert METADATA["removal_adopted"] == passes
