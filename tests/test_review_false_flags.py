"""I check candidate cutoff selection, provenance guards and the error trade-off."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, RANDOM_STATE, TARGET
from src.studies.review_false_flags import build_policy, error_counts, validate_predictions


@pytest.fixture
def examples():
    """This gives me a small, made-up set of predictions and development records for these tests."""
    development = pd.DataFrame({
        ID_COL: [f"APP-{index:03d}" for index in range(50)],
        TARGET: [0] * 40 + [1] * 10,
        "sex": ["Female", "Male"] * 25,
    })
    predictions = development.copy()
    predictions["unweighted_probability"] = [0.8, 0.7, 0.6, 0.55] + [0.1] * 36 + [0.9, 0.85, 0.8, 0.75, 0.65, 0.6, 0.55, 0.52, 0.3, 0.2]
    predictions["fold"] = 0
    for fold, (_, rows) in enumerate(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(development, development[TARGET]), start=1):
        predictions.loc[rows, "fold"] = fold
    return predictions, development


def test_candidate_enforces_budget_and_exposes_more_missed_defaults(examples):
    """I check the stricter cutoff stays within its false-flag budget and shows the extra missed defaults."""
    predictions, development = examples
    data = validate_predictions(predictions, development)
    policy = build_policy(data, "2026-11-19")
    assert policy["false_flag_budget"] == 2
    assert policy["cutoff"] == pytest.approx(0.65)
    assert policy["candidate"]["fp"] == 2
    assert policy["reference"]["fp"] == 4
    assert policy["candidate"]["fn"] > policy["reference"]["fn"]
    assert policy["test_set_used"] is False
    assert policy["status"] == "provisional_development_candidate"
    assert policy["changes"]["fn"] == policy["candidate"]["fn"] - policy["reference"]["fn"]


def test_threshold_ties_are_kept_together(examples):
    """I check tied scores are flagged together, so the budget is never exceeded."""
    predictions, development = examples
    predictions.loc[1:3, "unweighted_probability"] = 0.7
    policy = build_policy(validate_predictions(predictions, development), "2026-11-19")
    assert policy["candidate"]["fp"] == 1
    assert policy["candidate"]["fp"] <= policy["false_flag_budget"]
    assert policy["cutoff"] > 0.7


def test_validation_aligns_predictions_by_identity(examples):
    """I check predictions are matched to applicants by ID, not by row order."""
    predictions, development = examples
    result = validate_predictions(predictions.sample(frac=1, random_state=4), development)
    assert result[ID_COL].tolist() == development[ID_COL].tolist()


@pytest.mark.parametrize("corruption", ["duplicate", "unknown_id", "wrong_label", "wrong_group", "wrong_fold", "bad_score"])
def test_provenance_and_score_corruption_is_rejected(examples, corruption):
    """I check duplicated, unknown or invalid predictions are refused."""
    predictions, development = examples
    if corruption == "duplicate":
        predictions.loc[0, ID_COL] = predictions.loc[1, ID_COL]
    elif corruption == "unknown_id":
        predictions.loc[0, ID_COL] = "APP-UNKNOWN"
    elif corruption == "wrong_label":
        predictions.loc[0, TARGET] = 1
    elif corruption == "wrong_group":
        predictions.loc[0, "sex"] = "Male"
    elif corruption == "wrong_fold":
        predictions.loc[0, "fold"] = 99
    else:
        predictions.loc[0, "unweighted_probability"] = np.nan
    with pytest.raises(ValueError):
        validate_predictions(predictions, development)


def test_scoring_rule_includes_ties_and_uses_correct_denominators(examples):
    """I check a score equal to the cutoff is flagged and the rates use the right denominators."""
    predictions, _ = examples
    result = error_counts(predictions, 0.6)
    assert result["fp"] == 3
    assert result["tp"] == 6
    assert result["false_positive_rate"] == pytest.approx(3 / 40)
    assert result["false_negative_rate"] == pytest.approx(4 / 10)
    assert result["precision"] == pytest.approx(6 / 9)
    assert result["recall"] == pytest.approx(6 / 10)


def test_candidate_metrics_keep_group_denominators_and_gaps(examples):
    """I check group rates use each group's own denominators and the gap is worked out correctly."""
    predictions, development = examples
    policy = build_policy(validate_predictions(predictions, development), "2026-11-19")
    candidate = policy["candidate"]
    female, male = candidate["groups"]["Female"], candidate["groups"]["Male"]
    assert female["fp"] + male["fp"] == candidate["fp"]
    assert candidate["female_minus_male_fpr_gap"] == pytest.approx(female["false_positive_rate"] - male["false_positive_rate"])
