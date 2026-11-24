"""I reject cutoff policies tied to a missing or different fitted model."""

from copy import deepcopy
import json

import pytest

from src.model.app_policy import load_app_policy


def test_published_candidate_matches_its_saved_model_and_error_budget():
    """I check the earlier logistic cutoff policy still has its recorded cutoff, budget and trade-off."""
    policy = load_app_policy()
    assert policy["cutoff"] == pytest.approx(0.557535462)
    assert policy["candidate"]["fp"] == policy["false_flag_budget"] == 178
    assert policy["candidate"]["fn"] - policy["reference"]["fn"] == 88


@pytest.mark.parametrize("field,value", [
    ("cutoff", 0), ("cutoff", 1), ("cutoff", True), ("cutoff", "0.6"),
    ("cutoff", float("nan")), ("cutoff", 0.4),
    ("reference_cutoff", None), ("status", "final"),
    ("model", "other_model"), ("model_sha256", "different"),
])
def test_invalid_or_mismatched_policy_is_rejected_before_scoring(tmp_path, field, value):
    """I check a corrupted or mismatched logistic policy is refused before anything is scored."""
    policy = deepcopy(load_app_policy())
    policy[field] = value
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError):
        load_app_policy(path)
