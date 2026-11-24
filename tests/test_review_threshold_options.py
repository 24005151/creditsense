"""I check saved-score threshold analysis without fitting or changing the app policy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, RANDOM_STATE, ROOT, TARGET
from src.studies.review_threshold_options import (
    FIXED_CUTOFFS, SOURCE_NAMES, fixed_cutoff_results, guard_input_path,
    matched_budget_results, metric_counts, read_input_csv, review_route_results,
    run_study, validate_saved_scores,
)


@pytest.fixture
def saved_examples():
    """This gives me made-up saved predictions and development records for these tests."""
    development = pd.DataFrame({
        ID_COL: [f"APP-{index:03d}" for index in range(50)],
        TARGET: [0] * 40 + [1] * 10,
        "age_years": [24, 25, 34, 35, 64, 65, np.nan, 45, 54, 55] * 5,
        "sex": ["Female", "Male"] * 25,
        "marital_status": ["Single", "Married"] * 25,
        "residency_status": ["UK Citizen", "Permanent Resident"] * 25,
        "housing_status": ["Renting", "Mortgage", "Other", "Renting", None] * 10,
    })
    predictions = development.copy()
    predictions["fold"] = 0
    for fold, (_, rows) in enumerate(StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(development, development[TARGET]), start=1):
        predictions.loc[rows, "fold"] = fold
    predictions["unweighted_probability"] = [0.8, 0.7, 0.7, 0.6, 0.557535462, 0.5] + [0.1] * 34 + [0.9, 0.85, 0.8, 0.75, 0.65, 0.6, 0.557535462, 0.52, 0.3, 0.2]
    predictions["alternative_probability"] = predictions.unweighted_probability * 0.9
    return predictions, development


def test_threshold_ties_monotonicity_and_correct_group_denominators(saved_examples):
    """I check higher cutoffs never add flags, ties stay together and group rates use the right denominators."""
    predictions, _ = saved_examples
    fixed, groups = fixed_cutoff_results(predictions)
    assert fixed.cutoff.tolist() == list(FIXED_CUTOFFS)
    assert fixed.fp.is_monotonic_decreasing and fixed.tp.is_monotonic_decreasing
    assert metric_counts(predictions[TARGET], predictions.unweighted_probability, 0.7)["fp"] == 3
    assert set(groups.audit_attribute) == {"age_years", "sex", "marital_status", "residency_status", "housing_status"}
    assert "Missing" in set(groups.loc[groups.audit_attribute.eq("age_years"), "group"])
    assert "Missing" in set(groups.loc[groups.audit_attribute.eq("housing_status"), "group"])
    for (cutoff, _), grouped in groups.groupby(["cutoff", "audit_attribute"]):
        overall = fixed.loc[fixed.cutoff.eq(cutoff)].iloc[0]
        for key in ["applicants", "defaults", "non_defaults", "tp", "fp", "fn", "tn"]:
            assert grouped[key].sum() == overall[key]
    female = groups.loc[groups.cutoff.eq(0.5) & groups.audit_attribute.eq("sex") & groups.group.eq("Female")].iloc[0]
    assert female.false_positive_rate == female.fp / female.non_defaults
    assert female.false_negative_rate == female.fn / female.defaults


@pytest.mark.parametrize("corruption", ["duplicate", "id", "label", "fold", "score", "age_years", "marital_status", "residency_status", "housing_status"])
def test_identity_labels_folds_scores_and_all_audit_corruption_are_rejected(saved_examples, corruption):
    """I check each kind of corrupted saved prediction is refused."""
    predictions, development = saved_examples
    if corruption == "duplicate":
        predictions.loc[0, ID_COL] = predictions.loc[1, ID_COL]
    elif corruption == "id":
        predictions.loc[0, ID_COL] = "APP-UNKNOWN"
    elif corruption == "label":
        predictions.loc[0, TARGET] = 1
    elif corruption == "fold":
        predictions.loc[0, "fold"] = 99
    elif corruption == "score":
        predictions.loc[0, "alternative_probability"] = np.inf
    else:
        predictions.loc[0, corruption] = 99 if corruption == "age_years" else "Changed"
    with pytest.raises(ValueError):
        validate_saved_scores(predictions, development, ["unweighted_probability", "alternative_probability"])


def test_valid_scores_align_by_identity_and_keep_missing_audits(saved_examples):
    """I check predictions are matched by ID and missing audit values are kept."""
    predictions, development = saved_examples
    aligned = validate_saved_scores(predictions.sample(frac=1, random_state=7), development,
                                    ["unweighted_probability", "alternative_probability"])
    pd.testing.assert_frame_equal(aligned, predictions)


def test_common_budget_preserves_score_ties_and_never_exceeds_cap(saved_examples):
    """I check the shared false-flag budget keeps ties together and is never exceeded."""
    predictions, development = saved_examples
    result = matched_budget_results(development, {"original": predictions.unweighted_probability}, 2).iloc[0]
    assert result.fp == 1 and result.cutoff > 0.7
    assert result.tp == 4
    tied = matched_budget_results(development, {"all tied": np.ones(50)}, 0).iloc[0]
    assert pd.isna(tied.cutoff) and tied.fp == tied.tp == 0
    with pytest.raises(ValueError):
        matched_budget_results(development, {"invalid": np.full(50, np.nan)}, 0)


def test_review_band_boundaries_reconcile_without_invented_review_results(saved_examples):
    """I check the review bands cover every applicant once and claim no review outcomes."""
    predictions, _ = saved_examples
    route = review_route_results(predictions, FIXED_CUTOFFS[1])
    assert route.applicants.sum() == len(predictions)
    assert route.observed_defaults.sum() == predictions[TARGET].sum()
    assert route.observed_non_defaults.sum() == predictions[TARGET].eq(0).sum()
    expected = [int(predictions.unweighted_probability.lt(FIXED_CUTOFFS[1]).sum()),
                2, 2, int(predictions.unweighted_probability.ge(0.65).sum())]
    assert route.applicants.tolist() == expected
    assert not route.measured_reviewer_outcomes.any()
    assert all("decline" not in text.lower() for text in route.proposal)


def test_reserved_test_paths_are_blocked_before_reading(tmp_path, monkeypatch):
    """I check the test file is blocked, even through a renamed link, before anything is read."""
    reserved = tmp_path / "test.csv"
    reserved.write_text("do not read")
    alias = tmp_path / "safe-looking.csv"
    alias.symlink_to(reserved)
    custom = tmp_path / "reserved-labels.csv"
    custom.write_text("do not read")
    def refuse_read(*args, **kwargs):
        """I make the test fail if a CSV is read before the path check."""
        pytest.fail("The CSV reader was reached before the path guard.")
    monkeypatch.setattr(pd, "read_csv", refuse_read)
    for path in [reserved, tmp_path / "TEST.CSV", alias]:
        with pytest.raises(ValueError, match="reserved test"):
            read_input_csv(path)
    with pytest.raises(ValueError, match="configured reserved"):
        guard_input_path(custom, forbidden_paths=[custom])


def test_full_export_reconciles_saved_results_without_fit_or_policy_changes(tmp_path, monkeypatch):
    """I check the full run fits nothing and leaves its input files and the policy unchanged."""
    from sklearn.linear_model import LogisticRegression

    before = {name: path.read_bytes() for name, path in SOURCE_NAMES.items()}
    def refuse_fit(*args, **kwargs):
        """I make the test fail if anything is fitted."""
        pytest.fail("Saved-score review must not fit a predictor.")
    monkeypatch.setattr(LogisticRegression, "fit", refuse_fit)
    fixed, matched, groups, route, metadata = run_study(tmp_path)
    assert fixed.iloc[0].fp == 246 and fixed.iloc[0].tp == 564
    assert fixed.iloc[1].fp == 178 and fixed.iloc[1].fn == 750
    assert len(matched) == 6 and matched.fp.le(178).all()
    assert groups.applicants.gt(0).all() and route.applicants.sum() == 4800
    assert metadata["test_set_used"] is False and metadata["fitted_models"] is False
    assert metadata["live_app_changed"] is False and metadata["policy_changed"] is False
    exported = pd.read_csv(tmp_path / "threshold_options.csv")
    assert exported[["tp", "fp", "fn", "tn"]].to_dict("records") == fixed[["tp", "fp", "fn", "tn"]].to_dict("records")
    manifest = json.loads((tmp_path / "threshold_options_metadata.json").read_text())
    assert len(manifest["outputs_sha256"]) == 6
    assert (tmp_path / "figures/threshold_tradeoff.png").stat().st_size > 10000
    assert {name: path.read_bytes() for name, path in SOURCE_NAMES.items()} == before
