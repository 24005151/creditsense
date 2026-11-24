"""My independent encoding and nested-fold tests for the ordinal study using small fictional records."""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROTECTED, RANDOM_STATE, TARGET
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS
from src.studies import compare_ordinal_encoding as comparison


VARIANTS = ("baseline", "ordinal_checking", "ordinal_credit_history", "ordinal_both")
CHECKING = CATEGORIES["checking_account_status"]
HISTORY = CATEGORIES["credit_history"]


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications covering every category, for fast test runs."""
    rows = []
    for index in range(48):
        no_account = index % 7 == 0
        rows.append({
            ID_COL: f"ORDINAL-{index:03d}", TARGET: index % 2,
            "age_years": 20 + index, "sex": "Female" if index % 3 else "Male",
            "marital_status": "Single" if index % 3 else "Married", "residency_status": "UK Citizen",
            "housing_status": "Renting" if index % 4 else "Mortgage",
            "num_dependents": index % 3, "months_in_current_job": 12 + index,
            "annual_income_gbp": 24000 + index * 1000, "monthly_expenses_gbp": 800 + index * 25,
            "years_at_current_address": np.nan if index in {2, 13} else 1 + index / 2,
            "existing_debt_gbp": index * 200, "num_existing_credit_lines": 1 + index % 3,
            "num_late_payments_24m": index % 3,
            "savings_balance_gbp": 0 if no_account else np.nan if index == 3 else 100 + index * 20,
            "loan_amount_gbp": 5000, "loan_term_months": 24,
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "No", "previous_application_declined": "No",
            "region": "London", "employment_status": "Permanent",
            "credit_history": HISTORY[index % len(HISTORY)],
            "checking_account_status": CHECKING[index % len(CHECKING)],
            "loan_purpose": "Car", "application_channel": "Online",
        })
    return pd.DataFrame(rows)


def test_scores_follow_the_protocol_scales_and_off_scale_levels_get_their_own_flag(applicants):
    """I check each level gets its position on the planned scale and off-scale levels get their own flag."""
    features = comparison.OrdinalFeatures(("checking_account_status", "credit_history")).fit(applicants)
    transformed = features.transform(applicants)
    expected_checking = {"Overdrawn": (0, 0), "0 to 500 GBP": (1, 0), "500 GBP or more": (2, 0), "No account": (0, 1)}
    expected_history = {"All paid on time": (0, 0), "Existing credits paid": (1, 0), "Past delays": (2, 0),
                        "Critical account": (3, 0), "No credits taken": (0, 1)}
    for level, (score, flag) in expected_checking.items():
        rows = transformed.loc[applicants.checking_account_status.eq(level)]
        assert rows.checking_balance_score.eq(score).all() and rows.no_current_account.eq(flag).all()
    for level, (score, flag) in expected_history.items():
        rows = transformed.loc[applicants.credit_history.eq(level)]
        assert rows.credit_history_score.eq(score).all() and rows.no_credits_taken.eq(flag).all()
    protocol = json.loads(comparison.PROTOCOL_FILE.read_text())
    for column, spec in comparison.ORDINAL_SCALES.items():
        assert protocol["ordinal_scales"][column]["scale"] == spec["scale"]
        assert set(spec["scale"]) | {spec["off_scale"]} == set(CATEGORIES[column])


def test_variants_replace_only_the_selected_categories(applicants):
    """I check each variant changes only the categories it names."""
    assert tuple(comparison.VARIANTS) == VARIANTS
    fitted = {name: comparison.make_variant(name).fit(applicants, applicants[TARGET]) for name in VARIANTS}
    baseline = fitted["baseline"].named_steps["preprocessing"]
    baseline_names = baseline.get_feature_names_out().tolist()
    baseline_values = baseline.transform(applicants)
    counts = {"baseline": 47, "ordinal_checking": 46, "ordinal_credit_history": 45, "ordinal_both": 44}
    for name, pipeline in fitted.items():
        model = pipeline.named_steps["model"]
        assert model.C == 1 and model.class_weight is None
        preprocessor = pipeline.named_steps["preprocessing"]
        names = preprocessor.get_feature_names_out().tolist()
        assert len(names) == counts[name]
        removed = set(baseline_names) - set(names)
        for column in comparison.VARIANT_COLUMNS[name]:
            assert {feature for feature in removed if column in feature} == removed & {
                feature for feature in baseline_names if feature.startswith(f"categorical__{column}_")}
            assert f"numeric__{comparison.ORDINAL_SCALES[column]['score']}" in names
            assert f"binary__{comparison.ORDINAL_SCALES[column]['flag']}" in names
        common = [feature for feature in baseline_names if feature in names]
        np.testing.assert_allclose(
            baseline_values[:, [baseline_names.index(feature) for feature in common]],
            preprocessor.transform(applicants)[:, [names.index(feature) for feature in common]], atol=1e-12,
        )
        changed = applicants.copy()
        for excluded in [ID_COL, TARGET, *PROTECTED]:
            changed[excluded] = "changed audit, identity or outcome"
        np.testing.assert_array_equal(pipeline.predict_proba(applicants), pipeline.predict_proba(changed))
    with pytest.raises(ValueError):
        comparison.make_variant("unplanned_ordinal_variant")


def test_inner_cutoffs_keep_tied_scores_together(applicants):
    """I check tied scores are flagged together when the inner cutoffs are chosen."""
    identical = pd.concat([applicants.iloc[[1]][INPUT_COLUMNS]] * 40, ignore_index=True)
    labels = pd.Series([0, 1] * 20)
    selected = comparison.choose_inner_cutoffs(identical, labels, outer_fold=1, inner_splits=2)
    assert set(selected["cutoffs"]) == set(VARIANTS)
    for row in selected["results"]:
        assert row["fp"] == row["tp"] == 0


def test_reserved_test_path_is_refused_before_any_csv_read(tmp_path, monkeypatch):
    """I check the test file is refused before any data is read."""
    def refuse_read(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("The reserved path reached the CSV reader.")
    monkeypatch.setattr(comparison.pd, "read_csv", refuse_read)
    with pytest.raises(ValueError, match="(?i)(reserved|final).*test"):
        comparison.run_comparison(tmp_path / "test.csv", tmp_path / "reports", outer_splits=2, inner_splits=2)
    assert not (tmp_path / "reports").exists()


def test_reproducible_nested_exports_exclude_validation_rows(tmp_path, monkeypatch, applicants):
    """I check two runs match exactly, the plan is saved before fitting, and no fit uses validation rows."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    original_fit = comparison._fit
    fit_calls = []
    def record_fit(pipeline, records, labels):
        """I check the plan was saved before this fit, record its rows, then fit as normal."""
        pending = json.loads((tmp_path / "first" / "ordinal_metadata.json").read_text())
        assert pending["status"] == "protocol saved before fitting"
        fit_calls.append(records.index.copy())
        return original_fit(pipeline, records, labels)
    with monkeypatch.context() as patch:
        patch.setattr(comparison, "_fit", record_fit)
        first = comparison.run_comparison(training, tmp_path / "first", outer_splits=2, inner_splits=2)
    comparison.run_comparison(training, tmp_path / "second", outer_splits=2, inner_splits=2)
    assert len(fit_calls) == len(VARIANTS) * (2 + 1) * 2
    expected = Counter()
    splits = list(StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE).split(applicants, applicants[TARGET]))
    for fold, (outer_train, outer_validation) in enumerate(splits, 1):
        expected[frozenset(outer_train)] += len(VARIANTS)
        assert first["predictions"].index[first["predictions"].fold.eq(fold)].tolist() == outer_validation.tolist()
        for inner_train, _ in StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE + fold).split(
                applicants.iloc[outer_train], applicants[TARGET].iloc[outer_train]):
            expected[frozenset(outer_train[inner_train])] += len(VARIANTS)
    assert Counter(frozenset(index) for index in fit_calls) == expected
    for path in (tmp_path / "first").iterdir():
        assert path.read_bytes() == (tmp_path / "second" / path.name).read_bytes(), path.name
    predictions = first["predictions"]
    for variant in VARIANTS:
        for cap_label in ("5pct", "2_5pct"):
            np.testing.assert_array_equal(predictions[f"{variant}_{cap_label}_prediction"],
                                          predictions[f"{variant}_probability"].ge(predictions[f"{variant}_{cap_label}_cutoff"]).astype(int))
    metadata = first["metadata"]
    assert metadata["status"] == "complete" and metadata["final_test_used"] is False
    assert metadata["live_app_changed"] is False and metadata["selected_variant"] is None
    assert metadata["transformed_feature_counts"] == {"baseline": 47, "ordinal_checking": 46,
                                                      "ordinal_credit_history": 45, "ordinal_both": 44}
    for filename, digest in metadata["source_sha256"].items():
        import hashlib
        assert hashlib.sha256((Path(comparison.__file__).parents[1] / filename).read_bytes()).hexdigest() == digest
