"""My tests for the affordability-ratio and monotone-EBM study using small fictional records."""

from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS


pytest.importorskip("interpret")
from experiments.affordability_monotone import run as study  # noqa: E402


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications covering every category, for fast test runs."""
    rows = []
    for index in range(64):
        no_account = index % 7 == 0
        rows.append({
            ID_COL: f"AFFORD-{index:03d}", TARGET: int(index % 3 == 0 or index % 5 == 0),
            "age_years": 20 + index % 50, "sex": "Female" if index % 2 else "Male",
            "marital_status": "Single" if index % 3 else "Married", "residency_status": "UK Citizen",
            "housing_status": "Renting" if index % 4 else "Mortgage",
            "num_dependents": index % 3, "months_in_current_job": 6 + index,
            "annual_income_gbp": 18000 + index * 900, "monthly_expenses_gbp": 700 + (index * 37) % 900,
            "years_at_current_address": np.nan if index in {2, 13} else 1 + index / 3,
            "existing_debt_gbp": (index * 613) % 20000, "num_existing_credit_lines": 1 + index % 4,
            "num_late_payments_24m": index % 5,
            "savings_balance_gbp": 0 if no_account else np.nan if index == 3 else 100 + (index * 211) % 9000,
            "loan_amount_gbp": 1000 + (index * 977) % 30000, "loan_term_months": [12, 24, 36, 48, 60, 72][index % 6],
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "Yes" if index % 9 == 0 else "No", "previous_application_declined": "No",
            "region": "London", "employment_status": "Permanent",
            "credit_history": CATEGORIES["credit_history"][index % 5],
            "checking_account_status": CATEGORIES["checking_account_status"][index % 4],
            "loan_purpose": "Car", "application_channel": "Online",
        })
    return pd.DataFrame(rows)


def test_affordability_ratio_is_the_monthly_principal_share_of_monthly_income(applicants):
    """I check the ratio is the monthly principal divided by monthly income."""
    features = study.AffordabilityFeatures(affordability=True).fit(applicants)
    transformed = features.transform(applicants)
    expected = (applicants.loan_amount_gbp / applicants.loan_term_months) / (applicants.annual_income_gbp / 12)
    np.testing.assert_allclose(transformed[study.AFFORDABILITY], expected)
    assert features.get_feature_names_out()[-1] == study.AFFORDABILITY
    assert study.AFFORDABILITY not in study.AffordabilityFeatures().fit(applicants).transform(applicants)


@pytest.mark.parametrize("series", ["logistic_baseline", "logistic_affordability", "ebm_baseline", "ebm_affordability"])
def test_pipelines_add_only_the_ratio_and_ignore_audit_identity_and_outcome(applicants, series):
    """I check each series adds only the ratio and never uses the ID, label or audit attributes."""
    pipeline = study.make_pipeline(series).fit(applicants[study.INPUT_COLUMNS], applicants[TARGET])
    names = study.input_names(pipeline)
    assert len(names) == (48 if "affordability" in series else 47)
    assert (study.AFFORDABILITY in names) == ("affordability" in series)
    changed = applicants.copy()
    for excluded in [ID_COL, TARGET, *PROTECTED]:
        changed[excluded] = "changed audit, identity or outcome"
    np.testing.assert_array_equal(pipeline.predict_proba(applicants), pipeline.predict_proba(changed))
    with pytest.raises(ValueError):
        study.make_pipeline("ebm_monotone")


def test_monotone_copy_follows_declared_directions_and_leaves_the_original_fit_unchanged(applicants):
    """I check each monotone copy follows its declared directions and leaves the unconstrained fit untouched."""
    fitted = study.fit_all(applicants[INPUT_COLUMNS], applicants[TARGET])
    for unconstrained, constrained in [("ebm_baseline", "ebm_monotone"), ("ebm_affordability", "ebm_affordability_monotone")]:
        original, monotone = fitted[unconstrained], fitted[constrained]
        names = study.input_names(original)
        assert names == study.input_names(monotone)
        for index, name in enumerate(names):
            before = np.asarray(original.named_steps["model"].term_scores_[index])
            after = np.asarray(monotone.named_steps["model"].term_scores_[index])
            steps = np.diff(after[1:-1])
            if name in study.INCREASING:
                assert (steps >= -1e-12).all(), name
            elif name in study.DECREASING:
                assert (steps <= 1e-12).all(), name
            else:
                np.testing.assert_array_equal(before, after)
    # Deriving the monotone copy must not alter the unconstrained model it came from.
    refit = study._fit(study.make_pipeline("ebm_baseline"), applicants[INPUT_COLUMNS], applicants[TARGET])
    np.testing.assert_allclose(refit.predict_proba(applicants), fitted["ebm_baseline"].predict_proba(applicants))


def test_protocol_mismatch_and_reserved_test_path_are_refused_before_reading(tmp_path, monkeypatch):
    """I check a changed plan or the test file is refused before any data is read."""
    def refuse(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("A CSV was read before the run was refused.")
    monkeypatch.setattr(study.pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="(?i)reserved.*test"):
        study.run_study(tmp_path / "test.csv", tmp_path / "out", outer_splits=2, inner_splits=2)
    monkeypatch.setattr(study, "INCREASING", study.INCREASING[:-1])
    with pytest.raises(ValueError, match="prespecified"):
        study.run_study(tmp_path / "train.csv", tmp_path / "out", outer_splits=2, inner_splits=2)
    assert not (tmp_path / "out").exists()


def test_reproducible_nested_run_fits_only_on_training_rows(tmp_path, monkeypatch, applicants):
    """I check two runs match exactly and no model is ever fitted on its validation rows."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    original_fit, fit_rows = study._fit, []
    def record(pipeline, records, labels):
        """I record which rows each fit used, then fit as normal."""
        fit_rows.append(frozenset(records.index))
        return original_fit(pipeline, records, labels)
    with monkeypatch.context() as patch:
        patch.setattr(study, "_fit", record)
        first = study.run_study(training, tmp_path / "first", outer_splits=2, inner_splits=2)
    study.run_study(training, tmp_path / "second", outer_splits=2, inner_splits=2)
    distinct = sum(series not in study.UNCONSTRAINED_OF for series in study.SERIES)
    expected = Counter()
    splits = list(StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE).split(applicants, applicants[TARGET]))
    for fold, (outer_train, outer_validation) in enumerate(splits, 1):
        expected[frozenset(outer_train)] += distinct
        assert first["predictions"].index[first["predictions"].fold.eq(fold)].tolist() == outer_validation.tolist()
        for inner_train, _ in StratifiedKFold(2, shuffle=True, random_state=RANDOM_STATE + fold).split(
                applicants.iloc[outer_train], applicants[TARGET].iloc[outer_train]):
            expected[frozenset(outer_train[inner_train])] += distinct
    assert Counter(fit_rows) == expected
    for path in (tmp_path / "first").iterdir():
        assert path.read_bytes() == (tmp_path / "second" / path.name).read_bytes(), path.name
    predictions = first["predictions"]
    for series in study.SERIES:
        for label in ("5pct", "2_5pct"):
            np.testing.assert_array_equal(predictions[f"{series}_{label}_prediction"],
                                          predictions[f"{series}_probability"].ge(predictions[f"{series}_{label}_cutoff"]).astype(int))
    metadata = json.loads((tmp_path / "first" / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["final_test_used"] is False
    assert metadata["live_app_changed"] is False and metadata["selected_series"] is None
    for name, digest in metadata["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
