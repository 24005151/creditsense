"""I check that tuning choices stay inside the nested development folds."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.studies import tune_logistic_policy as study
from src.core.config import ID_COL, PROTECTED, TARGET
from src.core.preprocessing import INPUT_COLUMNS


@pytest.fixture
def applicants():
    """This gives me a small set of made-up applications for fast test runs."""
    rows = []
    for i in range(48):
        row = dict(num_dependents=i % 3, months_in_current_job=12 + i,
                   annual_income_gbp=24000 + 700 * i, monthly_expenses_gbp=800 + 20 * i,
                   years_at_current_address=np.nan if i % 11 == 0 else 1 + i / 3,
                   existing_debt_gbp=300 * i, num_existing_credit_lines=1 + i % 3,
                   num_late_payments_24m=i % 4, savings_balance_gbp=np.nan if i % 13 == 0 else 100 * i,
                   loan_amount_gbp=5000, loan_term_months=24, has_savings_account="Yes",
                   has_guarantor="No", previous_application_declined="No", region="London",
                   employment_status="Permanent", credit_history="All paid on time",
                   checking_account_status="No account", loan_purpose="Car", application_channel="Online")
        row[ID_COL], row[TARGET] = f"TUNE-{i:03d}", i % 2
        row.update({attribute: f"audit-{i % 3}" for attribute in PROTECTED})
        rows.append(row)
    return pd.DataFrame(rows)


def test_new_terms_preserve_original_values_and_exclude_audits(applicants):
    """I check the log-ratio variant only adds columns and never uses the audit attributes."""
    original = study.make_candidate("original_ratios", 1.0).fit(applicants, applicants[TARGET])
    extra = study.make_candidate("original_ratios_plus_log1p_ratios", 1.0).fit(applicants, applicants[TARGET])
    original_pre = original.named_steps["preprocessing"]
    extra_pre = extra.named_steps["preprocessing"]
    old_names, new_names = map(list, (original_pre.get_feature_names_out(), extra_pre.get_feature_names_out()))
    added = {f"numeric__{column}" for column in study.LOG_COLUMNS}
    assert set(new_names) - set(old_names) == added
    assert len(new_names) == len(old_names) + 2
    positions = [new_names.index(name) for name in old_names]
    np.testing.assert_allclose(original_pre.transform(applicants), extra_pre.transform(applicants)[:, positions])
    derived = extra_pre.named_steps["features"].transform(applicants)
    for ratio, logarithm in zip(study.RATIO_COLUMNS, study.LOG_COLUMNS):
        np.testing.assert_allclose(derived[logarithm], np.log1p(derived[ratio]))
    changed = applicants.copy()
    for attribute in [ID_COL, TARGET, *PROTECTED]:
        changed[attribute] = "changed"
    np.testing.assert_array_equal(extra.predict_proba(applicants), extra.predict_proba(changed))
    assert extra.named_steps["model"].class_weight is None


def test_selection_ties_use_declared_priority():
    """I check ties between settings are broken in the order declared in the plan."""
    row = dict(tp=10, fp=2, average_precision=0.8, feature_variant="original_ratios", C=0.1)
    worse = [dict(row, tp=9), dict(row, fp=3), dict(row, average_precision=0.7),
             dict(row, feature_variant=study.FEATURE_VARIANTS[1]), dict(row, C=1.0)]
    assert all(study.selection_key(row) < study.selection_key(other) for other in worse)


def test_cutoff_keeps_ties_and_can_choose_no_flags():
    """I check the cutoff keeps ties together and can flag no one if the budget requires it."""
    scores = np.array([0.8, 0.8, 0.9, 0.4])
    labels = np.array([0, 0, 1, 1])
    cutoff = study.cutoff_for_budget(scores, labels, 1)
    assert cutoff == 0.9
    assert ((scores >= cutoff) & (labels == 0)).sum() == 0
    assert study.cutoff_for_budget(np.array([0.5, 0.5]), np.array([0, 1]), 0) == float("inf")


@pytest.mark.parametrize("linked", [False, True])
def test_reserved_path_rejected_before_read(tmp_path, monkeypatch, linked):
    """I check the test file, or a link to it, is refused before reading."""
    reserved = tmp_path / "test.csv"
    reserved.write_text("must not read")
    path = reserved
    if linked:
        path = tmp_path / "train.csv"
        path.symlink_to(reserved)
    monkeypatch.setattr(study.pd, "read_csv", lambda *a, **k: pytest.fail("Test split was read"))
    with pytest.raises(ValueError, match="reserved test"):
        study.run_tuning(path, tmp_path / "reports", outer_splits=2, inner_splits=2)


def test_nested_isolation_reproduction_and_counts(applicants, tmp_path, monkeypatch):
    """I check the nested study never fits on validation rows, reproduces exactly and counts correctly."""
    train = tmp_path / "train.csv"
    applicants.to_csv(train, index=False)
    original_fit = study._fit
    original_choose = study.choose_inner_candidate
    fits, selections = [], []
    active_reports = [tmp_path / "first"]

    def record_fit(pipeline, X, y):
        """I check the plan was saved before this fit and the inputs are right, then fit as normal."""
        declared = json.loads((active_reports[0] / "tuning_metadata.json").read_text())
        assert declared["status"] == "protocol saved before fitting"
        assert declared["protocol"]["logistic_C_grid"] == [0.1, 1.0, 10.0]
        assert list(X.columns) == INPUT_COLUMNS
        fits.append(set(X.index))
        return original_fit(pipeline, X, y)

    def record_selection(X, y, outer_fold, inner_splits):
        # This helper receives only outer training data. No outer labels or scores
        # are available when it selects the six settings and their cutoffs.
        """I record which rows chose the inner settings, then choose as normal."""
        selections.append((outer_fold, set(X.index), set(y.index)))
        return original_choose(X, y, outer_fold, inner_splits)

    monkeypatch.setattr(study, "_fit", record_fit)
    monkeypatch.setattr(study, "choose_inner_candidate", record_selection)
    first = study.run_tuning(train, tmp_path / "first", outer_splits=2, inner_splits=2)
    outer = list(StratifiedKFold(2, shuffle=True, random_state=42).split(applicants, applicants[TARGET]))
    assert len(fits) == 28
    for fold, (fit_rows, validation_rows) in enumerate(outer, 1):
        assert selections[fold - 1] == (fold, set(fit_rows), set(fit_rows))
        for fit_indices in fits[(fold - 1) * 14:fold * 14]:
            assert fit_indices.issubset(set(fit_rows))
            assert not fit_indices.intersection(validation_rows)
        assert fits[fold * 14 - 2:fold * 14] == [set(fit_rows), set(fit_rows)]
    active_reports[0] = tmp_path / "second"
    second = study.run_tuning(train, active_reports[0], outer_splits=2, inner_splits=2)
    pd.testing.assert_frame_equal(first["predictions"], second["predictions"])
    pd.testing.assert_frame_equal(first["inner_candidates"], second["inner_candidates"])
    assert first["metadata"]["protocol_sha256"] == second["metadata"]["protocol_sha256"]
    assert len(first["inner_candidates"]) == 12
    assert (first["inner_candidates"].fp <= first["inner_candidates"].inner_false_flag_cap).all()
    predicted = first["predictions"]
    assert predicted[ID_COL].is_unique and len(predicted) == len(applicants)
    assert set(predicted.fold) == {1, 2}
    for strategy in ["baseline", "selected"]:
        np.testing.assert_array_equal(predicted[f"{strategy}_prediction"],
                                      predicted[f"{strategy}_probability"] >= predicted[f"{strategy}_cutoff"])
        result = first["metadata"]["pooled_outer_results"][strategy]
        assert sum(result[key] for key in ["tp", "tn", "fp", "fn"]) == len(applicants)
        assert first["calibration"].loc[first["calibration"].model.eq(strategy), "count"].sum() == len(applicants)
    assert set(first["groups"].attribute) == set(PROTECTED)
    assert set(first["folds"].loc[first["folds"].strategy.eq("baseline"), "C"]) == {1.0}
    metadata = json.loads((tmp_path / "first/tuning_metadata.json").read_text())
    assert metadata["status"] == "complete"
    assert metadata["final_test_used"] is False and metadata["selected_model_saved"] is False
    assert all(path.name.startswith("tuning_") for path in (tmp_path / "first").iterdir())
