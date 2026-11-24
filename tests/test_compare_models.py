"""My tests for the training-only comparison, fold isolation and saved-tree explanations."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.studies import compare_models as comparison
from src.core.config import ID_COL, PROTECTED, TARGET
from src.core.preprocessing import ApplicationFeatures, INPUT_COLUMNS, NUMERIC_COLUMNS


MODEL_NAMES = {
    "dummy", "logistic_regression", "decision_tree", "hist_gradient_boosting",
    "random_forest",
}
REPORT_FILES = {
    "comparison_cv_folds.csv", "comparison_cv_summary.csv",
    "comparison_oof_predictions.csv", "comparison_calibration.csv",
    "comparison_metadata.json", "model_comparison.md", "decision_tree_rules.txt",
}


@pytest.fixture
def applicants():
    """This gives me twenty valid records with observed, missing and structural-zero savings."""
    rows = []
    for index in range(20):
        no_account = index % 5 == 0
        row = {
            "num_dependents": index % 3,
            "months_in_current_job": 12 + index,
            "annual_income_gbp": 24000 + 1000 * index,
            "monthly_expenses_gbp": 800 + 30 * index,
            "years_at_current_address": np.nan if index in {1, 11} else 1 + index,
            "existing_debt_gbp": index * 250,
            "num_existing_credit_lines": 1 + index % 3,
            "num_late_payments_24m": index % 2,
            "savings_balance_gbp": (
                0 if no_account else np.nan if index in {3, 13} else 100 * index
            ),
            "loan_amount_gbp": 5000,
            "loan_term_months": 24,
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "No",
            "previous_application_declined": "No",
            "region": "London",
            "employment_status": "Permanent",
            "credit_history": "All paid on time",
            "checking_account_status": "No account",
            "loan_purpose": "Car",
            "application_channel": "Online",
            ID_COL: f"SYNTHETIC-{index:03d}",
            TARGET: index % 2,
        }
        for column in PROTECTED:
            row[column] = f"audit-{index % 3}"
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def quick_candidates(monkeypatch):
    """I keep integration checks small while still exercising nonconstant trees."""
    original = comparison.make_candidates

    # Small leaves let the trees split this fixture. Fewer trees and iterations keep the test quick.
    def make_small_candidates():
        """This gives me the usual candidates, made small enough for a quick test run."""
        candidates = original()
        candidates["decision_tree"].set_params(model__min_samples_leaf=2)
        candidates["hist_gradient_boosting"].set_params(
            model__max_iter=4, model__min_samples_leaf=2,
        )
        candidates["random_forest"].set_params(
            model__n_estimators=8, model__min_samples_leaf=2, model__max_depth=3,
        )
        return candidates

    monkeypatch.setattr(comparison, "make_candidates", make_small_candidates)


@pytest.mark.parametrize("kind", ["named", "mixed_case", "symlink", "configured_symlink"])
def test_final_test_split_is_refused_before_any_csv_read(tmp_path, monkeypatch, kind):
    """I check the test file is refused, by name or link, before any data is read."""
    processed = tmp_path / "processed"
    processed.mkdir()
    monkeypatch.setattr(comparison, "PROCESSED_DIR", processed)
    if kind == "named":
        supplied = tmp_path / "test.csv"
    elif kind == "mixed_case":
        supplied = tmp_path / "TeSt.CsV"
    else:
        target_dir = processed if kind == "configured_symlink" else tmp_path / "holdout"
        target_dir.mkdir(exist_ok=True)
        final_test = target_dir / "test.csv"
        final_test.write_text("This final split must never be read.\n")
        # A different filename can still point to the reserved test split.
        supplied = tmp_path / "apparently_training.csv"
        supplied.symlink_to(final_test)

    def unexpected_read(*args, **kwargs):
        """I make the test fail if any CSV is read before the refusal."""
        pytest.fail("Final-test refusal must happen before pd.read_csv is called.")

    monkeypatch.setattr(comparison.pd, "read_csv", unexpected_read)
    with pytest.raises(ValueError, match="(?i)final test"):
        comparison.run_comparison(
            supplied, tmp_path / "reports", tmp_path / "tree.joblib", n_splits=2,
        )
    assert not (tmp_path / "reports").exists()
    assert not (tmp_path / "tree.joblib").exists()


def test_reproducible_oof_outputs_use_only_training_and_the_same_folds(
    tmp_path, monkeypatch, applicants, quick_candidates,
):
    """I check two runs match exactly, read only the training file and give every model the same folds."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    real_read_csv = pd.read_csv
    original_fit = ApplicationFeatures.fit
    fit_snapshots = []
    dataset_reads = []

    def training_only(path, *args, **kwargs):
        """I make the test fail if any file other than the training file is opened."""
        assert Path(path).resolve() == training.resolve(), (
            "The comparison attempted to open a dataset other than its supplied training file."
        )
        dataset_reads.append(Path(path).resolve())
        return real_read_csv(path, *args, **kwargs)

    # I record the real fit rows and the median learned from them.
    def record_feature_fit(self, records, y=None):
        """I record the rows and fill value of each preparation fit, then fit as normal."""
        result = original_fit(self, records, y)
        fit_snapshots.append((records.copy(), self.savings_median_))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(comparison.pd, "read_csv", training_only)
        patch.setattr(ApplicationFeatures, "fit", record_feature_fit)
        first = comparison.run_comparison(
            training, tmp_path / "first", tmp_path / "first.joblib", n_splits=2,
        )
        first_fits = fit_snapshots.copy()
        second = comparison.run_comparison(
            training, tmp_path / "second", tmp_path / "second.joblib", n_splits=2,
        )
    # Each run opens the same training file once and writes the same reports.
    assert dataset_reads == [training.resolve(), training.resolve()]
    pd.testing.assert_frame_equal(first, second)
    for filename in REPORT_FILES:
        assert (tmp_path / "first" / filename).read_bytes() == (
            tmp_path / "second" / filename
        ).read_bytes(), filename

    oof = pd.read_csv(tmp_path / "first/comparison_oof_predictions.csv")
    assert len(oof) == len(applicants)
    assert oof[ID_COL].is_unique
    assert set(oof["fold"]) == {1, 2}
    pd.testing.assert_frame_equal(
        oof[[ID_COL, *PROTECTED, TARGET]],
        applicants[[ID_COL, *PROTECTED, TARGET]],
        check_dtype=False,
    )
    folds = pd.read_csv(tmp_path / "first/comparison_cv_folds.csv")
    assert set(folds["model"]) == MODEL_NAMES
    assert not folds.duplicated(["model", "fold"]).any()
    assert len(folds) == 2 * len(MODEL_NAMES)
    summary = pd.read_csv(tmp_path / "first/comparison_cv_summary.csv")
    assert {"model", "metric", "mean", "std", "pooled_oof"} <= set(summary.columns)
    assert not summary.duplicated(["model", "metric"]).any()
    assert set(summary["model"]) == MODEL_NAMES
    assert np.isfinite(summary[["mean", "std", "pooled_oof"]]).all().all()
    # I cross-check ROC-AUC and Brier score against the saved validation probabilities.
    indexed = summary.set_index(["model", "metric"])
    for name in MODEL_NAMES:
        probability = oof[f"{name}_probability"]
        assert probability.between(0, 1).all()
        np.testing.assert_array_equal(
            oof[f"{name}_prediction"], (probability >= 0.5).astype(int),
        )
        assert indexed.loc[(name, "roc_auc"), "pooled_oof"] == pytest.approx(
            roc_auc_score(oof[TARGET], probability), abs=1e-9,
        )
        assert indexed.loc[(name, "brier_score"), "pooled_oof"] == pytest.approx(
            brier_score_loss(oof[TARGET], probability), abs=1e-9,
        )
        for fold in (1, 2):
            row = folds.loc[folds["model"].eq(name) & folds["fold"].eq(fold)].iloc[0]
            held_out = oof["fold"].eq(fold)
            assert row["validation_rows"] == held_out.sum()
            assert row["fit_rows"] == (~held_out).sum()
            assert row["roc_auc"] == pytest.approx(
                roc_auc_score(oof.loc[held_out, TARGET], probability[held_out]), abs=1e-9,
            )
        scores = folds.loc[folds["model"].eq(name), "roc_auc"]
        assert indexed.loc[(name, "roc_auc"), "mean"] == pytest.approx(scores.mean(), abs=1e-9)
        assert indexed.loc[(name, "roc_auc"), "std"] == pytest.approx(scores.std(ddof=1), abs=1e-9)
    np.testing.assert_allclose(oof["dummy_probability"], 0.5)

    # I observe real fits instead of substituting a dummy estimator: every model
    # must fit on exactly the complement of the fold it subsequently predicts.
    expected_fit_groups = {
        frozenset(oof.index[oof["fold"].ne(fold)]) for fold in (1, 2)
    }
    # The fit on all training rows saves the tree. This check counts only the fold fits.
    fold_fits = [(records, median) for records, median in first_fits if len(records) < len(applicants)]
    counts = Counter(frozenset(records.index) for records, _ in fold_fits)
    assert counts == Counter({group: len(MODEL_NAMES) for group in expected_fit_groups})
    for records, fitted_median in fold_fits:
        assert records.columns.tolist() == INPUT_COLUMNS
        holders = records.loc[records["has_savings_account"].eq("Yes"), "savings_balance_gbp"]
        assert fitted_median == holders.median()

    # Every model's calibration bins should account for all validation predictions.
    calibration = pd.read_csv(tmp_path / "first/comparison_calibration.csv")
    assert set(calibration["model"]) == MODEL_NAMES
    assert calibration.groupby("model")["count"].sum().to_dict() == {
        name: len(applicants) for name in MODEL_NAMES
    }
    metadata = json.loads((tmp_path / "first/comparison_metadata.json").read_text())
    assert metadata["test_set_used"] is False
    assert metadata["cv_folds"] == 2
    assert set(metadata["model_parameters"]) == MODEL_NAMES
    assert metadata["model_parameters"]["random_forest"] == (
        comparison.make_candidates()["random_forest"].named_steps["model"].get_params()
    )
    assert {ID_COL, TARGET, *PROTECTED} <= set(metadata["excluded_columns"])
    assert metadata["source_sha256"]["studies/compare_models.py"] == hashlib.sha256(
        Path(comparison.__file__).read_bytes()
    ).hexdigest()
    names = metadata["feature_names"]
    if isinstance(names, dict):
        names = [name for group in names.values() for name in group]
    assert names
    assert not any(
        excluded in feature for excluded in (ID_COL, TARGET, *PROTECTED) for feature in names
    )

    report = (tmp_path / "first/model_comparison.md").read_text()
    table_rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in report.splitlines() if line.startswith("|")
    ]
    labels = {
        "Dummy", "Logistic regression", "Shallow decision tree",
        "Histogram gradient boosting", "Random forest",
    }
    metric_header = next(row for row in table_rows if row[0] == "Metric")
    assert set(metric_header[1:]) == labels
    error_labels = {
        row[0] for row in table_rows
        if len(row) == 5 and all(cell.isdigit() for cell in row[1:])
    }
    assert error_labels == labels


@pytest.mark.parametrize("name", ["decision_tree", "hist_gradient_boosting", "random_forest"])
def test_tree_preprocessing_learns_imputation_from_fit_rows_only(applicants, name, quick_candidates):
    """I check the tree models learn their fill values from fitting rows only, ignoring structural zeros."""
    fit = applicants.iloc[:10].copy()
    # Two account holders determine the median; structural zeros must not enter it.
    fit["has_savings_account"] = "No"
    fit["savings_balance_gbp"] = 0.0
    fit.loc[[1, 2, 3], "has_savings_account"] = "Yes"
    fit.loc[[1, 2, 3], "savings_balance_gbp"] = [100.0, 300.0, np.nan]
    fit["years_at_current_address"] = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    candidate = clone(comparison.make_candidates()[name])
    fitted = candidate.fit(fit, fit[TARGET])
    preprocessor = fitted.named_steps["preprocessing"]
    features = preprocessor.named_steps["features"]
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    address_position = NUMERIC_COLUMNS.index("years_at_current_address")
    assert features.savings_median_ == 200.0
    assert numeric.named_steps["imputer"].statistics_[address_position] == 6.0

    # The large values would shift either median if validation rows leaked into fitting.
    validation = applicants.iloc[10:].copy()
    validation["has_savings_account"] = "Yes"
    validation["savings_balance_gbp"] = 1_000_000.0
    validation.loc[11, "savings_balance_gbp"] = np.nan
    validation["years_at_current_address"] = 1_000_000.0
    validation.loc[11, "years_at_current_address"] = np.nan
    transformed = preprocessor.transform(validation)
    feature_names = preprocessor.get_feature_names_out().tolist()
    missing_position = validation.index.get_loc(11)
    assert transformed[missing_position, feature_names.index("numeric__savings_balance_gbp")] == 200.0
    assert transformed[missing_position, feature_names.index("numeric__years_at_current_address")] == 6.0
    assert features.transform(fit).loc[0, "savings_balance_gbp"] == 0.0
    before = fitted.predict_proba(validation)
    changed_audits = validation.copy()
    for column in (ID_COL, TARGET, *PROTECTED):
        changed_audits[column] = "changed audit or label"
    np.testing.assert_array_equal(before, fitted.predict_proba(changed_audits))
    assert features.savings_median_ == 200.0
    assert numeric.named_steps["imputer"].statistics_[address_position] == 6.0
    assert not any(
        excluded in feature
        for excluded in (ID_COL, TARGET, *PROTECTED)
        for feature in feature_names
    )


def test_saved_tree_reloads_and_rules_use_gbp_units(
    tmp_path, monkeypatch, applicants, quick_candidates,
):
    # Only income varies, so a useful tree has an identifiable GBP split. The
    # fixed production leaf size is lowered by quick_candidates for this 20-row test.
    """I check the saved tree reloads and its printed rules use pounds, not scaled values."""
    records = pd.concat([applicants.iloc[[1]]] * 20, ignore_index=True)
    records[ID_COL] = [f"INCOME-{index:03d}" for index in range(20)]
    records["annual_income_gbp"] = 10_000 + 1_000 * np.arange(20)
    records["monthly_expenses_gbp"] = 0.0
    records["existing_debt_gbp"] = 0.0
    records["years_at_current_address"] = 2.0
    records[TARGET] = [1] * 10 + [0] * 10
    training = tmp_path / "train.csv"
    records.to_csv(training, index=False)
    saved = tmp_path / "tree.joblib"
    # I capture the fitted pipeline at save time to check the round trip against it.
    captured = []
    original_dump = joblib.dump

    def capture_dump(value, filename, *args, **kwargs):
        """I keep a copy of the saved tree model, then save as normal."""
        if Path(filename) == saved:
            captured.append(value)
        return original_dump(value, filename, *args, **kwargs)

    monkeypatch.setattr(comparison.joblib, "dump", capture_dump)
    comparison.run_comparison(training, tmp_path / "reports", saved, n_splits=2)
    assert len(captured) == 1
    restored = joblib.load(saved)
    np.testing.assert_array_equal(
        captured[0].predict_proba(records), restored.predict_proba(records),
    )
    np.testing.assert_array_equal(restored.predict(records), records[TARGET])
    tree = restored.named_steps["model"]
    names = restored.named_steps["preprocessing"].get_feature_names_out().tolist()
    split_nodes = tree.tree_.feature >= 0
    assert split_nodes.any()
    assert {names[index] for index in tree.tree_.feature[split_nodes]} == {"numeric__annual_income_gbp"}
    np.testing.assert_allclose(tree.tree_.threshold[split_nodes], [19_500.0])
    # I check both branches in the report against the actual split in pounds.
    written_rules = (tmp_path / "reports/decision_tree_rules.txt").read_text()
    assert re.search(r"numeric__annual_income_gbp <= 19500(?:\.0+)?(?:\s|:)", written_rules)
    assert re.search(r"numeric__annual_income_gbp > 19500(?:\.0+)?(?:\s|\))", written_rules)
    assert "default_probability=1" in written_rules
    assert "default_probability=0" in written_rules


def test_tree_leaf_tie_explanation_uses_the_comparison_probability_cutoff(
    tmp_path, applicants, quick_candidates,
):
    # Identical model inputs prevent splitting. A balanced training population
    # gives a 0.5 leaf probability, at which sklearn's class argmax chooses zero.
    """I check a leaf exactly at the cutoff is described as flagged, matching the comparison."""
    records = pd.concat([applicants.iloc[[2]]] * 20, ignore_index=True)
    records[ID_COL] = [f"TIE-{index:03d}" for index in range(20)]
    records[TARGET] = [0, 1] * 10
    training = tmp_path / "train.csv"
    records.to_csv(training, index=False)
    saved = tmp_path / "tree.joblib"
    comparison.run_comparison(training, tmp_path / "reports", saved, n_splits=2)
    tree_pipeline = joblib.load(saved)
    np.testing.assert_array_equal(tree_pipeline.predict(records), np.zeros(20, dtype=int))
    np.testing.assert_allclose(tree_pipeline.predict_proba(records)[:, 1], 0.5)
    # The comparison flags scores at or above 0.5, including this tie.
    oof = pd.read_csv(tmp_path / "reports/comparison_oof_predictions.csv")
    np.testing.assert_allclose(oof["decision_tree_probability"], 0.5)
    np.testing.assert_array_equal(oof["decision_tree_prediction"], np.ones(20, dtype=int))
    rules = (tmp_path / "reports/decision_tree_rules.txt").read_text()
    leaves = [line for line in rules.splitlines() if "leaf:" in line]
    assert len(leaves) == 1
    assert "default_probability=0.5," in leaves[0]
    assert "default_flag_at_0.5=1" in leaves[0]
