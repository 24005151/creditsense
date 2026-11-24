"""My feature-isolation and fold-isolation tests for the ratio ablation."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.studies import compare_ratios as comparison
from src.core.config import ID_COL, PROTECTED, TARGET
from src.core.preprocessing import INPUT_COLUMNS, NUMERIC_COLUMNS, RATIO_COLUMNS


VARIANTS = {"with_ratios", "without_ratios"}
RATIO_FEATURES = {f"numeric__{column}" for column in RATIO_COLUMNS}
REPORT_FILES = {
    "ratio_cv_folds.csv", "ratio_cv_summary.csv", "ratio_oof_predictions.csv",
    "ratio_calibration.csv", "ratio_metadata.json", "ratio_ablation.md",
}


@pytest.fixture
def applicants():
    # I use synthetic records with both target classes and separate audit fields.
    """This gives me a small set of made-up applications for fast test runs."""
    rows = []
    for index in range(20):
        no_account = index % 5 == 0
        row = {
            "num_dependents": index % 3, "months_in_current_job": 12 + index,
            "annual_income_gbp": 24000 + 1000 * index,
            "monthly_expenses_gbp": 800 + 30 * index,
            "years_at_current_address": np.nan if index in {1, 11} else 1 + index,
            "existing_debt_gbp": 250 * index, "num_existing_credit_lines": 1 + index % 3,
            "num_late_payments_24m": index % 2,
            "savings_balance_gbp": (
                0 if no_account else np.nan if index in {3, 13} else 100 * index
            ),
            "loan_amount_gbp": 5000, "loan_term_months": 24,
            "has_savings_account": "No" if no_account else "Yes",
            "has_guarantor": "No", "previous_application_declined": "No",
            "region": "London", "employment_status": "Permanent",
            "credit_history": "All paid on time", "checking_account_status": "No account",
            "loan_purpose": "Car", "application_channel": "Online",
            ID_COL: f"RATIO-{index:03d}", TARGET: index % 2,
        }
        row.update({column: f"audit-{index % 3}" for column in PROTECTED})
        rows.append(row)
    return pd.DataFrame(rows)


def prediction_scores(labels, probabilities):
    # I recalculate the exported scores directly from labels and probabilities.
    """This gives me expected scores at the 50% reference, worked out directly for comparison."""
    predicted = (np.asarray(probabilities) >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(labels, probabilities),
        "average_precision": average_precision_score(labels, probabilities),
        "brier_score": brier_score_loss(labels, probabilities),
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "false_positive_rate": fp / (fp + tn),
        "accuracy": np.mean(predicted == np.asarray(labels)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def test_variants_drop_only_the_two_ratio_features(applicants):
    """I check the without-ratios variant drops only the two ratios."""
    variants = comparison.make_variants()
    assert set(variants) == VARIANTS
    with_ratios = variants["with_ratios"]
    without_ratios = variants["without_ratios"]
    assert isinstance(with_ratios.named_steps["model"], LogisticRegression)
    assert isinstance(without_ratios.named_steps["model"], LogisticRegression)
    assert with_ratios.named_steps["model"].get_params() == without_ratios.named_steps["model"].get_params()
    assert with_ratios.named_steps["model"].class_weight is None
    with_ratios.fit(applicants, applicants[TARGET])
    without_ratios.fit(applicants, applicants[TARGET])
    with_preprocessor = with_ratios.named_steps["preprocessing"]
    without_preprocessor = without_ratios.named_steps["preprocessing"]
    names_with = with_preprocessor.get_feature_names_out().tolist()
    names_without = without_preprocessor.get_feature_names_out().tolist()
    assert set(names_with) - set(names_without) == RATIO_FEATURES
    assert [name for name in names_with if name not in RATIO_FEATURES] == names_without
    assert len(names_with) == len(names_without) + 2
    # Matching feature names alone would miss changes to their transformed values.
    common_positions = [names_with.index(name) for name in names_without]
    np.testing.assert_allclose(
        with_preprocessor.transform(applicants)[:, common_positions],
        without_preprocessor.transform(applicants), atol=1e-12, rtol=1e-12,
    )
    # Both versions build the same raw features. The difference is which columns reach the model.
    pd.testing.assert_frame_equal(
        with_preprocessor.named_steps["features"].transform(applicants),
        without_preprocessor.named_steps["features"].transform(applicants),
    )
    for pipeline in variants.values():
        names = pipeline.named_steps["preprocessing"].get_feature_names_out()
        assert not any(
            excluded in name for excluded in (ID_COL, TARGET, *PROTECTED) for name in names
        )
        expected = pipeline.predict_proba(applicants)
        changed_audits = applicants.copy()
        for column in (ID_COL, TARGET, *PROTECTED):
            changed_audits[column] = "changed audit or label"
        np.testing.assert_array_equal(expected, pipeline.predict_proba(changed_audits))


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_validation_values_do_not_change_imputation_or_scaling(applicants, variant):
    """I check records being scored never change the fill values or the scaling."""
    fit = applicants.iloc[:10].copy()
    fit["has_savings_account"] = "No"
    fit["savings_balance_gbp"] = 0.0
    fit.loc[[1, 2, 3], "has_savings_account"] = "Yes"
    fit.loc[[1, 2, 3], "savings_balance_gbp"] = [100.0, 300.0, np.nan]
    fit["years_at_current_address"] = [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    pipeline = comparison.make_variants()[variant].fit(fit, fit[TARGET])
    preprocessor = pipeline.named_steps["preprocessing"]
    features = preprocessor.named_steps["features"]
    numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
    scaler = numeric.named_steps["scaler"]
    columns = numeric.named_steps["imputer"].feature_names_in_.tolist()
    address_position = columns.index("years_at_current_address")
    savings_position = columns.index("savings_balance_gbp")
    assert features.savings_median_ == 200.0
    assert numeric.named_steps["imputer"].statistics_[address_position] == 6.0
    # The scaler should learn from the completed training values, including imputed balances.
    assert scaler.mean_[savings_position] == 60.0
    assert scaler.mean_[address_position] == pytest.approx(5.8)
    # I save the training statistics before scoring validation rows with much larger values.
    expected_mean, expected_scale = scaler.mean_.copy(), scaler.scale_.copy()
    validation = applicants.iloc[10:].copy()
    validation["has_savings_account"] = "Yes"
    validation["savings_balance_gbp"] = 1_000_000.0
    validation["years_at_current_address"] = 1_000_000.0
    validation.loc[11, ["savings_balance_gbp", "years_at_current_address"]] = np.nan
    validation["annual_income_gbp"] = 1_000_000.0
    transformed = preprocessor.transform(validation)
    names = preprocessor.get_feature_names_out().tolist()
    missing_row = validation.index.get_loc(11)
    assert transformed[missing_row, names.index("numeric__savings_balance_gbp")] == pytest.approx(
        (200.0 - expected_mean[savings_position]) / expected_scale[savings_position]
    )
    assert transformed[missing_row, names.index("numeric__years_at_current_address")] == pytest.approx(
        (6.0 - expected_mean[address_position]) / expected_scale[address_position]
    )
    pipeline.predict_proba(validation)
    assert features.savings_median_ == 200.0
    np.testing.assert_array_equal(scaler.mean_, expected_mean)
    np.testing.assert_array_equal(scaler.scale_, expected_scale)


@pytest.mark.parametrize("kind", ["named", "mixed_case", "symlink", "configured_symlink"])
def test_final_test_split_is_refused_before_reading(tmp_path, monkeypatch, kind):
    """I check the test file is refused, under any spelling, before any data is read."""
    processed = tmp_path / "processed"
    processed.mkdir()
    monkeypatch.setattr(comparison, "PROCESSED_DIR", processed)
    if kind in {"named", "mixed_case"}:
        supplied = tmp_path / ("test.csv" if kind == "named" else "TeSt.CsV")
    else:
        target_dir = processed if kind == "configured_symlink" else tmp_path / "holdout"
        target_dir.mkdir(exist_ok=True)
        final_test = target_dir / "test.csv"
        final_test.write_text("The final split must not be read.\n")
        # I reject the path if it resolves to the reserved split, regardless of its name.
        supplied = tmp_path / "apparently_training.csv"
        supplied.symlink_to(final_test)

    def unexpected_read(*args, **kwargs):
        """I make the test fail if any CSV is read before the refusal."""
        pytest.fail("The final test split must be refused before pd.read_csv is called.")

    monkeypatch.setattr(comparison.pd, "read_csv", unexpected_read)
    with pytest.raises(ValueError, match="(?i)final test"):
        comparison.run_ratio_comparison(supplied, tmp_path / "reports", n_splits=2)
    assert not (tmp_path / "reports").exists()


def test_reproducible_paired_oof_results_fit_only_training_folds(tmp_path, monkeypatch, applicants):
    """I check two runs match exactly and every fit uses only its training fold."""
    training = tmp_path / "train.csv"
    applicants.to_csv(training, index=False)
    original_read_csv, original_fit = pd.read_csv, Pipeline.fit
    dataset_reads, fitted_pipelines = [], []

    def training_only(path, *args, **kwargs):
        """I make the test fail if any file other than the training file is opened."""
        assert Path(path).resolve() == training.resolve(), "An unrequested dataset was opened."
        dataset_reads.append(Path(path).resolve())
        return original_read_csv(path, *args, **kwargs)

    # I save which rows reached each real pipeline fit.
    def record_fit(self, records, y=None, **kwargs):
        """I record the rows each pipeline was fitted on, then fit as normal."""
        fitted = original_fit(self, records, y, **kwargs)
        if "preprocessing" in self.named_steps:
            fitted_pipelines.append((records.copy(), self))
        return fitted

    with monkeypatch.context() as patch:
        patch.setattr(comparison.pd, "read_csv", training_only)
        patch.setattr(Pipeline, "fit", record_fit)
        first = comparison.run_ratio_comparison(training, tmp_path / "first", n_splits=2)
        first_fits = fitted_pipelines.copy()
        second = comparison.run_ratio_comparison(training, tmp_path / "second", n_splits=2)
    assert dataset_reads == [training.resolve(), training.resolve()]
    pd.testing.assert_frame_equal(first, second)
    for filename in REPORT_FILES:
        assert (tmp_path / "first" / filename).read_bytes() == (tmp_path / "second" / filename).read_bytes()

    oof = pd.read_csv(tmp_path / "first/ratio_oof_predictions.csv")
    assert len(oof) == len(applicants)
    assert oof[ID_COL].is_unique
    assert set(oof["fold"]) == {1, 2}
    pd.testing.assert_frame_equal(
        oof[[ID_COL, *PROTECTED, TARGET]], applicants[[ID_COL, *PROTECTED, TARGET]], check_dtype=False,
    )
    folds = pd.read_csv(tmp_path / "first/ratio_cv_folds.csv")
    assert set(folds["variant"]) == VARIANTS
    assert len(folds) == 2 * len(VARIANTS)
    assert not folds.duplicated(["variant", "fold"]).any()
    summary = pd.read_csv(tmp_path / "first/ratio_cv_summary.csv")
    assert set(summary["variant"]) == VARIANTS
    assert not summary.duplicated(["variant", "metric"]).any()
    indexed = summary.set_index(["variant", "metric"])
    for variant in VARIANTS:
        probability = oof[f"{variant}_probability"]
        assert probability.between(0, 1).all()
        np.testing.assert_array_equal(oof[f"{variant}_prediction"], (probability >= 0.5).astype(int))
        pooled_scores = prediction_scores(oof[TARGET], probability)
        for metric in ("roc_auc", "average_precision", "brier_score", "recall", "precision", "false_positive_rate", "accuracy"):
            assert indexed.loc[(variant, metric), "pooled_oof"] == pytest.approx(pooled_scores[metric], abs=1e-8)
            values = folds.loc[folds["variant"].eq(variant), metric]
            assert indexed.loc[(variant, metric), "mean"] == pytest.approx(values.mean(), abs=1e-8)
            assert indexed.loc[(variant, metric), "std"] == pytest.approx(values.std(ddof=1), abs=1e-8)
        for fold in (1, 2):
            row = folds.loc[folds["variant"].eq(variant) & folds["fold"].eq(fold)].iloc[0]
            held_out = oof["fold"].eq(fold)
            assert row["validation_rows"] == held_out.sum()
            assert row["fit_rows"] == (~held_out).sum()
            assert row["threshold"] == 0.5
            for metric, expected in prediction_scores(oof.loc[held_out, TARGET], probability[held_out]).items():
                assert row[metric] == pytest.approx(expected, abs=1e-8)

    # The expected training rows are all rows outside the fold being scored.
    expected_groups = {frozenset(oof.index[oof["fold"].ne(fold)]) for fold in (1, 2)}
    assert Counter(frozenset(records.index) for records, _ in first_fits) == Counter(
        {group: len(VARIANTS) for group in expected_groups}
    )
    fitted_names = {}
    variant_groups = []
    for records, pipeline in first_fits:
        assert records.columns.tolist() == INPUT_COLUMNS
        preprocessor = pipeline.named_steps["preprocessing"]
        names = preprocessor.get_feature_names_out().tolist()
        variant = "with_ratios" if RATIO_FEATURES <= set(names) else "without_ratios"
        variant_groups.append((variant, frozenset(records.index)))
        fitted_names[variant] = names
        features = preprocessor.named_steps["features"]
        numeric = preprocessor.named_steps["columns"].named_transformers_["numeric"]
        imputer, scaler = numeric.named_steps["imputer"], numeric.named_steps["scaler"]
        holders = records.loc[records["has_savings_account"].eq("Yes"), "savings_balance_gbp"]
        savings_median = holders.median()
        address_median = records["years_at_current_address"].median()
        assert features.savings_median_ == savings_median
        # I rebuild the numeric inputs from the observed fit rows to check what the scaler learned.
        expected_numeric = records[NUMERIC_COLUMNS].copy()
        expected_numeric["savings_balance_gbp"] = expected_numeric["savings_balance_gbp"].fillna(savings_median)
        expected_numeric["years_at_current_address"] = expected_numeric["years_at_current_address"].fillna(address_median)
        expected_numeric["debt_to_annual_income"] = records["existing_debt_gbp"] / records["annual_income_gbp"]
        expected_numeric["expenses_to_monthly_income"] = records["monthly_expenses_gbp"] / (records["annual_income_gbp"] / 12)
        columns = imputer.feature_names_in_.tolist()
        assert imputer.statistics_[columns.index("years_at_current_address")] == address_median
        np.testing.assert_allclose(scaler.mean_, expected_numeric[columns].mean(), atol=1e-10)
        # StandardScaler uses population variance.
        np.testing.assert_allclose(scaler.var_, expected_numeric[columns].var(ddof=0), atol=1e-10)
        fold = next(fold for fold in (1, 2) if frozenset(oof.index[oof["fold"].ne(fold)]) == frozenset(records.index))
        row = folds.loc[folds["variant"].eq(variant) & folds["fold"].eq(fold)].iloc[0]
        assert row["feature_count"] == len(names)
        assert row["savings_median"] == savings_median
        assert row["address_median"] == address_median
    assert Counter(variant_groups) == Counter({(variant, group): 1 for variant in VARIANTS for group in expected_groups})

    calibration = pd.read_csv(tmp_path / "first/ratio_calibration.csv")
    assert set(calibration["variant"]) == VARIANTS
    assert calibration.groupby("variant")["count"].sum().to_dict() == {variant: len(applicants) for variant in VARIANTS}
    metadata = json.loads((tmp_path / "first/ratio_metadata.json").read_text())
    assert metadata["test_set_used"] is False
    assert metadata["cv_folds"] == 2
    assert set(metadata["variants"]) == VARIANTS
    for variant, pipeline in comparison.make_variants().items():
        settings = metadata["variants"][variant]
        assert settings["model_parameters"] == pipeline.named_steps["model"].get_params()
        assert settings["feature_names"] == fitted_names[variant]
        assert settings["transformed_feature_count"] == len(fitted_names[variant])
        assert settings["include_ratios"] == (RATIO_FEATURES <= set(fitted_names[variant]))
        assert settings["ratio_features_in_model"] == [
            name for name in RATIO_COLUMNS if f"numeric__{name}" in fitted_names[variant]
        ]
    assert "studies/compare_ratios.py" in metadata["source_sha256"]
    for filename, digest in metadata["source_sha256"].items():
        assert digest == hashlib.sha256((Path(comparison.__file__).parents[1] / filename).read_bytes()).hexdigest()

    # I check the differences in the report using scores paired on the same fold.
    report = (tmp_path / "first/ratio_ablation.md").read_text()
    table_rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in report.splitlines() if line.startswith("|")
    ]
    for metric, label in [("average_precision", "Average precision"), ("roc_auc", "ROC-AUC")]:
        paired = folds.pivot(index="fold", columns="variant", values=metric)
        differences = paired["with_ratios"] - paired["without_ratios"]
        assert [label, f"{differences.mean():+.4f}", f"{differences.std(ddof=1):.4f}"] in table_rows
