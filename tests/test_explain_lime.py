"""Check LIME's fitted surrogate, reference and reproducible live behaviour."""

from copy import deepcopy
import hashlib
import json
import sys

import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.explain.explain_lime import (
    LIME_COLUMNS, create_reference, explain_application, load_reference, main, write_reference,
)
from src.model.predict_applicant import FICTIONAL_APPLICANTS, load_pipeline


@pytest.fixture
def lime_setup(tmp_path):
    pipeline = load_pipeline()
    background = pd.DataFrame([
        deepcopy(FICTIONAL_APPLICANTS["Flagged example"]),
        deepcopy(FICTIONAL_APPLICANTS["Lower-score example"]),
        {**FICTIONAL_APPLICANTS["Flagged example"], "region": "Scotland",
         "credit_history": "All paid on time", "has_guarantor": "Yes",
         "annual_income_gbp": 48000, "num_late_payments_24m": 0},
    ])
    model_path = tmp_path / "logistic.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    background_path = tmp_path / "train.csv"
    background.to_csv(background_path, index=False)
    reference_path = tmp_path / "logistic_lime_reference.json"
    reference = write_reference(
        pipeline, background, reference_path,
        model_path=model_path, development_path=background_path,
    )
    return pipeline, background, reference, reference_path, model_path


def test_reference_preserves_full_background_statistics_without_individual_rows(lime_setup):
    pipeline, background, reference, reference_path, model_path = lime_setup
    transformed = pipeline.named_steps["preprocessing"].transform(background)
    np.testing.assert_array_equal(reference["means"], transformed.mean(axis=0))
    np.testing.assert_allclose(reference["stds"], transformed.std(axis=0), rtol=0, atol=1e-12)
    assert reference["background_rows"] == len(background)
    assert reference["test_set_used"] is False
    assert reference["model_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert "training_data" not in reference
    for index in reference["categorical_indices"]:
        values, counts = np.unique(transformed[:, index], return_counts=True)
        assert reference["feature_values"][str(index)] == values.tolist()
        np.testing.assert_array_equal(reference["feature_frequencies"][str(index)], counts / counts.sum())
    assert load_reference(pipeline, reference_path, model_path) == reference


def test_summary_reference_reproduces_lime_using_the_complete_background(lime_setup):
    pipeline, background, reference, _, _ = lime_setup
    transformed = pipeline.named_steps["preprocessing"].transform(background)
    actual = LimeTabularExplainer(
        transformed, mode="classification", feature_names=reference["feature_names"],
        categorical_features=reference["categorical_indices"],
        class_names=["No recorded default within 24 months", "Default within 24 months"],
        discretize_continuous=False, feature_selection="none", sample_around_instance=True,
        kernel_width=np.sqrt(transformed.shape[1]) * 0.75, random_state=42,
    ).explain_instance(
        transformed[0], pipeline.named_steps["model"].predict_proba,
        labels=(1,), num_features=47, num_samples=500,
    )
    result = explain_application(pipeline, background.iloc[[0]], reference, num_samples=500)
    weights = dict(actual.local_exp[1])
    np.testing.assert_allclose(result["values"].lime_weight, [weights[index] for index in range(47)],
                               rtol=0, atol=1e-12)
    assert result["local_probability"] == pytest.approx(actual.local_pred[0], abs=1e-12)
    assert result["weighted_training_r2"] == pytest.approx(actual.score, abs=1e-12)


@pytest.mark.parametrize("changes", [
    {}, {"existing_debt_gbp": 5000},
    {"savings_balance_gbp": None, "years_at_current_address": None},
    {"has_savings_account": "No", "savings_balance_gbp": 0,
     "employment_status": "Unemployed", "months_in_current_job": 0},
])
def test_lime_reconstructs_its_surrogate_and_keeps_the_actual_model_score_separate(lime_setup, changes):
    pipeline, _, reference, _, _ = lime_setup
    frame = pd.DataFrame([{**FICTIONAL_APPLICANTS["Flagged example"], **changes}])
    result = explain_application(pipeline, frame, reference, num_samples=500)
    values = result["values"]
    assert values.columns.tolist() == LIME_COLUMNS
    assert len(values) == 47 and values.feature.is_unique
    np.testing.assert_allclose(values.lime_contribution, values.lime_weight * values.interpretable_value,
                               rtol=0, atol=1e-12)
    assert result["intercept"] + values.lime_contribution.sum() == pytest.approx(
        result["local_probability"], abs=1e-12,
    )
    true_probability = pipeline.predict_proba(frame)[0, 1]
    assert result["true_probability"] == pytest.approx(true_probability, abs=1e-12)
    assert result["absolute_error"] == abs(result["local_probability"] - true_probability)
    assert np.isfinite(values.select_dtypes("number").to_numpy()).all()
    assert result["settings"]["explained_class"] == 1


def test_categorical_contribution_uses_matches_instance_even_when_encoded_value_is_zero(lime_setup):
    pipeline, background, reference, _, _ = lime_setup
    result = explain_application(pipeline, background.iloc[[0]], reference, num_samples=500)
    table = result["values"].set_index("feature")
    row = table.loc["binary__has_guarantor"]
    assert background.iloc[0].has_guarantor == "No"
    assert row.interpretable_value == 1
    assert row.lime_contribution == row.lime_weight


def test_explanation_is_repeatable_and_never_reads_csv_or_refits_the_risk_model(lime_setup, monkeypatch):
    pipeline, background, _, reference_path, model_path = lime_setup
    fingerprint = joblib.hash(pipeline)
    def refuse(*args, **kwargs):
        raise AssertionError("LIME must not read applicant CSVs or refit the saved risk model.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(LogisticRegression, "fit", refuse)
    reference = load_reference(pipeline, reference_path, model_path)
    first = explain_application(pipeline, background.iloc[[0]], reference, num_samples=500)
    second = explain_application(pipeline, background.iloc[[0]], reference, num_samples=500)
    pd.testing.assert_frame_equal(first["values"], second["values"], check_exact=True)
    assert first["local_probability"] == second["local_probability"]
    assert joblib.hash(pipeline) == fingerprint


def test_different_seed_checks_sampling_sensitivity(lime_setup):
    pipeline, background, reference, _, _ = lime_setup
    first = explain_application(pipeline, background.iloc[[0]], reference, seed=42, num_samples=500)
    second = explain_application(pipeline, background.iloc[[0]], reference, seed=43, num_samples=500)
    assert not np.array_equal(first["values"].lime_weight, second["values"].lime_weight)
    assert first["true_probability"] == second["true_probability"]


def test_fresh_neighborhood_diagnostics_use_separate_reproducible_samples(lime_setup):
    pipeline, background, reference, _, _ = lime_setup
    result = explain_application(pipeline, background.iloc[[0]], reference,
                                 num_samples=500, evaluate_neighborhood=True)
    assert result["neighborhood_check_samples"] == 1000
    assert result["neighborhood_check_seed"] != result["settings"]["seed"]
    assert np.isfinite(result["neighborhood_weighted_r2"])
    assert np.isfinite(result["neighborhood_weighted_mae"])
    assert result["neighborhood_weighted_mae"] >= 0


@pytest.mark.parametrize("field,value", [
    ("schema_version", 2), ("method", "not_lime"), ("output_units", "log_odds"),
    ("background_scope", "final_test_split"), ("test_set_used", True),
    ("background_rows", 0), ("background_rows", True),
    ("means", [0]), ("stds", [-1] * 47), ("stds", [float("nan")] * 47),
    ("pipeline_fingerprint", "different"), ("feature_names", ["wrong"] * 47),
    ("categorical_indices", []), ("feature_frequencies", {}),
])
def test_invalid_or_mismatched_reference_is_rejected(lime_setup, field, value):
    pipeline, background, original, _, _ = lime_setup
    reference = deepcopy(original)
    reference[field] = value
    with pytest.raises(ValueError, match="LIME reference"):
        explain_application(pipeline, background.iloc[[0]], reference, num_samples=500)


def test_modified_preprocessing_is_rejected(lime_setup):
    pipeline, background, reference, _, _ = lime_setup
    changed = deepcopy(pipeline)
    numeric = changed.named_steps["preprocessing"].named_steps["columns"].named_transformers_["numeric"]
    numeric.named_steps["scaler"].mean_[0] += 1
    with pytest.raises(ValueError, match="LIME reference"):
        explain_application(changed, background.iloc[[0]], reference, num_samples=500)


def test_model_artifact_hash_mismatch_is_rejected(lime_setup):
    pipeline, _, _, reference_path, model_path = lime_setup
    joblib.dump(pipeline, model_path, compress=2)
    with pytest.raises(ValueError, match="model artifact"):
        load_reference(pipeline, reference_path, model_path)


@pytest.mark.parametrize("seed", [True, -1, 2 ** 32, "42"])
def test_invalid_seed_is_rejected(lime_setup, seed):
    pipeline, background, reference, _, _ = lime_setup
    with pytest.raises(ValueError, match="seed"):
        explain_application(pipeline, background.iloc[[0]], reference, seed=seed, num_samples=500)


@pytest.mark.parametrize("samples", [True, 0, 48, "5000"])
def test_insufficient_or_invalid_neighborhood_size_is_rejected(lime_setup, samples):
    pipeline, background, reference, _, _ = lime_setup
    with pytest.raises(ValueError, match="samples"):
        explain_application(pipeline, background.iloc[[0]], reference, num_samples=samples)


@pytest.mark.parametrize("rows", [0, 2])
def test_live_explanation_requires_one_application(lime_setup, rows):
    pipeline, background, reference, _, _ = lime_setup
    with pytest.raises(ValueError, match="exactly one"):
        explain_application(pipeline, background.iloc[:rows], reference, num_samples=500)


def test_reference_creation_rejects_reserved_path(lime_setup, tmp_path):
    pipeline, background, _, _, model_path = lime_setup
    with pytest.raises(ValueError, match="reserved final test"):
        create_reference(pipeline, background, model_path=model_path,
                         development_path=tmp_path / "test.csv")


def test_reference_command_rejects_test_before_data_or_model_access(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("The reserved file must not be opened.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(joblib, "load", refuse)
    monkeypatch.setattr(sys, "argv", ["explain_lime", "--train-file", str(tmp_path / "test.csv")])
    with pytest.raises(ValueError, match="reserved final test"):
        main()
