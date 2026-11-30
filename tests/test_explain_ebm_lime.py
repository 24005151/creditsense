"""I check LIME explains the saved EBM on valid original-input applications."""

from copy import deepcopy
import json
import sys

import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
import pytest

from src.core.preprocessing import INPUT_COLUMNS, LOAN_TERMS
from src.explain import explain_ebm_lime as module
from src.model.final_model import load_final_model
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record


def application(**changes):
    return _prepare_record({**FICTIONAL_APPLICANTS["Flagged example"], **changes})


@pytest.fixture(scope="module")
def lime_setup(tmp_path_factory):
    path = tmp_path_factory.mktemp("ebm_lime")
    pipeline = load_final_model()
    frame = pd.concat([application(), application(existing_debt_gbp=0, annual_income_gbp=60000),
                       application(employment_status="Unemployed", months_in_current_job=0,
                                   has_savings_account="No", savings_balance_gbp=0, loan_term_months=12)], ignore_index=True)
    model_path = path / "ebm.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    reference_path = path / "reference.json"
    reference = module.write_reference(pipeline, frame, reference_path, model_path=model_path)
    return pipeline, frame, reference, reference_path, model_path


def explain(setup, frame=None, **kwargs):
    pipeline, background, _, reference_path, model_path = setup
    return module.explain_ebm_lime(background.iloc[[0]] if frame is None else frame,
                                    pipeline, reference_path, model_path, num_samples=300, **kwargs)


def test_reference_uses_all_original_input_moments_and_category_frequencies(lime_setup):
    pipeline, frame, reference, reference_path, model_path = lime_setup
    encoded = module.encode_records(frame, pipeline)
    assert reference["feature_names"] == INPUT_COLUMNS and encoded.shape == (3, 20)
    np.testing.assert_allclose(reference["means"], encoded.mean(axis=0), rtol=0, atol=1e-12)
    np.testing.assert_allclose(reference["stds"], encoded.std(axis=0), rtol=0, atol=1e-12)
    assert reference["test_set_used"] is False and "training_data" not in reference
    for index in module.CATEGORICAL_INDICES:
        values, counts = np.unique(encoded[:, index], return_counts=True)
        assert reference["feature_values"][str(index)] == values.tolist()
        np.testing.assert_allclose(reference["feature_frequencies"][str(index)], counts / counts.sum(), atol=1e-12)
    assert module.load_reference(pipeline, reference_path, model_path) == reference


def test_decoder_projects_invalid_independent_samples_to_valid_applications(lime_setup):
    pipeline, frame, _, _, _ = lime_setup
    samples = module.encode_records(frame, pipeline)
    samples[0, :] = -100.6
    samples[1, :] = 100.7
    # An unemployed applicant must have zero current-job tenure; no savings account means zero balance.
    samples[2, INPUT_COLUMNS.index("employment_status")] = module.CATEGORY_LEVELS["employment_status"].index("Unemployed")
    samples[2, INPUT_COLUMNS.index("months_in_current_job")] = 98.4
    samples[2, INPUT_COLUMNS.index("has_savings_account")] = 0
    samples[2, INPUT_COLUMNS.index("savings_balance_gbp")] = 400
    decoded = module.decode_samples(samples)
    assert set(decoded.loan_term_months).issubset(LOAN_TERMS)
    assert (decoded.annual_income_gbp > 0).all() and (decoded.loan_amount_gbp > 0).all()
    for name in module.WHOLE_NUMBER_COLUMNS:
        assert (decoded[name] >= 0).all() and np.equal(decoded[name], np.rint(decoded[name])).all()
    assert decoded.loc[2, "months_in_current_job"] == 0
    assert decoded.loc[2, "savings_balance_gbp"] == 0
    assert np.isfinite(pipeline.predict_proba(decoded)).all()
    pd.testing.assert_frame_equal(decoded, module.decode_samples(samples))


def test_original_encoding_preserves_predictions_including_blank_imputation(lime_setup):
    pipeline, _, _, _, _ = lime_setup
    frame = application(savings_balance_gbp=None, years_at_current_address=None)
    decoded = module.decode_samples(module.encode_records(frame, pipeline))
    np.testing.assert_allclose(pipeline.predict_proba(decoded), pipeline.predict_proba(frame), rtol=0, atol=1e-12)


def test_lime_runs_a_real_surrogate_and_reconstructs_its_own_approximation(lime_setup, monkeypatch):
    calls = []
    original = LimeTabularExplainer.explain_instance
    def observe(self, values, predict_fn, **kwargs):
        calls.append((values.shape, kwargs["num_samples"]))
        return original(self, values, predict_fn, **kwargs)
    monkeypatch.setattr(LimeTabularExplainer, "explain_instance", observe)
    result = explain(lime_setup)
    assert calls == [((20,), 300)]
    assert result["values"].columns.tolist() == module.COLUMNS
    assert len(result["values"]) == 20
    assert result["intercept"] + result["values"].contribution.sum() == pytest.approx(result["local_probability"], abs=1e-10)
    assert result["true_probability"] == pytest.approx(lime_setup[0].predict_proba(lime_setup[1].iloc[[0]])[0, 1], abs=1e-12)
    assert result["absolute_error"] == abs(result["local_probability"] - result["true_probability"])
    assert np.isfinite(result["weighted_training_r2"])
    assert result["neighbourhood_check_samples"] == 1000
    assert result["neighbourhood_check_seed"] != result["settings"]["seed"]
    assert np.isfinite(result["neighbourhood_weighted_r2"])
    assert result["neighbourhood_weighted_mae"] >= 0


def test_repeated_calls_are_deterministic_without_csv_reads_or_predictor_fit(lime_setup, monkeypatch):
    from interpret.glassbox import ExplainableBoostingClassifier
    def refuse(*args, **kwargs):
        raise AssertionError("Live LIME must not read applicant CSVs or fit the EBM.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(ExplainableBoostingClassifier, "fit", refuse)
    first, second = explain(lime_setup), explain(lime_setup)
    pd.testing.assert_frame_equal(first["values"], second["values"], check_exact=True)
    assert first["local_probability"] == second["local_probability"]
    assert first["neighbourhood_weighted_mae"] == second["neighbourhood_weighted_mae"]


def test_seed_change_is_reported_and_changes_the_sampled_approximation(lime_setup):
    first, second = explain(lime_setup, seed=42), explain(lime_setup, seed=43)
    assert not np.array_equal(first["values"].contribution, second["values"].contribution)
    assert first["true_probability"] == second["true_probability"]


@pytest.mark.parametrize("change", ["feature_names", "pipeline_fingerprint", "category_levels", "model_sha256", "background_scope"])
def test_corrupt_or_mismatched_references_are_rejected(lime_setup, tmp_path, change):
    pipeline, _, reference, _, model_path = lime_setup
    altered = deepcopy(reference)
    altered[change] = "wrong"
    path = tmp_path / "corrupt.json"
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="LIME reference"):
        module.load_reference(pipeline, path, model_path)


def test_changed_model_is_rejected(lime_setup):
    pipeline, frame, _, reference_path, model_path = lime_setup
    altered = deepcopy(pipeline)
    altered.named_steps["model"].intercept_ += .1
    with pytest.raises(ValueError, match="LIME reference"):
        module.explain_ebm_lime(frame.iloc[[0]], altered, reference_path, model_path)


@pytest.mark.parametrize("seed", [True, -1, 2 ** 32, "42"])
def test_invalid_seed_is_rejected(lime_setup, seed):
    with pytest.raises(ValueError, match="seed"):
        explain(lime_setup, seed=seed)


@pytest.mark.parametrize("samples", [True, 0, 21, "5000"])
def test_invalid_sample_count_is_rejected(lime_setup, samples):
    pipeline, frame, _, reference_path, model_path = lime_setup
    with pytest.raises(ValueError, match="samples"):
        module.explain_ebm_lime(frame.iloc[[0]], pipeline, reference_path, model_path, num_samples=samples)


@pytest.mark.parametrize("rows", [0, 2])
def test_one_application_is_required(lime_setup, rows):
    with pytest.raises(ValueError, match="exactly one"):
        explain(lime_setup, frame=lime_setup[1].iloc[:rows])


def test_reserved_background_is_refused_before_csv_or_model_access(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("The reserved file must not be opened.")
    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(joblib, "load", refuse)
    monkeypatch.setattr(sys, "argv", ["explain_ebm_lime", "--train-file", str(tmp_path / "test.csv")])
    with pytest.raises(ValueError, match="reserved"):
        module.main()


def test_saved_live_reference_is_for_all_development_rows():
    reference = module.load_reference(load_final_model())
    assert reference["background_rows"] == 4800 and len(reference["feature_names"]) == 20
