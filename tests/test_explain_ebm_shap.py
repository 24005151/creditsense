"""I check the selected EBM's real SHAP execution and matching background."""

from copy import deepcopy
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import shap

from src.explain import explain_ebm_shap as module
from src.model.final_model import load_final_model
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _prepare_record


def application(**changes):
    return _prepare_record({**FICTIONAL_APPLICANTS["Flagged example"],
                            "annual_income_gbp": 32000, **changes})


@pytest.fixture
def small_reference(tmp_path):
    """I deliberately use a background whose term means differ from the full fit."""
    pipeline = load_final_model()
    frame = pd.concat([application(), application(existing_debt_gbp=5000),
                       application(region="Scotland", has_guarantor="Yes")], ignore_index=True)
    model_path = tmp_path / "ebm.joblib"
    joblib.dump(pipeline, model_path, compress=3)
    reference_path = tmp_path / "reference.npz"
    metadata = module.write_reference(pipeline, frame, reference_path, model_path=model_path)
    return pipeline, frame, reference_path, model_path, metadata


def test_full_background_is_not_silently_subsampled():
    pipeline = load_final_model()
    background, metadata = module.load_reference(pipeline)
    assert background.shape == (4800, 48)
    assert metadata["masker_max_samples"] == 4800
    result = module.explain_ebm(application())
    assert result["background_rows"] == 4800
    assert result["baseline"] == pytest.approx(metadata["mean_fitted_log_odds"], abs=1e-10)
    assert result["baseline"] == pytest.approx(metadata["native_intercept"], abs=1e-10)
    assert np.max(np.abs(metadata["native_mean_terms"])) < 1e-9


@pytest.mark.parametrize("changes", [
    {}, {"existing_debt_gbp": 5000},
    {"savings_balance_gbp": None, "years_at_current_address": None},
    {"employment_status": "Unemployed", "months_in_current_job": 0,
     "has_savings_account": "No", "savings_balance_gbp": 0},
])
def test_shap_reconstructs_selected_model_and_native_calculation(changes):
    pipeline = load_final_model()
    frame = application(**changes)
    result = module.explain_ebm(frame)
    transformed = pipeline.named_steps["preprocessing"].transform(frame)
    native = pipeline.named_steps["model"].eval_terms(transformed)[0]
    assert result["values"].shape == (48,)
    assert result["baseline"] + result["values"].sum() == pytest.approx(
        pipeline.decision_function(frame)[0], abs=1e-10)
    assert result["probability"] == pytest.approx(pipeline.predict_proba(frame)[0, 1], abs=1e-12)
    np.testing.assert_allclose(result["values"], native, rtol=0, atol=1e-10)
    assert result["method"] == module.METHOD
    assert len(result["feature_names"]) == 48


def test_live_explanation_executes_the_shap_additive_explainer(monkeypatch):
    calls = []
    original = shap.explainers.AdditiveExplainer.__call__

    def observe(self, values, *args, **kwargs):
        calls.append(values.shape)
        return original(self, values, *args, **kwargs)

    monkeypatch.setattr(shap.explainers.AdditiveExplainer, "__call__", observe)
    result = module.explain_ebm(application())
    assert calls == [(1, 48)]
    assert isinstance(result["explanation"], shap.Explanation)


def test_reference_changes_values_instead_of_relabelling_native_terms(small_reference):
    pipeline, frame, reference_path, model_path, metadata = small_reference
    result = module.explain_ebm(frame.iloc[[0]], pipeline, reference_path, model_path)
    background, checked = module.load_reference(pipeline, reference_path, model_path)
    model = pipeline.named_steps["model"]
    actual_mean = model.decision_function(background).mean()
    assert result["baseline"] == pytest.approx(actual_mean, abs=1e-10)
    native = model.eval_terms(pipeline.named_steps["preprocessing"].transform(frame.iloc[[0]]))[0]
    assert not np.allclose(result["values"], native)
    np.testing.assert_allclose(result["values"], native - np.asarray(metadata["native_mean_terms"]),
                               rtol=0, atol=1e-10)


def test_live_explanation_does_not_read_csv_or_fit(monkeypatch):
    from interpret.glassbox import ExplainableBoostingClassifier

    def refuse(*args, **kwargs):
        raise AssertionError("Live SHAP must not read applicant CSVs or fit a model.")

    monkeypatch.setattr(pd, "read_csv", refuse)
    monkeypatch.setattr(ExplainableBoostingClassifier, "fit", refuse)
    result = module.explain_ebm(application())
    assert np.isfinite(result["values"]).all()


def test_reference_refuses_different_fitted_pipeline(small_reference):
    pipeline, frame, reference_path, model_path, _ = small_reference
    changed = deepcopy(pipeline)
    changed.named_steps["model"].intercept_ += 0.1
    with pytest.raises(ValueError, match="does not match"):
        module.explain_ebm(frame.iloc[[0]], changed, reference_path, model_path)


@pytest.mark.parametrize("change", ["background", "feature_order", "model_hash"])
def test_reference_integrity_is_checked(small_reference, change):
    pipeline, _, reference_path, model_path, _ = small_reference
    with np.load(reference_path, allow_pickle=False) as saved:
        background = np.asarray(saved["background"])
        metadata = json.loads(str(saved["metadata"].item()))
    if change == "background":
        background[0, 0] += 1
    elif change == "feature_order":
        metadata["feature_names"] = metadata["feature_names"][::-1]
    else:
        metadata["model_sha256"] = "0" * 64
    np.savez_compressed(reference_path, background=background, metadata=np.asarray(json.dumps(metadata)))
    with pytest.raises(ValueError, match="reference"):
        module.load_reference(pipeline, reference_path, model_path)


def test_reserved_path_is_refused_before_any_csv_read(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("The reserved file must be refused before reading.")

    monkeypatch.setattr(pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="reserved"):
        module.build_reference(tmp_path / "test.csv")
    monkeypatch.setattr(sys, "argv", ["explain_ebm_shap", "--train-file", str(tmp_path / "test.csv")])
    with pytest.raises(ValueError, match="reserved"):
        module.main()


def test_live_explanation_requires_one_application():
    with pytest.raises(ValueError, match="exactly one"):
        module.explain_ebm(pd.concat([application(), application()]))
