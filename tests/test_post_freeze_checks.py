"""My tests that the post-freeze comparison is consistent and free from data leakage, as my tutor asked."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.core.config import PROCESSED_DIR, ROOT, TARGET
from src.core.preprocessing import select_model_inputs

FOLDER = ROOT / "experiments" / "post_freeze_checks"


def _common():
    """This gives me the experiment's shared code, loaded from its file."""
    spec = importlib.util.spec_from_file_location("post_freeze_common", FOLDER / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _development():
    """This gives me the development inputs and labels."""
    data = pd.read_csv(PROCESSED_DIR / "train.csv")
    return select_model_inputs(data), data[TARGET].astype(int)


def test_regional_medians_are_learned_from_the_training_rows_only():
    """I check the regional income medians come only from the rows the model is fitted on, never the held-out rows."""
    common = _common()
    X, _ = _development()
    fit_rows, held_out = X.iloc[:2400], X.iloc[2400:]
    features = common.ExperimentFeatures("add").fit(fit_rows)
    expected = fit_rows.groupby("region")["annual_income_gbp"].median()
    assert features.region_median_ == pytest.approx(expected.to_dict())
    # Changing every held-out income must not change what was learned from the training rows.
    changed = pd.concat([fit_rows, held_out.assign(annual_income_gbp=held_out["annual_income_gbp"] * 10)])
    assert common.ExperimentFeatures("add").fit(changed.iloc[:2400]).region_median_ == features.region_median_
    relative = features.transform(held_out)[common.RELATIVE].to_numpy()
    np.testing.assert_allclose(relative, held_out["annual_income_gbp"] / held_out["region"].map(features.region_median_))


def test_each_fold_is_fitted_on_its_training_rows_and_scores_only_its_held_out_rows(monkeypatch):
    """I check the fold scorer fits on the training rows and predicts only the held-out rows, which never overlap."""
    common = _common()
    X, y = _development()
    seen = {}

    class Recorder:
        def predict_proba(self, rows):
            seen["scored"] = set(rows.index)
            return np.zeros((len(rows), 2))

    def record_fit(spec, rows, labels):
        seen["fitted"] = set(rows.index)
        return Recorder()

    monkeypatch.setattr(common, "fit", record_fit)
    fit_rows, check_rows = np.arange(0, 3840), np.arange(3840, 4800)
    common._score_fold(common.Spec("baseline"), X, y, fit_rows, check_rows)
    assert seen["fitted"] == set(X.index[fit_rows]) and seen["scored"] == set(X.index[check_rows])
    assert not seen["fitted"] & seen["scored"]


def test_regional_income_adjustment_keeps_one_input_per_term():
    """I check the income-to-regional-median input needs no interaction term and the model still passes my constraint."""
    common = _common()
    X, y = _development()
    model = common.fit(common.Spec("add_relative_income", region_income="add"), X.iloc[:1200], y.iloc[:1200])
    ebm = model.named_steps["model"]
    assert all(len(term) == 1 for term in ebm.term_features_)
    assert common.RELATIVE in common.input_names(model)
    constraint = common.passes_constraint(model)
    assert constraint["passed"], constraint


def test_the_comparison_baseline_matches_the_saved_final_model_scores():
    """I check the experiment's baseline on the project folds gives exactly the saved final model's held-out results."""
    per_split = pd.read_csv(FOLDER / "results" / "exp1_region_income" / "per_split.csv")
    baseline = per_split.loc[per_split.model.eq("baseline") & per_split.fold_seed.eq(42)].iloc[0]
    saved = pd.read_csv(ROOT / "reports" / "14_final_model" / "final_model_oof_predictions.csv")
    assert baseline.auc == pytest.approx(roc_auc_score(saved[TARGET], saved["probability"]), abs=1e-12)
    assert (int(baseline.false_flags), int(baseline.defaults_caught)) == (178, 511)


def test_the_experiment_code_never_opens_the_reserved_test_split():
    """I check no experiment script reads test.csv; only the safety checker names it, to leave it untouched."""
    for script in FOLDER.glob("*.py"):
        text = script.read_text()
        if script.name in {"check_unchanged.py", "common.py"}:
            continue
        assert "test.csv" not in text, script.name
    assert 'PROCESSED_DIR / "train.csv"' in (FOLDER / "common.py").read_text()
