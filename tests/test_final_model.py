"""My tests for the selected model, its constraint, its cutoff policy and the training script."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from src.core.config import ID_COL, PROTECTED, ROOT, TARGET
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS
from src.model import final_model, train_final_model
from src.studies.review_validation import cutoff_for_budget


POLICY = json.loads(final_model.POLICY_PATH.read_text())
OOF = train_final_model.REPORT_DIR / "final_model_oof_predictions.csv"


def test_settings_match_the_prespecified_nested_study():
    """I check the final model uses exactly the settings fixed for the nested study."""
    protocol = json.loads((ROOT / "experiments" / "affordability_monotone" / "protocol.json").read_text())
    assert final_model.EBM_PARAMETERS == protocol["ebm_parameters"]
    assert list(final_model.INCREASING) == protocol["monotone_terms"]["increasing"]
    assert list(final_model.DECREASING) == protocol["monotone_terms"]["decreasing"]
    assert final_model.AFFORDABILITY == protocol["affordability_feature"]["name"]


def test_saved_model_passes_the_stated_interpretability_test():
    """I check the saved model and every seed refit pass my interpretability test."""
    model = final_model.load_final_model()
    evidence = final_model.check_constraint(model)
    assert evidence["passed"] and evidence["single_input_terms"] and evidence["terms"] == 48
    assert len(evidence["monotone_terms"]) == len(final_model.INCREASING) + len(final_model.DECREASING)
    assert all(term["direction_changes"] == 0 for term in evidence["monotone_terms"].values())
    for model in final_model.load_seed_models().values():
        assert final_model.check_constraint(model)["passed"]


def test_audit_attributes_identity_and_outcome_do_not_affect_predictions():
    """I check changing the ID, label or audit attributes cannot change a prediction."""
    data = pd.read_csv(ROOT / "data" / "processed" / "train.csv").head(40)
    changed = data.copy()
    for column in [ID_COL, TARGET, *PROTECTED]:
        changed[column] = "changed"
    model = final_model.load_final_model()
    np.testing.assert_array_equal(model.predict_proba(data[INPUT_COLUMNS]), model.predict_proba(changed[INPUT_COLUMNS]))
    assert not set(final_model.input_names(model)) & {ID_COL, TARGET, *PROTECTED}


def test_affordability_ratio_uses_only_application_time_entries():
    """I check the repayment ratio is worked out from application details only."""
    frame = pd.DataFrame([dict(num_dependents=0, months_in_current_job=12, annual_income_gbp=36000,
                               monthly_expenses_gbp=1000, years_at_current_address=2, existing_debt_gbp=0,
                               num_existing_credit_lines=1, num_late_payments_24m=0, savings_balance_gbp=100,
                               loan_amount_gbp=12000, loan_term_months=48, has_savings_account="Yes",
                               has_guarantor="No", previous_application_declined="No",
                               **{column: values[0] for column, values in CATEGORIES.items()})])
    features = final_model.AffordabilityFeatures().fit(frame)
    assert features.transform(frame).at[0, final_model.AFFORDABILITY] == pytest.approx((12000 / 48) / 3000)


def test_policy_matches_the_saved_models_and_refuses_a_different_one(tmp_path):
    """I check the policy fingerprints match the saved models and a changed policy is refused."""
    assert POLICY["model_sha256"] == sha256(final_model.MODEL_PATH.read_bytes()).hexdigest()
    assert POLICY["seed_models_sha256"] == sha256(final_model.SEED_MODELS_PATH.read_bytes()).hexdigest()
    assert POLICY["test_set_used"] is False
    tampered = tmp_path / "policy.json"
    tampered.write_text(json.dumps({**POLICY, "model_sha256": "0" * 64}))
    final_model.load_final_policy.cache_clear()
    try:
        with pytest.raises(ValueError, match="does not match"):
            final_model.load_final_policy(tampered)
    finally:
        final_model.load_final_policy.cache_clear()


def test_cutoff_keeps_false_flags_within_the_allowance_and_counts_recompute():
    """I check the cutoff stays within 178 false flags and the saved counts recompute exactly."""
    predictions = pd.read_csv(OOF)
    labels, scores = predictions[TARGET].to_numpy(), predictions["probability"].to_numpy()
    budget = int((labels == 0).sum()) * 5 // 100
    assert POLICY["false_flag_budget"] == budget
    assert POLICY["cutoff"] == pytest.approx(cutoff_for_budget(scores, labels, budget))
    flags = scores >= POLICY["cutoff"]
    np.testing.assert_array_equal(flags.astype(int), predictions["flagged"])
    held = POLICY["held_out"]
    assert held["fp"] == int((flags & (labels == 0)).sum()) <= budget
    assert held["tp"] == int((flags & (labels == 1)).sum())
    assert sorted(predictions["fold"].unique()) == [1, 2, 3, 4, 5]


def test_held_out_scores_match_the_nested_studys_outer_predictions():
    """I check the training script's held-out scores match the nested study's for the same model."""
    saved = pd.read_csv(ROOT / "experiments" / "affordability_monotone" / "results" / "oof_predictions.csv",
                        usecols=[ID_COL, "ebm_affordability_monotone_probability"]).set_index(ID_COL)
    ours = pd.read_csv(OOF).set_index(ID_COL)
    np.testing.assert_allclose(ours["probability"], saved.loc[ours.index, "ebm_affordability_monotone_probability"],
                               rtol=0, atol=1e-12)


def test_training_refuses_the_reserved_test_split_before_reading(tmp_path, monkeypatch):
    """I check training refuses the test file before reading any data."""
    def refuse(*args, **kwargs):
        """I make the test fail if any CSV is read."""
        pytest.fail("A CSV was read before the reserved path was refused.")
    monkeypatch.setattr(train_final_model.pd, "read_csv", refuse)
    with pytest.raises(ValueError, match="(?i)reserved.*test"):
        train_final_model.run(tmp_path / "test.csv", tmp_path / "report", tmp_path / "model.joblib")
    assert not (tmp_path / "report").exists() and not (tmp_path / "model.joblib").exists()


def test_training_on_a_small_sample_writes_a_consistent_policy(tmp_path):
    """I check a small training run writes a policy that matches its own model and counts."""
    data = pd.read_csv(ROOT / "data" / "processed" / "train.csv")
    sample = pd.concat([data.loc[data[TARGET].eq(label)].sample(150, random_state=1) for label in (0, 1)])
    sample.to_csv(tmp_path / "sample.csv", index=False)
    result = train_final_model.run(tmp_path / "sample.csv", tmp_path / "report", tmp_path / "model.joblib")
    policy = json.loads((tmp_path / "report" / "final_model_policy.json").read_text())
    assert policy["model_sha256"] == sha256((tmp_path / "model.joblib").read_bytes()).hexdigest()
    assert policy["held_out"]["fp"] <= policy["false_flag_budget"] == 150 * 5 // 100
    assert result["meta"]["constraint"]["passed"]
    assert (tmp_path / "report" / "final_model.md").read_text().startswith("# Final model and cutoff")
