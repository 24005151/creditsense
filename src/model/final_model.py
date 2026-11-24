"""This file defines my selected model: an additive EBM with a loan affordability ratio and monotone shape constraints.

The constraint I work under is intrinsic interpretability, stated as a test the saved model must pass:
- every prediction is an intercept plus one contribution per transformed input (no interaction terms)
- each input listed in INCREASING or DECREASING moves risk in that one direction only
- the contributions add up exactly to the model's log-odds, so the explanation is the calculation itself

check_constraint() runs that test. The app, the training script and the studies all build the model from here, so
there is one definition of the selected model.
"""

from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import joblib
import numpy as np

from src.core.config import MODELS_DIR, ROOT
from src.core.preprocessing import ApplicationFeatures, build_model_pipeline


MODEL_PATH = MODELS_DIR / "ebm_final.joblib"  # fitted on all 4,800 development records
# Refits with other seeds, used only to check which notice reasons stay stable.
SEED_MODELS_PATH = MODELS_DIR / "ebm_seed_checks.joblib"
STABILITY_SEEDS = (43, 44, 45, 46)
POLICY_PATH = ROOT / "reports" / "14_final_model" / "final_model_policy.json"
AFFORDABILITY = "repayment_to_monthly_income"
# The same fixed settings as the nested study that compared this model with the alternatives:
# no interaction terms (so each term uses one input), eight bagged fits averaged for stability, small learning steps,
# and early stopping once 50 rounds pass without improvement. n_jobs=1 and a fixed seed make fits repeatable.
EBM_PARAMETERS = dict(interactions=0, outer_bags=8, inner_bags=0, learning_rate=0.02,
                      max_rounds=5000, early_stopping_rounds=50, n_jobs=1, random_state=42)
# Directions come from what each input means for repayment, fixed before the comparison was run: more debt, outgoings
# or late payments can only raise risk; more income or savings can only lower it. Loan term, tenure and the categories
# are left free because their direction is not clear from their meaning alone.
INCREASING = ("num_late_payments_24m", "existing_debt_gbp", "debt_to_annual_income", "monthly_expenses_gbp",
              "expenses_to_monthly_income", "loan_amount_gbp", AFFORDABILITY)
DECREASING = ("annual_income_gbp", "savings_balance_gbp")


class AffordabilityFeatures(ApplicationFeatures):
    """This is the shared preparation plus a third ratio: the new loan's monthly repayment as a share of monthly
    income."""

    def transform(self, X):
        """I apply the shared preparation, then add the repayment-to-income ratio."""
        frame = super().transform(X)
        # Principal only: no interest rate is supplied, so this understates the real repayment.
        # Every part is known at application time: requested amount, chosen term and declared income.
        frame[AFFORDABILITY] = (frame["loan_amount_gbp"] / frame["loan_term_months"]) / (frame["annual_income_gbp"] / 12)
        if not np.isfinite(frame[AFFORDABILITY]).all():
            raise ValueError("The repayment-to-income ratio must be finite.")
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me the shared column names with the new ratio added at the end."""
        return np.asarray([*super().get_feature_names_out(input_features), AFFORDABILITY], dtype=object)


def build_final_pipeline(random_state=EBM_PARAMETERS["random_state"]):
    """This gives me the unfitted pipeline: shared preparation, the ratio, no scaling, then the EBM."""
    # Imported here so that code which never builds the EBM does not need the interpret package loaded.
    from interpret.glassbox import ExplainableBoostingClassifier

    pipeline = build_model_pipeline(ExplainableBoostingClassifier(**{**EBM_PARAMETERS, "random_state": random_state}))
    # The EBM groups each input into ranges, so scaling would not change its fit.
    pipeline.set_params(preprocessing__columns__numeric__scaler="passthrough",
                        preprocessing__features=AffordabilityFeatures())
    # I add the new ratio to the numeric columns, so it is median-imputed with the other numbers.
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    columns.transformers = [(group, transformer, list(selected) + ([AFFORDABILITY] if group == "numeric" else []))
                            for group, transformer, selected in columns.transformers]
    return pipeline


def input_names(pipeline):
    """This gives me transformed input names without their preparation-step prefix, in model order."""
    return [name.split("__", 1)[1] for name in pipeline.named_steps["preprocessing"].get_feature_names_out()]


def monotonize(pipeline):
    """I make each listed curve move in its stated direction, applied after fitting as the library recommends.

    The library uses isotonic regression to find the closest curve that moves one way only. passthrough=0.0 keeps the
    model's average prediction on the training data unchanged.
    """
    model = pipeline.named_steps["model"]
    for index, name in enumerate(input_names(pipeline)):
        if tuple(model.term_features_[index]) != (index,):
            raise ValueError("Each term must use exactly one input, in input order.")
        if name in INCREASING or name in DECREASING:
            model.monotonize(index, increasing=name in INCREASING, passthrough=0.0)
    return pipeline


def fit_final(X, y, random_state=EBM_PARAMETERS["random_state"]):
    """I fit the selected model on the given rows: preparation, EBM, then the monotone constraints."""
    return monotonize(build_final_pipeline(random_state).fit(X, y))


def direction_changes(scores):
    """I count how often a curve switches between rising and falling; 0 means it moves one way only."""
    steps = np.diff(np.asarray(scores, dtype=float))
    # I ignore flat steps (rounding noise), then count sign changes between the remaining steps.
    signs = np.sign(steps[np.abs(steps) > 1e-12])
    return int((np.diff(signs) != 0).sum())


def check_constraint(pipeline):
    """I run my interpretability test on a fitted pipeline and return the evidence, including passed True or False."""
    model = pipeline.named_steps["model"]
    names = input_names(pipeline)
    # Part 1: every term must use exactly one input, so there are no interaction terms.
    single = all(tuple(features) == (index,) for index, features in enumerate(model.term_features_))
    shapes = {}
    for index, name in enumerate(names):
        if name in INCREASING or name in DECREASING:
            # Part 2: each constrained curve must only rise or only fall. Bins 1 to -2 are the value ranges; the
            # first and last hold missing and unknown values. Part 3, exactness, is checked on every applicant in
            # assess_final.py.
            scores = np.asarray(model.term_scores_[index][1:-1], dtype=float)
            steps = np.diff(scores)
            right_way = bool((steps >= -1e-12).all()) if name in INCREASING else bool((steps <= 1e-12).all())
            shapes[name] = dict(direction="increasing" if name in INCREASING else "decreasing",
                                direction_changes=direction_changes(scores), follows_direction=right_way)
    return dict(terms=len(model.term_features_), single_input_terms=single, interactions=0 if single else None,
                monotone_terms=shapes, passed=single and all(shape["follows_direction"] for shape in shapes.values()))


# The loaders are cached so the app reads each file once rather than on every click.
@lru_cache(maxsize=1)
def load_final_model():
    """I load the saved final pipeline without fitting or reading applicant data."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("The final model is missing. Run python -m src.model.train_final_model first.")
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_seed_models(path=SEED_MODELS_PATH, policy_path=POLICY_PATH):
    """I load the four seed refits, after checking their fingerprint matches the one saved with the cutoff policy."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("The seed refits are missing. Run python -m src.model.train_final_model first.")
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    if policy.get("seed_models_sha256") != sha256(path.read_bytes()).hexdigest():
        raise ValueError("The seed refits do not match the cutoff policy. Rerun the final training.")
    models = joblib.load(path)
    if tuple(models) != STABILITY_SEEDS:
        raise ValueError("The seed refits do not use the declared seeds.")
    return models


@lru_cache(maxsize=1)
def load_final_policy(policy_path=POLICY_PATH, model_path=MODEL_PATH):
    """I load the cutoff, refusing it if it is invalid or was chosen for a different saved model.

    The policy stores a SHA-256 fingerprint of the model file. If the model is refitted without rerunning the
    training script, the fingerprints differ and the app will not start with a mismatched cutoff.
    """
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    if policy.get("model") != "ebm_affordability_monotone":
        raise ValueError("The cutoff policy is not for the selected EBM.")
    if policy.get("model_sha256") != sha256(Path(model_path).read_bytes()).hexdigest():
        raise ValueError("The cutoff policy does not match the saved model. Rerun the final training.")
    cutoff = policy.get("cutoff")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError("The cutoff policy contains an invalid cutoff.")
    return policy
