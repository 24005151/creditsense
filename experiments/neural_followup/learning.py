"""This file runs my fixed development learning curves using nested stratified fitting subsets."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


FRACTIONS = (0.25, 0.5, 1.0)
MLP_SEEDS = (42, 43, 44)


def nested_stratified_subsets(labels, outer_train, outer_fold):
    """I keep a class-specific random order so smaller subsets sit inside larger ones.

    Returned arrays contain positional indices into the full development frame.
    This chooses rows using outer-training labels only, with no validation rows.
    """
    outer_train = np.asarray(outer_train, dtype=int)
    if len(np.unique(outer_train)) != len(outer_train):
        raise ValueError("Outer fitting positions must be unique.")
    local_labels = np.asarray(labels.iloc[outer_train], dtype=int)
    if set(np.unique(local_labels)) != {0, 1}:
        raise ValueError("Learning-curve fitting rows need both binary classes.")
    rng = np.random.default_rng(1000 + outer_fold)
    ordered = [rng.permutation(outer_train[local_labels == label]) for label in (0, 1)]
    subsets = {}
    for fraction in FRACTIONS:
        selected = [positions[: int(np.ceil(fraction * len(positions)))] for positions in ordered]
        subsets[fraction] = np.sort(np.concatenate(selected))
    return subsets


def probability_metrics(labels, probabilities):
    """I report predictive losses without the estimator's training penalty."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if (len(labels) != len(probabilities) or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Each learning-curve row needs a finite probability in [0, 1].")
    return {
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier_score": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(labels, probabilities))
        if len(np.unique(labels)) == 2 else None,
    }


def run_learning_curves(X, y, outer_splits, fit_function, make_mlp, make_logistic):
    """I assess fixed models as fitting size grows, without selecting on curve scores.

    ``fit_function(estimator, X, y, context, diagnostics)`` records every actual
    fitting call. Model factories create a complete fresh raw-input pipeline,
    keeping imputation and scaling local to the fitting subset.
    """
    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("Learning inputs and labels must share the same ordered index.")
    rows, diagnostics = [], []
    for outer_fold, (outer_train, outer_validation) in enumerate(outer_splits, 1):
        outer_train = np.asarray(outer_train, dtype=int)
        outer_validation = np.asarray(outer_validation, dtype=int)
        if np.intersect1d(outer_train, outer_validation).size:
            raise ValueError("Learning-curve fitting and validation rows must be disjoint.")
        subsets = nested_stratified_subsets(y, outer_train, outer_fold)
        for fraction, fitting_positions in subsets.items():
            print(f"Learning curves: outer fold {outer_fold}, fraction {fraction:g}", flush=True)
            models = [("logistic_regression", None, None, make_logistic())]
            models.extend((f"mlp_seed_{seed}", seed, "h8_a1", make_mlp("h8_a1", seed))
                          for seed in MLP_SEEDS)
            for name, seed, config, estimator in models:
                context = dict(stage="learning", outer_fold=outer_fold, model=name,
                               seed=seed, config=config, fraction=fraction)
                fitted = fit_function(estimator, X.iloc[fitting_positions],
                                      y.iloc[fitting_positions], context, diagnostics)
                positive = np.flatnonzero(np.asarray(fitted.classes_) == 1)
                if len(positive) != 1:
                    raise ValueError("The fitted learning model needs a default-positive class.")
                for partition, positions in (("training", fitting_positions),
                                              ("validation", outer_validation)):
                    probabilities = fitted.predict_proba(X.iloc[positions])[:, positive[0]]
                    rows.append(dict(**context, partition=partition,
                                     fitting_rows=len(fitting_positions),
                                     outer_training_rows=len(outer_train),
                                     validation_rows=len(outer_validation),
                                     scored_rows=len(positions),
                                     **probability_metrics(y.iloc[positions], probabilities)))
    return pd.DataFrame(rows), diagnostics
