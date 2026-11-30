"""I keep the EBM-settings experiment's declarations and decision rule here, using only numpy and pandas.

Keeping them apart from the model fitting means the rule is fixed in plain sight before any model is fitted, and the
tests can check it without fitting anything.
"""

import numpy as np
import pandas as pd

CONTROL = "control"
# Each variant changes exactly one setting of the final model's EBM; everything else stays as it is.
VARIANTS = {
    CONTROL: {},
    "more_bags": {"outer_bags": 32},          # 8 -> 32 bags: averages away more of the sampling noise
    "slower_learning": {"learning_rate": 0.01},  # 0.02 -> 0.01: smaller boosting steps
    "coarser_bins": {"max_bins": 64},          # fewer, wider bins per input: smoother shapes
    "larger_leaves": {"min_samples_leaf": 20},  # each bin must hold at least 20 rows
}
# A variant counts as an improvement only if all three hold. Otherwise the existing model stays, because a difference
# inside the fold-to-fold variation does not justify replacing a frozen model.
MIN_MEAN_AP_GAIN = 0.005       # about a quarter of the typical fold-to-fold spread of 0.02
MIN_FOLDS_BETTER = 4           # of 5 outer folds
MAX_MEAN_BRIER_CHANGE = 0.0    # calibration must not get worse on average
METRICS = ("average_precision", "roc_auc", "brier_score", "log_loss")


def check_variants(variants=VARIANTS, control_parameters=None):
    """I confirm the control changes nothing and every other variant changes exactly one setting."""
    if variants.get(CONTROL) != {}:
        raise ValueError("The control must change nothing.")
    for name, changes in variants.items():
        if name == CONTROL:
            continue
        if len(changes) != 1:
            raise ValueError(f"{name} must change exactly one setting.")
        (key, value), = changes.items()
        if control_parameters and key in control_parameters and control_parameters[key] == value:
            raise ValueError(f"{name} repeats the control's value for {key}.")
    return True


def summarise(fold_metrics):
    """I give each variant's mean and spread over the folds, and its paired difference from the control."""
    needed = {"variant", "fold", *METRICS}
    if not needed.issubset(fold_metrics.columns):
        raise ValueError("The fold results are missing required columns.")
    control = fold_metrics[fold_metrics["variant"] == CONTROL].set_index("fold").sort_index()
    if control.empty:
        raise ValueError("The control's fold results are missing.")
    rows = []
    for variant, part in fold_metrics.groupby("variant", sort=False):
        part = part.set_index("fold").sort_index()
        if not part.index.equals(control.index):
            raise ValueError("Every variant needs exactly the same folds as the control.")
        row = {"variant": variant, "folds": len(part)}
        for metric in METRICS:
            difference = part[metric] - control[metric]
            row[f"{metric}_mean"] = float(part[metric].mean())
            row[f"{metric}_std"] = float(part[metric].std(ddof=1))
            row[f"{metric}_delta_mean"] = float(difference.mean())
            row[f"{metric}_delta_std"] = float(difference.std(ddof=1))
        row["folds_with_higher_ap"] = int((part["average_precision"] > control["average_precision"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def decide(row):
    """I apply the declared rule to one summary row."""
    if row["variant"] == CONTROL:
        return "control"
    improved = (row["average_precision_delta_mean"] >= MIN_MEAN_AP_GAIN
                and row["folds_with_higher_ap"] >= MIN_FOLDS_BETTER
                and row["brier_score_delta_mean"] <= MAX_MEAN_BRIER_CHANGE)
    return "improvement" if improved else "no improvement"
