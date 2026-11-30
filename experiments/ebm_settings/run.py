"""I test four single EBM settings against the final model's own settings, using the development data only.

The final model is the additive EBM with the repayment-to-income ratio and monotone constraints. Each variant changes
exactly one EBM setting and leaves everything else as it is, so any difference comes from that setting. I compare
ranking and calibration (average precision, ROC AUC, Brier score, log loss) on the same five outer folds as every other
study. I do not choose cutoffs here: an operating-point comparison would only follow if a variant met the declared rule.
The rule, the settings and the fold seed are declared in analysis.py and saved in protocol.json before any fitting.
Nothing here changes the live app, the saved model, its cutoff or any report, and the reserved test split is never read.
Run from the project root with
OMP_NUM_THREADS=1 python -m experiments.ebm_settings.run
"""

import argparse
from copy import deepcopy
from datetime import date
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.affordability_monotone.run import make_pipeline, monotonize
from experiments.ebm_settings.analysis import (CONTROL, MAX_MEAN_BRIER_CHANGE, METRICS, MIN_FOLDS_BETTER,
                                               MIN_MEAN_AP_GAIN, VARIANTS, check_variants, decide, summarise)
from experiments.neural_followup.run import EBM_PARAMETERS
from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import INPUT_COLUMNS, select_model_inputs
from src.model.train_baseline import _fit
from src.studies.tune_logistic_policy import validate_training_path

DIRECTORY = ROOT / "experiments" / "ebm_settings"
RESULTS_DIR = DIRECTORY / "results"
SERIES = "ebm_affordability"  # the final model's series; the monotone directions are applied after fitting
# The control must reproduce the final model's saved out-of-fold scores, or this experiment's plumbing is wrong.
SAVED_FINAL_SCORES = ROOT / "experiments" / "affordability_monotone" / "results" / "oof_predictions.csv"
SAVED_COLUMN = "ebm_affordability_monotone_probability"
CONTROL_TOLERANCE = 1e-6
OUTER_SPLITS = 5


def fit_variant(changes, X, y):
    """I fit the final model's pipeline with one setting changed, then apply its monotone directions."""
    pipeline = make_pipeline(SERIES)
    if changes:
        pipeline.set_params(**{f"model__{name}": value for name, value in changes.items()})
    return monotonize(deepcopy(_fit(pipeline, X, y)))


def score(y, probabilities):
    """I give the four held-out metrics for one set of probabilities."""
    p = np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("Held-out probabilities must be finite.")
    return dict(average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                brier_score=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12))))


def control_difference_from_saved(data, validation_rows, probabilities):
    """I measure how far the control's first-fold scores are from the saved final-model scores."""
    saved = pd.read_csv(SAVED_FINAL_SCORES, usecols=[ID_COL, SAVED_COLUMN]).set_index(ID_COL)[SAVED_COLUMN]
    ids = data.loc[validation_rows, ID_COL]
    return float(np.max(np.abs(saved.loc[ids].to_numpy(dtype=float) - np.asarray(probabilities, dtype=float))))


def declared_protocol():
    """I give the plan that is saved before any model is fitted."""
    return dict(
        purpose="Test whether one EBM setting at a time improves the final model's ranking on development data.",
        series=SERIES, constraint="monotone directions applied after fitting, exactly as for the final model",
        control_ebm_parameters=EBM_PARAMETERS, variants=VARIANTS, outer_folds=OUTER_SPLITS, fold_seed=RANDOM_STATE,
        metrics=list(METRICS),
        decision_rule=dict(min_mean_average_precision_gain=MIN_MEAN_AP_GAIN,
                           min_folds_with_higher_average_precision=MIN_FOLDS_BETTER,
                           max_mean_brier_change=MAX_MEAN_BRIER_CHANGE, otherwise="keep the existing model"),
        control_must_reproduce=dict(file="experiments/affordability_monotone/results/oof_predictions.csv",
                                    column=SAVED_COLUMN, max_abs_difference=CONTROL_TOLERANCE),
        reserved_test_used=False, cutoffs_chosen=False)


def _write_report(output_dir, summary, metadata):
    """I write a short plain report of the results and the declared rule's verdicts."""
    lines = ["# EBM settings: one change at a time", "", f"Review date: {metadata['review_date']}", "",
             "Development data only, five outer folds (seed 42), final-model pipeline with monotone directions. "
             "Ranking and calibration only: no cutoff was chosen and the reserved split was not read.", "",
             f"The control reproduced the saved final-model scores to within {metadata['control_max_abs_difference']:.2e}.", "",
             "| Variant | Setting changed | Average precision (mean ± sd) | Change vs control | Folds higher | Brier change | Verdict |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for row in summary.itertuples():
        changed = ", ".join(f"{k}={v}" for k, v in VARIANTS[row.variant].items()) or "none (final model)"
        lines.append(f"| {row.variant} | {changed} | {row.average_precision_mean:.4f} ± {row.average_precision_std:.4f} | "
                     f"{row.average_precision_delta_mean:+.4f} | {row.folds_with_higher_ap}/{row.folds} | "
                     f"{row.brier_score_delta_mean:+.5f} | {row.decision} |")
    lines += ["", f"Declared rule: mean average-precision gain of at least {MIN_MEAN_AP_GAIN}, higher in at least "
                  f"{MIN_FOLDS_BETTER} of {OUTER_SPLITS} folds, and no worse mean Brier score. Otherwise the existing model stays.",
              "", "A variant that met the rule would still need cutoffs chosen on inner folds, new SHAP and LIME references, "
                  "seed refits and fresh validation evidence before it could replace the frozen model. It could not be "
                  "presented as an untouched final test, because the reserved split has already been used."]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n")


def run_experiment(train_file=PROCESSED_DIR / "train.csv", output_dir=RESULTS_DIR, review_date="2026-11-27"):
    """I run every variant on every outer fold and save the results, the verdicts and their provenance."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)  # refuses the reserved test file before any rows are read
    check_variants(VARIANTS, EBM_PARAMETERS)
    output_dir = Path(output_dir)
    if (output_dir / "metadata.json").exists():
        raise FileExistsError("Results already exist here. Choose a new --output-dir instead of overwriting them.")
    data = pd.read_csv(train_file).reset_index(drop=True)
    if not {ID_COL, TARGET, *PROTECTED, *INPUT_COLUMNS}.issubset(data.columns):
        raise ValueError("The development table is missing required columns.")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Development identities must be unique and non-missing.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Development labels must contain both 0 and 1 without missing values.")
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    # The same outer folds as every other study and the final model: project seed, stratified, shuffled.
    splits = list(StratifiedKFold(OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    output_dir.mkdir(parents=True, exist_ok=True)
    protocol = declared_protocol()
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False) + "\n")
    sources = ["experiments/ebm_settings/run.py", "experiments/ebm_settings/analysis.py",
               "experiments/affordability_monotone/run.py", "experiments/neural_followup/run.py",
               "src/core/config.py", "src/core/preprocessing.py", "src/model/train_baseline.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_sha256=hashlib.sha256((output_dir / "protocol.json").read_bytes()).hexdigest(),
                    training_file="data/processed/train.csv" if train_file.name == "train.csv" else str(train_file),
                    training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(), training_rows=len(data),
                    default_count=int(y.sum()), final_test_used=False, final_model_refit=False, model_saved=False,
                    live_app_changed=False, control_max_abs_difference=None,
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "interpret-core"]})
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")

    rows = []
    for fold, (fit_rows, validation_rows) in enumerate(splits, start=1):
        X_fit, y_fit, X_val, y_val = X.iloc[fit_rows], y.iloc[fit_rows], X.iloc[validation_rows], y.iloc[validation_rows]
        for variant, changes in VARIANTS.items():
            started = time.perf_counter()
            probabilities = fit_variant(changes, X_fit, y_fit).predict_proba(X_val)[:, 1]
            seconds = time.perf_counter() - started
            if fold == 1 and variant == CONTROL:
                # Fail fast: if the control is not the final model, nothing after it can be trusted.
                metadata["control_max_abs_difference"] = control_difference_from_saved(data, validation_rows, probabilities)
                if metadata["control_max_abs_difference"] > CONTROL_TOLERANCE:
                    raise RuntimeError("The control does not reproduce the saved final-model scores "
                                       f"(max difference {metadata['control_max_abs_difference']:.3e}). Stopping before the other fits.")
                print(f"control reproduces the saved final-model scores (max difference {metadata['control_max_abs_difference']:.2e})", flush=True)
            rows.append(dict(variant=variant, fold=fold, fit_seconds=round(seconds, 1), **score(y_val, probabilities)))
            print(f"fold {fold}/{OUTER_SPLITS} {variant:16s} AP {rows[-1]['average_precision']:.4f}  "
                  f"Brier {rows[-1]['brier_score']:.4f}  ({seconds:.0f}s)", flush=True)

    fold_metrics = pd.DataFrame(rows)
    summary = summarise(fold_metrics)
    summary["decision"] = summary.apply(decide, axis=1)
    fold_metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    metadata["status"] = "complete"
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _write_report(output_dir, summary, metadata)
    return dict(summary=summary, metadata=metadata)


def main():
    """When I run this file from the terminal, I run the experiment and print the verdicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--review-date", default="2026-11-27")
    args = parser.parse_args()
    result = run_experiment(args.train_file, args.output_dir, review_date=args.review_date)
    print(result["summary"][["variant", "average_precision_mean", "average_precision_delta_mean",
                             "folds_with_higher_ap", "brier_score_delta_mean", "decision"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
