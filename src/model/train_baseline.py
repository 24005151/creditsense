"""I compare a dummy classifier with logistic regression on the training split.

Run from the project root with: python -m src.model.train_baseline
"""

import argparse
import hashlib
import json
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, MODELS_DIR, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS, build_model_pipeline, select_model_inputs


# I use one provisional cutoff for the classification scores in each comparison.
THRESHOLD = 0.5
METRICS = ["roc_auc", "average_precision", "recall", "precision", "false_positive_rate", "brier_score", "accuracy"]


def evaluate_predictions(y_true, probabilities, threshold=THRESHOLD):
    """I calculate probability scores and errors at an explicit threshold."""
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    # I fix the label order so all four error counts are available even if no defaults are flagged.
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    # Ranking scores and Brier score use the probabilities directly.
    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "false_positive_rate": fp / (fp + tn),
        "brier_score": brier_score_loss(y_true, probabilities),
        "accuracy": accuracy_score(y_true, predicted),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def calibration_table(y_true, probabilities, model_name):
    """I summarise held-out fold predictions in fixed probability bins."""
    probabilities = np.asarray(probabilities)
    # I use ten equal-width bins and put an exact probability of 1 in the last bin.
    bins = np.minimum((probabilities * 10).astype(int), 9)
    rows = []
    # I export empty bins as well so the models can be plotted on the same scale.
    for index in range(10):
        selected = bins == index
        rows.append({
            "model": model_name, "bin_lower": index / 10, "bin_upper": (index + 1) / 10,
            "count": int(selected.sum()),
            "mean_probability": float(probabilities[selected].mean()) if selected.any() else None,
            "observed_default_rate": float(np.asarray(y_true)[selected].mean()) if selected.any() else None,
        })
    return rows


def _fit(pipeline, X, y):
    # I stop if a fit does not converge, rather than reporting its scores.
    """I fit a pipeline, stopping with an error if the solver does not converge."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return pipeline.fit(X, y)


def _write_report(reports_dir, summary, pooled, metadata):
    """I write the baseline report from the fold results and pooled held-out errors."""
    labels = {
        "roc_auc": "ROC-AUC", "average_precision": "Average precision",
        "recall": "Default recall", "precision": "Default precision",
        "false_positive_rate": "False-positive rate", "brier_score": "Brier score",
        "accuracy": "Accuracy",
    }
    # The report looks up the fold summaries and uses pooled predictions for its error counts.
    indexed = summary.set_index(["model", "metric"])
    lines = [
        "# Baseline validation results", "",
        f"For this first comparison, I used {metadata['training_rows']:,} training applications "
        f"({metadata['default_count']:,} defaults, {metadata['default_rate']:.2%}). "
        "The test set was not loaded by the training command.", "",
        "The target is default within 24 months: 1 means default and 0 means "
        "no default recorded in that period. A zero label does not establish "
        "repayment over the full loan term.", "",
        "## Method", "",
        f"I used the same {metadata['cv_folds']} shuffled, stratified folds for both models, "
        f"with random_state={metadata['random_state']}. Each applicant gets a validation "
        "prediction from a model that didn't fit on their row. Each fold also fits "
        "its own savings imputation, address imputation and scaling.", "",
        "The logistic regression baseline uses L2 regularisation, C=1, lbfgs and no class weighting. "
        "The dummy predicts the default proportion in its training fold. "
        "Both use the same preprocessing.", "",
        "I left the five attributes marked protected out of prediction inputs. "
        "They are kept separately with the validation predictions for the fairness audit.", "",
        "The pipeline scales numeric inputs and the two income ratios. Yes/No inputs "
        "map to 1/0, and the other categories use one-hot encoding. No account and "
        "No credits taken stay separate. Unsupported categories raise an error. "
        "At this stage, I had not compared ordinal encoding, missingness indicators, "
        "class weighting or a version without the two ratios.", "",
        "## Cross-validation scores", "",
        "The table shows the mean ± sample standard deviation across folds. The standard "
        "deviation shows how much the folds vary; it isn't a confidence interval. Higher scores are better "
        "except for false-positive rate and Brier score, where lower is better.", "",
        "| Metric | Dummy | Logistic regression |", "| --- | --- | --- |",
    ]
    for metric in METRICS:
        values = []
        for name in ["dummy", "logistic_regression"]:
            row = indexed.loc[(name, metric)]
            values.append(f"{row['mean']:.4f} ± {row['std']:.4f}")
        lines.append(f"| {labels[metric]} | {' | '.join(values)} |")
    dummy = pooled["dummy"]
    logistic = pooled["logistic_regression"]
    lines += [
        "", "I'm reporting average precision, which is calculated "
        "differently from trapezoidal PR-AUC.", "",
        "I'm starting with a threshold of 0.5. I still need to justify the final "
        "cutoff. Precision is recorded as zero when a model "
        "predicts no defaults.", "",
        "The dummy's pooled ROC-AUC can differ slightly from 0.5 because its "
        "training-fold class proportions vary; its within-fold ROC-AUC is 0.5. "
        "I use the fold means above for the main model comparison.", "",
        "## Errors in the validation predictions", "",
        "Each applicant is counted once, using the prediction from their validation fold.", "",
        "| Model | Correctly unflagged non-defaults (TN) | False default flags (FP) | Missed defaults (FN) | Detected defaults (TP) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, label in [("dummy", "Dummy"), ("logistic_regression", "Logistic regression")]:
        result = pooled[name]
        lines.append(f"| {label} | {result['tn']} | {result['fp']} | {result['fn']} | {result['tp']} |")
    logistic_auc = indexed.loc[("logistic_regression", "roc_auc"), "mean"]
    logistic_ap = indexed.loc[("logistic_regression", "average_precision"), "mean"]
    delta_auc = logistic_auc - indexed.loc[("dummy", "roc_auc"), "mean"]
    lines += [
        "", "## What the results show", "",
        f"The dummy achieves {dummy['accuracy']:.2%} accuracy while detecting "
        f"{dummy['recall']:.2%} of defaults at 0.5. That shows why I need to look "
        "at default recall as well as accuracy.", "",
        f"Logistic regression has mean ROC-AUC {logistic_auc:.4f} "
        f"({delta_auc:+.4f} relative to the dummy) and mean average precision "
        f"{logistic_ap:.4f}. At the starting threshold it misses "
        f"{logistic['fn']} of {metadata['default_count']} defaults. It also flags "
        f"{logistic['fp']} applicants labelled non-defaulting within 24 months. "
        "If the app declined everyone flagged as a default, these applicants "
        "would be rejected despite their non-default labels.", "",
        f"Across all validation predictions, Brier scores are {dummy['brier_score']:.4f} for the dummy and "
        f"{logistic['brier_score']:.4f} for logistic regression. Brier score measures "
        "overall probability error. At this stage, I had not checked calibration using "
        "the counts, predicted probabilities and observed rates in "
        "baseline_calibration.csv.", "",
        "This was my first baseline on synthetic data. At this stage, I had not compared "
        "other models, chosen the final threshold or run the fairness audit. Leaving protected "
        "attributes out doesn't remove their proxies. These results don't show "
        "how the model would perform on real applicants or whether the system "
        "meets regulatory requirements.", "",
        "## My plan after this baseline", "",
        "- I planned to compare the two ratio features with a baseline without them.",
        "- I planned to compare class weighting, other category encodings and a small decision tree using the same folds.",
        "- I planned to check errors across groups, including the uncertainty in those estimates.",
        "- I planned to build individual explanations and applicant notices.",
        "- I planned to choose and justify the threshold using development data before the final test evaluation.", "",
        "**Update on 16 November:** I have since completed the model-family, ratio and class-weighting "
        "comparisons, the calibration review, the initial group-error audit and the local explanations. "
        "These later findings are listed in [the report index](../README.md). "
        "Other category encodings and missingness indicators remain untested. "
        "The final model, cutoff, fairness response and reserved evaluation remain open.", "",
        "The saved logistic_baseline.joblib is refitted on all training rows for "
        "the app. The scores above come from validation predictions.", "",
        "## Run it again", "", "```bash", "python -m src.model.train_baseline", "```", "",
        "baseline_metadata.json records the training-file hash, source hashes, "
        "package versions, settings and fitted feature names. CSV outputs contain "
        "fold scores, score summaries, held-out predictions and calibration bins.", "",
    ]
    (reports_dir / "baseline_results.md").write_text("\n".join(lines), encoding="utf-8")


def run_baseline(train_file, reports_dir, model_path, n_splits=5):
    """I cross-validate the logistic baseline and the dummy, then fit and save the logistic model."""
    train_file, reports_dir, model_path = map(Path, (train_file, reports_dir, model_path))
    # I reject the reserved test file before reading any rows.
    if train_file.name.lower() == "test.csv" or train_file.resolve() == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The final test split cannot be used for baseline development.")
    data = pd.read_csv(train_file)
    required = [ID_COL, TARGET, *PROTECTED]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing label or audit columns: {', '.join(missing)}")
    # I keep one stable identifier per applicant for the saved audit rows.
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Training application IDs must be non-missing and unique.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Training labels must contain both 0 and 1, without missing values.")
    y = data[TARGET].astype(int)
    # Both labels must appear in every validation fold to calculate ROC-AUC.
    if n_splits < 2 or y.value_counts().min() < n_splits:
        raise ValueError("Each class needs at least one applicant per validation fold.")
    X = select_model_inputs(data)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    # I reuse the same fit and validation rows for both models.
    splits = list(splitter.split(X, y))
    # The dummy predicts the training fold default rate for every applicant.
    candidates = {
        "dummy": build_model_pipeline(DummyClassifier(strategy="prior")),
        "logistic_regression": build_model_pipeline(),
    }
    # Audit columns are kept in a separate output, never passed to the estimators.
    out_of_fold = data[[ID_COL, *PROTECTED, TARGET]].copy()
    out_of_fold["fold"] = 0
    fold_rows, calibration_rows = [], []
    pooled = {}
    for name, candidate in candidates.items():
        # I start with missing scores so the coverage check catches any skipped row.
        probabilities = np.full(len(data), np.nan)
        for fold, (fit_rows, validation_rows) in enumerate(splits, start=1):
            # I clone the pipeline so imputation and scaling are fitted afresh on the fit rows.
            fitted = _fit(clone(candidate), X.iloc[fit_rows], y.iloc[fit_rows])
            fold_probabilities = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            # I write each score back to its original row to keep it aligned with the audit columns.
            probabilities[validation_rows] = fold_probabilities
            out_of_fold.loc[validation_rows, "fold"] = fold
            fold_rows.append({
                "model": name, "fold": fold,
                "fit_rows": len(fit_rows), "validation_rows": len(validation_rows),
                "threshold": THRESHOLD,
                **evaluate_predictions(y.iloc[validation_rows], fold_probabilities),
            })
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Some applicants do not have a held-out fold prediction.")
        out_of_fold[f"{name}_probability"] = probabilities
        out_of_fold[f"{name}_prediction"] = (probabilities >= THRESHOLD).astype(int)
        pooled[name] = evaluate_predictions(y, probabilities)
        calibration_rows.extend(calibration_table(y, probabilities, name))
    folds = pd.DataFrame(fold_rows)
    # I report the mean and spread across folds alongside the metrics from all held-out rows.
    summary_rows = []
    for name in candidates:
        for metric in METRICS:
            values = folds.loc[folds["model"].eq(name), metric]
            summary_rows.append({
                "model": name, "metric": metric, "mean": values.mean(),
                "std": values.std(ddof=1), "pooled_oof": pooled[name][metric],
            })
    summary = pd.DataFrame(summary_rows)
    # I refit the saved logistic pipeline on all training rows after collecting the fold scores.
    final_model = _fit(clone(candidates["logistic_regression"]), X, y)
    feature_names = final_model.named_steps["preprocessing"].get_feature_names_out().tolist()
    # I record the input file, feature settings, package versions and source files used for this run.
    metadata = {
        "training_file": train_file.name,
        "training_file_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "training_rows": len(data), "default_count": int(y.sum()), "default_rate": float(y.mean()),
        "test_set_used": False, "cv_folds": n_splits, "random_state": RANDOM_STATE,
        "threshold": THRESHOLD, "threshold_status": "provisional; not selected as a lending policy",
        "excluded_columns": [ID_COL, TARGET, *PROTECTED],
        "input_columns": INPUT_COLUMNS, "one_hot_reference_levels": {k: v[0] for k, v in CATEGORIES.items()},
        "feature_names": feature_names, "transformed_feature_count": len(feature_names),
        "logistic_parameters": {
            "C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 2000,
            "tol": 1e-6, "class_weight": None,
        },
        "logistic_iterations": final_model.named_steps["model"].n_iter_.tolist(),
        "package_versions": {name: version(name) for name in ["scikit-learn", "pandas", "numpy", "joblib"]},
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest()
            for name in ["core/config.py", "core/preprocessing.py", "model/train_baseline.py"]
        },
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(reports_dir / "baseline_cv_folds.csv", index=False, float_format="%.10f")
    summary.to_csv(reports_dir / "baseline_cv_summary.csv", index=False, float_format="%.10f")
    out_of_fold.to_csv(reports_dir / "baseline_oof_predictions.csv", index=False, float_format="%.10f")
    pd.DataFrame(calibration_rows).to_csv(reports_dir / "baseline_calibration.csv", index=False, float_format="%.10f")
    (reports_dir / "baseline_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    _write_report(reports_dir, summary, pooled, metadata)
    joblib.dump(final_model, model_path, compress=3)
    # I check that the stored pipeline returns the same scores after loading it back.
    reloaded = joblib.load(model_path)
    np.testing.assert_array_equal(final_model.predict_proba(X.iloc[:10]), reloaded.predict_proba(X.iloc[:10]))
    # I save a development-only SHAP reference for this exact fitted artifact.
    from src.explain.explain_shap import write_reference
    write_reference(
        reloaded, X, model_path.with_name(model_path.stem + "_shap_reference.json"),
        model_path=model_path, development_path=train_file,
    )
    from src.explain.explain_lime import write_reference as write_lime_reference
    write_lime_reference(
        reloaded, X, model_path.with_name(model_path.stem + "_lime_reference.json"),
        model_path=model_path, development_path=train_file,
    )
    return summary


def main():
    """When I run this file from the terminal, I run the baseline and print the cross-validated summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "01_baseline")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "logistic_baseline.joblib")
    args = parser.parse_args()
    summary = run_baseline(args.train_file, args.reports_dir, args.model_path)
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults: {args.reports_dir}")
    print(f"Saved pipeline: {args.model_path}")
    print("The test set was not loaded. Threshold 0.5 is provisional.")


if __name__ == "__main__":
    main()
