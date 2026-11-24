"""I compare logistic regression with and without the two income ratios.

Run from the project root with: python -m src.studies.compare_ratios
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import (
    INPUT_COLUMNS, NUMERIC_COLUMNS, RATIO_COLUMNS, build_model_pipeline, select_model_inputs,
)
from src.model.train_baseline import METRICS, THRESHOLD, _fit, calibration_table, evaluate_predictions


LABELS = {"with_ratios": "With both ratios", "without_ratios": "Without the ratios"}


def make_variants():
    """I change only the numeric columns supplied to the logistic estimator."""
    variants = {name: build_model_pipeline() for name in LABELS}
    # I leave the feature generator in both variants and drop the two ratios at the numeric selector.
    # The original income, debt and expense inputs still reach both models.
    columns = variants["without_ratios"].named_steps["preprocessing"].named_steps["columns"]
    columns.set_params(transformers=[
        (name, transformer, list(NUMERIC_COLUMNS) if name == "numeric" else selected)
        for name, transformer, selected in columns.transformers
    ])
    return variants


def _write_report(reports_dir, summary, folds, pooled, metadata):
    """I write the income-ratio report from the fold and pooled results."""
    indexed = summary.set_index(["variant", "metric"])
    metric_labels = {
        "roc_auc": "ROC-AUC", "average_precision": "Average precision",
        "recall": "Default recall", "precision": "Default precision",
        "false_positive_rate": "False-positive rate", "brier_score": "Brier score",
        "accuracy": "Accuracy",
    }
    names = list(LABELS)
    with_count = metadata["variants"]["with_ratios"]["transformed_feature_count"]
    without_count = metadata["variants"]["without_ratios"]["transformed_feature_count"]
    parameters = metadata["variants"]["with_ratios"]["model_parameters"]
    lines = [
        "# Income-ratio comparison", "",
        f"I compared logistic regression with both income ratios against the same model without them, "
        f"using {metadata['training_rows']:,} training applications ({metadata['default_count']:,} defaults). "
        "The final test set was not loaded.", "",
        "## What changed", "",
        "The two ratios are existing debt divided by annual gross income, and monthly expenses divided "
        "by monthly gross income (annual income divided by 12). Raw income, debt and expenses remain in both variants. "
        "The ratios give logistic regression an additional way to represent their relationships.", "",
        "Both variants use the existing input validation and feature generator. The generator still constructs "
        "the ratios, but the without-ratios variant excludes those two columns before numeric imputation, "
        "scaling and the logistic estimator. Binary and one-hot category columns are unchanged.", "",
        f"There are {with_count} transformed inputs with the ratios and {without_count} without them. "
        "The raw applicant inputs, protected-attribute exclusions and category reference levels are the same.", "",
        f"Both variants use L2-regularised logistic regression with C={parameters['C']}, "
        f"solver={parameters['solver']}, max_iter={parameters['max_iter']}, tol={parameters['tol']} "
        f"and class_weight={parameters['class_weight']}. These settings were kept fixed. "
        "There was no hyperparameter, class-weight or threshold search in this experiment.", "",
        "## Validation", "",
        f"Both variants use the same {metadata['cv_folds']} shuffled, stratified training-data folds and seed "
        f"{RANDOM_STATE}, matching the earlier model comparison. Each fold fits its own account-holder savings "
        "imputation, address-history imputation and scaling. IDs, labels and the five marked protected attributes "
        "stay outside the prediction inputs. The held-out prediction CSV retains separate audit columns.", "",
        "Average precision is the primary ranking measure. The table shows fold means ± sample standard "
        "deviations, not confidence intervals. Lower Brier score and false-positive rate are better. "
        "Threshold-based metrics use the provisional cutoff 0.5.", "",
        "| Metric | With both ratios | Without the ratios |",
        "| --- | --- | --- |",
    ]
    for metric in METRICS:
        cells = [f"{indexed.loc[(name, metric), 'mean']:.4f} ± {indexed.loc[(name, metric), 'std']:.4f}" for name in names]
        lines.append(f"| {metric_labels[metric]} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Paired fold differences", "",
        "Each difference is with-ratios minus without-ratios on the same fold. Positive ROC-AUC and "
        "average-precision differences favour including the ratios; negative Brier differences favour them. "
        "I consider changes in recall, precision and false flags together. The spread across the "
        "paired folds is descriptive and is not a significance test.", "",
        "| Metric | Mean difference | Standard deviation of differences |",
        "| --- | --- | --- |",
    ]
    for metric in METRICS:
        # I match the two scores by fold before taking their difference.
        paired = folds.pivot(index="fold", columns="variant", values=metric)
        differences = paired["with_ratios"] - paired["without_ratios"]
        lines.append(f"| {metric_labels[metric]} | {differences.mean():+.4f} | {differences.std(ddof=1):.4f} |")
    lines += [
        "", "## Errors at the starting cutoff", "",
        "These counts pool held-out predictions, with one prediction per training applicant per variant. "
        "A false default flag concerns someone labelled non-defaulting within 24 months, "
        "which does not establish repayment across the full loan term.", "",
        "| Variant | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in names:
        row = pooled[name]
        lines.append(f"| {LABELS[name]} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |")
    ap = folds.pivot(index="fold", columns="variant", values="average_precision")
    ap_differences = ap["with_ratios"] - ap["without_ratios"]
    with_ap = indexed.loc[("with_ratios", "average_precision"), "mean"]
    without_ap = indexed.loc[("without_ratios", "average_precision"), "mean"]
    with_errors, without_errors = pooled["with_ratios"], pooled["without_ratios"]
    lines += [
        "", "## What the comparison shows", "",
        f"Mean average precision is {with_ap:.4f} with the ratios and {without_ap:.4f} without them "
        f"(difference {ap_differences.mean():+.4f}). Including them gives a higher average precision in "
        f"{int((ap_differences > 0).sum())} of {metadata['cv_folds']} folds. "
        f"At the starting cutoff, with-ratios minus without-ratios gives "
        f"{with_errors['tp'] - without_errors['tp']:+d} detected defaults and "
        f"{with_errors['fp'] - without_errors['fp']:+d} false default flags.", "",
        "This tests the joint contribution of the two ratios for the current logistic model. "
        "It does not identify which ratio contributes more, establish their value for another model family, "
        "or show performance on real applicants. It is development evidence from the existing training data, "
        "not an independent final test evaluation.", "",
        "The cutoff and model settings remain provisional. At this stage, I had not assessed fairness, "
        "calibration or applicant explanations. Brier score measures overall probability "
        "error; the saved calibration-bin CSV supports further inspection. "
        "This command does not replace any saved model or earlier comparison output.", "",
        "**Update on 16 November:** I have since completed the [class-weighting comparison](../04_class_weighting/class_weighting.md), "
        "[calibration and group-error review](../05_calibration_cutoffs/calibration_and_cutoffs.md) and local applicant explanations. "
        "The final model, cutoff, fairness response and reserved evaluation remain open.", "",
        "## Reproduce", "", "```bash", "OMP_NUM_THREADS=1 python -m src.studies.compare_ratios", "```", "",
        "The command saves fold scores, score summaries, held-out predictions, calibration bins and metadata. "
        "No full-training refit or saved-model selection is performed by this comparison.", "",
        "## Method references", "",
        "- [Pipelines and leakage, scikit-learn 1.7](https://scikit-learn.org/1.7/common_pitfalls.html#data-leakage)",
        "- [ColumnTransformer, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.compose.ColumnTransformer.html)", "",
    ]
    (reports_dir / "ratio_ablation.md").write_text("\n".join(lines), encoding="utf-8")


def run_ratio_comparison(train_file, reports_dir, n_splits=5):
    """I cross-validate logistic regression with and without the two income ratios on the same folds."""
    train_file, reports_dir = map(Path, (train_file, reports_dir))
    # I check the filename and resolved path so the holdout stays reserved.
    if train_file.name.lower() == "test.csv" or train_file.resolve().name.lower() == "test.csv" or train_file.resolve() == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The final test split cannot be used for the ratio comparison.")
    data = pd.read_csv(train_file)
    missing = sorted(set([ID_COL, TARGET, *PROTECTED]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing label or audit columns: {', '.join(missing)}")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Training application IDs must be non-missing and unique.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Training labels must contain both 0 and 1, without missing values.")
    y = data[TARGET].astype(int)
    # Every validation fold needs at least one row from each class for ROC-AUC.
    if n_splits < 2 or y.value_counts().min() < n_splits:
        raise ValueError("Each class needs at least one applicant per validation fold.")
    X = select_model_inputs(data)
    # I use the same fit and validation rows so ratio inclusion is the only change.
    splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    variants = make_variants()
    # I keep the audit columns in the prediction export, separate from the model inputs.
    out_of_fold = data[[ID_COL, *PROTECTED, TARGET]].copy()
    out_of_fold["fold"] = 0
    rows, calibration_rows, pooled, variant_metadata = [], [], {}, {}
    for name, candidate in variants.items():
        # I track coverage by starting each variant with a missing score for every row.
        probabilities = np.full(len(data), np.nan)
        for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
            # I learn imputation, scaling and model coefficients on the fit rows of this fold.
            fitted = _fit(clone(candidate), X.iloc[fit_rows], y.iloc[fit_rows])
            predictions = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            probabilities[validation_rows] = predictions
            out_of_fold.loc[validation_rows, "fold"] = fold
            preprocessing = fitted.named_steps["preprocessing"]
            numeric = preprocessing.named_steps["columns"].named_transformers_["numeric"]
            # I record the fitted feature count and imputation values alongside the fold metrics.
            features = preprocessing.get_feature_names_out().tolist()
            rows.append({
                "variant": name, "fold": fold, "fit_rows": len(fit_rows), "validation_rows": len(validation_rows),
                "threshold": THRESHOLD, "feature_count": len(features),
                "savings_median": preprocessing.named_steps["features"].savings_median_,
                "address_median": numeric.named_steps["imputer"].statistics_[NUMERIC_COLUMNS.index("years_at_current_address")],
                "iterations": int(fitted.named_steps["model"].n_iter_[0]),
                **evaluate_predictions(y.iloc[validation_rows], predictions),
            })
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Some applicants do not have a held-out fold prediction.")
        out_of_fold[f"{name}_probability"] = probabilities
        out_of_fold[f"{name}_prediction"] = (probabilities >= THRESHOLD).astype(int)
        pooled[name] = evaluate_predictions(y, probabilities)
        for row in calibration_table(y, probabilities, name):
            row["variant"] = row.pop("model")
            calibration_rows.append(row)
        # I save which ratio features reached the estimator and the settings used for this variant.
        variant_metadata[name] = {
            "include_ratios": name == "with_ratios", "feature_names": features,
            "transformed_feature_count": len(features),
            "ratio_features_in_model": [column for column in RATIO_COLUMNS if f"numeric__{column}" in features],
            "model_parameters": candidate.named_steps["model"].get_params(),
        }
    folds = pd.DataFrame(rows)
    # I summarise the fold scores and the metrics calculated from all held-out predictions.
    summary = pd.DataFrame([
        {"variant": name, "metric": metric, "mean": folds.loc[folds.variant.eq(name), metric].mean(),
         "std": folds.loc[folds.variant.eq(name), metric].std(ddof=1), "pooled_oof": pooled[name][metric]}
        for name in variants for metric in METRICS
    ])
    # I save the input hash and source hashes for tracing this run.
    metadata = {
        "training_file": train_file.name, "training_file_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "training_rows": len(data), "default_count": int(y.sum()), "default_rate": float(y.mean()),
        "test_set_used": False, "cv_folds": n_splits, "random_state": RANDOM_STATE,
        "primary_metric": "average_precision", "threshold": THRESHOLD,
        "threshold_status": "provisional; not selected as a lending policy",
        "tuning": "none; only ratio inclusion differs", "final_model_selected": False,
        "excluded_columns": [ID_COL, TARGET, *PROTECTED], "input_columns": INPUT_COLUMNS,
        "variants": variant_metadata,
        "package_versions": {name: version(name) for name in ["scikit-learn", "numpy", "pandas", "joblib"]},
        "source_sha256": {name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest()
                          for name in ["core/config.py", "core/preprocessing.py", "model/train_baseline.py", "studies/compare_ratios.py"]},
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(reports_dir / "ratio_cv_folds.csv", index=False, float_format="%.10f")
    summary.to_csv(reports_dir / "ratio_cv_summary.csv", index=False, float_format="%.10f")
    out_of_fold.to_csv(reports_dir / "ratio_oof_predictions.csv", index=False, float_format="%.10f")
    pd.DataFrame(calibration_rows).to_csv(reports_dir / "ratio_calibration.csv", index=False, float_format="%.10f")
    (reports_dir / "ratio_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    _write_report(reports_dir, summary, folds, pooled, metadata)
    return summary


def main():
    """When I run this file from the terminal, I run the comparison and print the mean results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "03_income_ratios")
    args = parser.parse_args()
    summary = run_ratio_comparison(args.train_file, args.reports_dir)
    print(summary.pivot(index="variant", columns="metric", values="mean").to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults: {args.reports_dir / 'ratio_ablation.md'}")
    print("The final test set was not loaded. Earlier models and comparison outputs were not replaced.")


if __name__ == "__main__":
    main()
