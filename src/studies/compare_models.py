"""I compare fixed model settings using only the training split.

Run from the project root with: python -m src.studies.compare_models
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.core.config import ID_COL, MODELS_DIR, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import CATEGORIES, INPUT_COLUMNS, NUMERIC_COLUMNS, build_model_pipeline, select_model_inputs
from src.model.train_baseline import METRICS, THRESHOLD, _fit, calibration_table, evaluate_predictions


LABELS = {
    "dummy": "Dummy", "logistic_regression": "Logistic regression",
    "decision_tree": "Shallow decision tree", "random_forest": "Random forest",
    "hist_gradient_boosting": "Histogram gradient boosting",
}


def make_candidates():
    """I keep the initial settings fixed before inspecting comparison scores."""
    candidates = {
        "dummy": build_model_pipeline(DummyClassifier(strategy="prior")),
        "logistic_regression": build_model_pipeline(),
        # I keep this tree shallow enough to print the full rule list.
        "decision_tree": build_model_pipeline(DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=50, random_state=RANDOM_STATE,
        )),
        "random_forest": build_model_pipeline(RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=20,
            max_features="sqrt", bootstrap=True, class_weight=None,
            n_jobs=1, random_state=RANDOM_STATE,
        )),
        # Boosting receives the same one-hot columns as the other candidates.
        "hist_gradient_boosting": build_model_pipeline(HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0,
            categorical_features=None, early_stopping=False, random_state=RANDOM_STATE,
        )),
    }
    # Trees split on ordered values. Keep the imputation and encoding while skipping numeric scaling.
    for name in ["decision_tree", "random_forest", "hist_gradient_boosting"]:
        candidates[name].set_params(preprocessing__columns__numeric__scaler="passthrough")
    return candidates


def tree_rules_text(pipeline):
    """I show every rule in raw numeric units and use the comparison cutoff."""
    model = pipeline.named_steps["model"]
    tree = model.tree_
    features = pipeline.named_steps["preprocessing"].get_feature_names_out()
    preprocessing = pipeline.named_steps["preprocessing"]
    numeric = preprocessing.named_steps["columns"].named_transformers_["numeric"]
    # I include the fitted fill values so the printed rules can be followed from raw inputs.
    savings_median = preprocessing.named_steps["features"].savings_median_
    address_median = numeric.named_steps["imputer"].statistics_[NUMERIC_COLUMNS.index("years_at_current_address")]
    default_index = model.classes_.tolist().index(1)
    lines = [
        "Shallow tree refitted on all training rows; this is not the selected final model.",
        "Numeric thresholds use original units after imputation. Ratios are dimensionless.",
        f"Missing account-holder savings use the refit median: {savings_median:.17g} GBP.",
        f"Missing address history uses the refit median: {address_median:.17g} years.",
        "Recorded structural zeros remain zero. The saved pipeline validates and transforms raw records.",
        "debt_to_annual_income = existing_debt_gbp / annual_income_gbp.",
        "expenses_to_monthly_income = monthly_expenses_gbp / (annual_income_gbp / 12).",
        "The tree compares transformed inputs after scikit-learn's float32 conversion.",
        "Binary and one-hot category columns use 0/1; reference levels are in the metadata.",
        "Leaf probabilities are training proportions, not calibrated or held-out estimates.",
        "The default flag uses probability >= 0.5, matching the comparison.", "",
    ]

    def visit(node, depth):
        """I write one node of the tree, then its children, as indented if/else rules."""
        indent = "    " * depth
        # Matching child indices identify a leaf. Use its fitted class proportions.
        if tree.children_left[node] == tree.children_right[node]:
            weights = tree.value[node][0]
            probability = float(weights[default_index] / weights.sum())
            # I use the comparison cutoff for the leaf flag, including exact ties.
            lines.append(
                f"{indent}leaf: training_rows={tree.n_node_samples[node]}, "
                f"default_probability={probability:.17g}, "
                f"default_flag_at_0.5={int(probability >= THRESHOLD)}"
            )
            return
        feature = features[tree.feature[node]]
        # I keep full split precision for comparison with the inputs converted to float32 by the tree.
        threshold = tree.threshold[node]
        lines.append(f"{indent}if {feature} <= {threshold:.17g}:")
        visit(tree.children_left[node], depth + 1)
        lines.append(f"{indent}else ({feature} > {threshold:.17g}):")
        visit(tree.children_right[node], depth + 1)

    visit(0, 0)
    return "\n".join(lines) + "\n"


def _write_comparison_report(reports_dir, summary, folds, pooled, metadata):
    """I write the five-model comparison report from the fold and pooled results."""
    indexed = summary.set_index(["model", "metric"])
    names = list(LABELS)
    metric_labels = {
        "roc_auc": "ROC-AUC", "average_precision": "Average precision",
        "recall": "Default recall", "precision": "Default precision",
        "false_positive_rate": "False-positive rate", "brier_score": "Brier score",
        "accuracy": "Accuracy",
    }
    tree_parameters = metadata["model_parameters"]["decision_tree"]
    forest_parameters = metadata["model_parameters"]["random_forest"]
    boosting_parameters = metadata["model_parameters"]["hist_gradient_boosting"]
    lines = [
        "# Initial model comparison", "",
        f"I compared {len(names)} models using {metadata['training_rows']:,} training applications "
        f"({metadata['default_count']:,} defaults). The final test set was not loaded.", "",
        "## Method", "",
        f"All models use the same {metadata['cv_folds']} shuffled, stratified folds and seed {RANDOM_STATE}. "
        "Each applicant has one held-out prediction per model. Imputation is fitted separately inside each fold. "
        "The ID, target and five marked protected attributes are excluded from prediction inputs. "
        "Audit attributes are retained separately in the prediction CSV.", "",
        "The numeric inputs and two ratios are scaled for logistic regression and the dummy. "
        "The tree-based models use the same features, imputation and one-hot encoding without numeric scaling. "
        "Unsupported categories are rejected.", "",
        "These are fixed initial settings, chosen before inspecting the comparison scores. "
        "There was no hyperparameter or threshold search. Logistic regression keeps the original baseline settings. "
        f"The shallow tree has maximum depth {tree_parameters['max_depth']} and at least "
        f"{tree_parameters['min_samples_leaf']} training rows per leaf. "
        f"Random forest uses {forest_parameters['n_estimators']} trees, maximum depth "
        f"{forest_parameters['max_depth']}, minimum leaf size {forest_parameters['min_samples_leaf']}, "
        f"max_features={forest_parameters['max_features']}, bootstrap={forest_parameters['bootstrap']} "
        f"and class_weight={forest_parameters['class_weight']}. "
        f"Boosting uses {boosting_parameters['max_iter']} iterations, learning rate "
        f"{boosting_parameters['learning_rate']}, at most {boosting_parameters['max_leaf_nodes']} leaves per tree, "
        f"minimum leaf size {boosting_parameters['min_samples_leaf']} and L2 regularisation "
        f"{boosting_parameters['l2_regularization']}. Early stopping is disabled. "
        "Full settings are saved in comparison_metadata.json.", "",
        "Average precision is the primary ranking measure for this comparison, with ROC-AUC also reported. "
        "Average precision and trapezoidal PR-AUC are different summaries. "
        "The earlier 0.04 'PR-AUC' tolerance has not been applied because its measure still needs clarification. "
        "These results do not automatically pass or fail a model-selection rule.", "",
        "## Cross-validation scores", "",
        "Values are means ± sample standard deviations across folds. The spread is descriptive, "
        "not a confidence interval. Lower false-positive rate and Brier score are better; the remaining metrics "
        "are interpreted alongside their error trade-offs. Threshold-based metrics use the provisional cutoff 0.5.", "",
        "| Metric | " + " | ".join(LABELS[name] for name in names) + " |",
        "| --- | " + " | ".join("---" for _ in names) + " |",
    ]
    for metric in METRICS:
        cells = [f"{indexed.loc[(name, metric), 'mean']:.4f} ± {indexed.loc[(name, metric), 'std']:.4f}" for name in names]
        lines.append(f"| {metric_labels[metric]} | " + " | ".join(cells) + " |")
    lines += [
        "", "## Errors at the starting threshold", "",
        "These counts pool held-out predictions, counting each training applicant once per model. "
        "A false flag concerns an applicant labelled non-defaulting within 24 months; "
        "that label does not establish repayment across the whole loan term.", "",
        "| Model | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in names:
        row = pooled[name]
        lines.append(f"| {LABELS[name]} | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} |")
    lines += [
        "", "## Interpretable candidates against the ensemble benchmarks", "",
        "Each difference is candidate minus the named benchmark on the same fold. A negative value means a lower "
        f"ranking score for the candidate. These are paired descriptive differences across the same {metadata['cv_folds']} folds, "
        "not confidence intervals or a significance test.", "",
        "| Benchmark | Candidate | ROC-AUC difference | Average-precision difference |",
        "| --- | --- | --- | --- |",
    ]
    # I compare candidates with each ensemble on the same validation fold.
    for benchmark in ["random_forest", "hist_gradient_boosting"]:
        for name in ["logistic_regression", "decision_tree"]:
            cells = []
            for metric in ["roc_auc", "average_precision"]:
                paired = folds.pivot(index="fold", columns="model", values=metric)
                differences = paired[name] - paired[benchmark]
                cells.append(f"{differences.mean():+.4f} ± {differences.std(ddof=1):.4f}")
            lines.append(f"| {LABELS[benchmark]} | {LABELS[name]} | " + " | ".join(cells) + " |")
    logistic = pooled["logistic_regression"]
    forest = pooled["random_forest"]
    boosting = pooled["hist_gradient_boosting"]
    logistic_ap = indexed.loc[("logistic_regression", "average_precision"), "mean"]
    tree_ap = indexed.loc[("decision_tree", "average_precision"), "mean"]
    forest_ap = indexed.loc[("random_forest", "average_precision"), "mean"]
    boosting_ap = indexed.loc[("hist_gradient_boosting", "average_precision"), "mean"]
    lines += [
        "", "## What I can conclude at this stage", "",
        f"Mean average precision is {logistic_ap:.4f} for logistic regression, {tree_ap:.4f} "
        f"for the shallow tree, {forest_ap:.4f} for random forest and {boosting_ap:.4f} for boosting. "
        f"At the provisional cutoff, random forest minus logistic regression gives "
        f"{forest['tp'] - logistic['tp']:+d} detected defaults and {forest['fp'] - logistic['fp']:+d} false default flags. "
        f"Boosting minus logistic regression gives {boosting['tp'] - logistic['tp']:+d} detected defaults "
        f"and {boosting['fp'] - logistic['fp']:+d} false default flags. "
        "I consider changes in detected defaults and false flags together.", "",
        "Logistic regression and the shallow tree are candidates under the intrinsic-interpretability constraint. "
        "Random forest and conventional histogram-based boosting are performance benchmarks. Their ranking scores alone "
        "do not make them eligible as the final model under that constraint.", "",
        "The comparison shows the starting performance and error trade-offs for these settings. "
        "It does not establish the best possible model in each family. The threshold is provisional. "
        "At this stage, I had not assessed fairness, calibration or applicant explanations. "
        "Brier score describes overall probability error; the calibration-bin CSV is also available for inspection.", "",
        f"The tree refitted on all training rows has depth {metadata['tree_depth']} and "
        f"{metadata['tree_leaves']} leaves. Its complete rules are in decision_tree_rules.txt. "
        "Those leaf probabilities describe the training rows in the refitted tree, not its validation performance. "
        "The saved tree is a comparison artifact, not a selected lending model.", "",
        "## My plan after this comparison", "",
        "- I planned to compare class weighting and a version without the two income ratios.",
        "- If I tune settings while estimating performance with outer folds, I will use inner cross-validation.",
        "- I planned to assess group errors and calibration, build individual explanations and applicant notices, and justify the threshold.",
        "- I will freeze the final choices before evaluating the reserved test split.", "",
        "**Update on 16 November:** I have since completed the [ratio comparison](../03_income_ratios/ratio_ablation.md), "
        "[class-weighting comparison](../04_class_weighting/class_weighting.md), [calibration and group-error review](../05_calibration_cutoffs/calibration_and_cutoffs.md) "
        "and local applicant explanations. The final model, cutoff, fairness response and reserved evaluation remain open.", "",
        "## Reproduce", "", "```bash", "OMP_NUM_THREADS=1 python -m src.studies.compare_models", "```", "",
        "The command saves fold scores, summaries, held-out predictions, calibration bins, metadata, "
        "the tree rules and a refitted tree pipeline. The original baseline files are kept separately.", "",
        "## Method references", "",
        "- [Decision trees, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/tree.html)",
        "- [Random forest classifier, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html)",
        "- [Histogram-based gradient boosting, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/ensemble.html#histogram-based-gradient-boosting)", "",
    ]
    (reports_dir / "model_comparison.md").write_text("\n".join(lines), encoding="utf-8")


def run_comparison(train_file, reports_dir, tree_model_path, n_splits=5):
    """I cross-validate all five models on the same folds and save the results and the tree's rules."""
    train_file, reports_dir, tree_model_path = map(Path, (train_file, reports_dir, tree_model_path))
    # I check the supplied and resolved paths before opening the CSV.
    if train_file.name.lower() == "test.csv" or train_file.resolve().name.lower() == "test.csv" or train_file.resolve() == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The final test split cannot be used for model comparison.")
    data = pd.read_csv(train_file)
    missing = sorted(set([ID_COL, TARGET, *PROTECTED]) - set(data.columns))
    if missing:
        raise ValueError(f"Missing label or audit columns: {', '.join(missing)}")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Training application IDs must be non-missing and unique.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Training labels must contain both 0 and 1, without missing values.")
    y = data[TARGET].astype(int)
    # I require both classes in each validation fold for the ranking metrics.
    if n_splits < 2 or y.value_counts().min() < n_splits:
        raise ValueError("Each class needs at least one applicant per validation fold.")
    X = select_model_inputs(data)
    # I build the splits once so every candidate is scored on the same held-out rows.
    splits = list(StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    candidates = make_candidates()
    # I keep identifiers and audit groups alongside the scores for later group comparisons.
    out_of_fold = data[[ID_COL, *PROTECTED, TARGET]].copy()
    out_of_fold["fold"] = 0
    rows, calibration_rows, pooled = [], [], {}
    for name, candidate in candidates.items():
        # A missing entry after the fold loop would indicate a row without a validation score.
        probabilities = np.full(len(data), np.nan)
        for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
            # I fit a fresh preprocessing pipeline and estimator on each fold's fit rows.
            fitted = _fit(clone(candidate), X.iloc[fit_rows], y.iloc[fit_rows])
            predictions = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            probabilities[validation_rows] = predictions
            out_of_fold.loc[validation_rows, "fold"] = fold
            # I read the imputation values from this fold so they can be checked alongside the scores.
            preprocessing = fitted.named_steps["preprocessing"]
            numeric = preprocessing.named_steps["columns"].named_transformers_["numeric"]
            rows.append({
                "model": name, "fold": fold, "fit_rows": len(fit_rows), "validation_rows": len(validation_rows),
                "threshold": THRESHOLD,
                "savings_median": preprocessing.named_steps["features"].savings_median_,
                "address_median": numeric.named_steps["imputer"].statistics_[NUMERIC_COLUMNS.index("years_at_current_address")],
                **evaluate_predictions(y.iloc[validation_rows], predictions),
            })
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Some applicants do not have a held-out fold prediction.")
        out_of_fold[f"{name}_probability"] = probabilities
        out_of_fold[f"{name}_prediction"] = (probabilities >= THRESHOLD).astype(int)
        pooled[name] = evaluate_predictions(y, probabilities)
        calibration_rows.extend(calibration_table(y, probabilities, name))
    folds = pd.DataFrame(rows)
    # I keep the spread across folds and the pooled metrics as separate summaries.
    summary = pd.DataFrame([
        {"model": name, "metric": metric, "mean": folds.loc[folds.model.eq(name), metric].mean(),
         "std": folds.loc[folds.model.eq(name), metric].std(ddof=1), "pooled_oof": pooled[name][metric]}
        for name in candidates for metric in METRICS
    ])
    # I refit the shallow tree on all training rows for the rule example and saved pipeline.
    tree_pipeline = _fit(clone(candidates["decision_tree"]), X, y)
    tree_preprocessing = tree_pipeline.named_steps["preprocessing"]
    tree_numeric = tree_preprocessing.named_steps["columns"].named_transformers_["numeric"]
    # I record the settings and input and source hashes to trace the results back to this run.
    metadata = {
        "training_file": train_file.name, "training_file_sha256": hashlib.sha256(train_file.read_bytes()).hexdigest(),
        "training_rows": len(data), "default_count": int(y.sum()), "default_rate": float(y.mean()),
        "test_set_used": False, "cv_folds": n_splits, "random_state": RANDOM_STATE,
        "primary_metric": "average_precision", "threshold": THRESHOLD,
        "threshold_status": "provisional; not selected as a lending policy",
        "tuning": "none; fixed initial configurations", "final_model_selected": False,
        "pr_auc_tolerance_status": "not applied; the earlier measure still needs clarification",
        "excluded_columns": [ID_COL, TARGET, *PROTECTED], "input_columns": INPUT_COLUMNS,
        "one_hot_reference_levels": {name: values[0] for name, values in CATEGORIES.items()},
        "feature_names": tree_pipeline.named_steps["preprocessing"].get_feature_names_out().tolist(),
        "model_parameters": {name: candidate.named_steps["model"].get_params() for name, candidate in candidates.items()},
        "numeric_scaling": {name: name in {"dummy", "logistic_regression"} for name in candidates},
        "tree_depth": int(tree_pipeline.named_steps["model"].get_depth()),
        "tree_leaves": int(tree_pipeline.named_steps["model"].get_n_leaves()),
        "tree_refit_imputation": {
            "account_holder_savings_median_gbp": tree_preprocessing.named_steps["features"].savings_median_,
            "address_history_median_years": float(tree_numeric.named_steps["imputer"].statistics_[NUMERIC_COLUMNS.index("years_at_current_address")]),
        },
        "package_versions": {name: version(name) for name in ["scikit-learn", "numpy", "pandas", "joblib"]},
        "source_sha256": {name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest()
                          for name in ["core/config.py", "core/preprocessing.py", "model/train_baseline.py", "studies/compare_models.py"]},
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    tree_model_path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(reports_dir / "comparison_cv_folds.csv", index=False, float_format="%.10f")
    summary.to_csv(reports_dir / "comparison_cv_summary.csv", index=False, float_format="%.10f")
    out_of_fold.to_csv(reports_dir / "comparison_oof_predictions.csv", index=False, float_format="%.10f")
    pd.DataFrame(calibration_rows).to_csv(reports_dir / "comparison_calibration.csv", index=False, float_format="%.10f")
    (reports_dir / "comparison_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    (reports_dir / "decision_tree_rules.txt").write_text(tree_rules_text(tree_pipeline))
    _write_comparison_report(reports_dir, summary, folds, pooled, metadata)
    joblib.dump(tree_pipeline, tree_model_path, compress=3)
    # I verify that the saved tree and preprocessing produce the same scores when reloaded.
    reloaded = joblib.load(tree_model_path)
    np.testing.assert_array_equal(tree_pipeline.predict_proba(X), reloaded.predict_proba(X))
    return summary


def main():
    """When I run this file from the terminal, I run the comparison and print the mean results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "02_model_comparison")
    parser.add_argument("--tree-model-path", type=Path, default=MODELS_DIR / "decision_tree_comparison.joblib")
    args = parser.parse_args()
    summary = run_comparison(args.train_file, args.reports_dir, args.tree_model_path)
    print(summary.pivot(index="model", columns="metric", values="mean").to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"\nResults: {args.reports_dir / 'model_comparison.md'}")
    print("The final test set was not loaded. No final model or lending threshold has been selected.")


if __name__ == "__main__":
    main()
