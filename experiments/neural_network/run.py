"""I compare a fixed small MLP with logistic and boosting development benchmarks.

Run with python -m experiments.neural_network.run. This command saves no fitted
model and changes no live application, explanation reference or lending policy.
"""

import argparse
import hashlib
import json
import warnings
from datetime import date
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from src.studies.compare_models import make_candidates
from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import INPUT_COLUMNS, build_model_pipeline, select_model_inputs
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget
from src.model.train_baseline import _fit, calibration_table
from src.studies.tune_logistic_policy import error_metrics, validate_training_path


EXPERIMENT_DIR = ROOT / "experiments" / "neural_network"
PROTOCOL_FILE = EXPERIMENT_DIR / "protocol.json"
MODEL_NAMES = ("logistic_regression", "hist_gradient_boosting", "mlp_seed_42", "mlp_seed_43", "mlp_seed_44")
MLP_SEEDS = (42, 43, 44)
CAPS = (0.05, 0.025)
CAP_LABELS = {0.05: "5pct", 0.025: "2_5pct"}
MLP_PARAMETERS = dict(hidden_layer_sizes=(8,), activation="tanh", solver="lbfgs", alpha=1.0,
                      max_iter=3000, max_fun=50000, tol=1e-5, early_stopping=False)
LABELS = {"logistic_regression": "Logistic", "hist_gradient_boosting": "Gradient boosting",
          "mlp_seed_42": "MLP seed 42", "mlp_seed_43": "MLP seed 43", "mlp_seed_44": "MLP seed 44"}
METRICS = ("tp", "fp", "fn", "tn", "precision", "recall", "false_positive_rate",
           "false_negative_rate", "average_precision", "roc_auc", "brier_score")


class ExperimentFitError(RuntimeError):
    """I stop the declared study and retain the exact failed fitting context."""

    def __init__(self, context, cause):
        """I keep the failed fit's details so the error says exactly where the experiment stopped."""
        self.context = context
        self.cause = cause
        self.completed_fit_diagnostics = []
        super().__init__(f"The experiment stopped during {context}: {type(cause).__name__}: {cause}")


def make_model(name):
    """This gives me a fresh fixed pipeline, without selecting settings from outcomes."""
    if name not in MODEL_NAMES:
        raise ValueError("Unknown neural-experiment model name.")
    if name in {"logistic_regression", "hist_gradient_boosting"}:
        return make_candidates()[name]
    seed = int(name.rsplit("_", 1)[1])
    return build_model_pipeline(MLPClassifier(**MLP_PARAMETERS, random_state=seed))


def _metrics(labels, scores, flags):
    """This gives me error counts and rates for one set of decisions, including the missed-default rate."""
    result = error_metrics(labels, scores, flags)
    defaults, non_defaults = result["tp"] + result["fn"], result["tn"] + result["fp"]
    result.update(applicants=defaults + non_defaults, defaults=defaults, non_defaults=non_defaults,
                  false_negative_rate=result["fn"] / defaults if defaults else None)
    return result


def _budget(non_defaults, cap):
    """This gives me the false-flag allowance for a number of non-defaulters, rounded down so it is never exceeded."""
    return non_defaults * (5 if cap == 0.05 else 25) // (100 if cap == 0.05 else 1000)


def _fit_context(model, outer_fold, level, fit_rows, inner_fold=None):
    """This gives me a record of which model, fold and level a fit belongs to, for error messages and diagnostics."""
    context = dict(model=model, seed=int(model.rsplit("_", 1)[1]) if model.startswith("mlp_") else None,
                   outer_fold=outer_fold, level=level, fit_rows=fit_rows)
    if inner_fold is not None:
        context["inner_fold"] = inner_fold
    return context


def _checked_fit(pipeline, X, y, context):
    """I fit a pipeline, stopping on non-convergence and saying which fit failed."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return _fit(pipeline, X, y)
    except Exception as exc:
        raise ExperimentFitError(context, exc) from exc


def _diagnostics(fitted, context):
    """This gives me iterations, loss and input count for one fitted model."""
    model = fitted.named_steps["model"]
    iterations = getattr(model, "n_iter_", None)
    if iterations is not None:
        iterations = int(np.asarray(iterations).max())
    result = dict(**context, iterations=iterations, transformed_inputs=int(model.n_features_in_),
                  loss=float(model.loss_) if hasattr(model, "loss_") else None,
                  parameter_count=None)
    if isinstance(model, MLPClassifier):
        result["parameter_count"] = int(sum(values.size for values in [*model.coefs_, *model.intercepts_]))
    return result


def choose_inner_cutoffs(X, y, outer_fold, inner_splits=3):
    """I fit five separate benchmarks and cutoffs using only outer training rows."""
    y = y.astype(int)
    splits = list(StratifiedKFold(inner_splits, shuffle=True,
                                 random_state=RANDOM_STATE + outer_fold).split(X, y))
    cutoffs, results, diagnostics = {}, [], []
    for name in MODEL_NAMES:
        scores = np.full(len(X), np.nan)
        for inner_fold, (fit_rows, validation_rows) in enumerate(splits, 1):
            context = _fit_context(name, outer_fold, "inner", len(fit_rows), inner_fold)
            try:
                fitted = _checked_fit(make_model(name), X.iloc[fit_rows], y.iloc[fit_rows], context)
            except ExperimentFitError as exc:
                exc.completed_fit_diagnostics = diagnostics
                raise
            diagnostics.append(_diagnostics(fitted, context))
            scores[validation_rows] = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
        if not np.isfinite(scores).all():
            raise RuntimeError("Every inner validation row needs a finite held-out probability.")
        cutoffs[name] = {}
        for cap in CAPS:
            budget = _budget(int(y.eq(0).sum()), cap)
            cutoff = cutoff_for_budget(scores, y.to_numpy(), budget)
            metrics = _metrics(y, scores, scores >= cutoff)
            if metrics["fp"] > budget:
                raise RuntimeError("An inner cutoff exceeded the declared false-flag allowance.")
            cutoffs[name][cap] = float(cutoff)
            results.append(dict(model=name, cap=cap, cap_label=CAP_LABELS[cap], outer_fold=outer_fold,
                                inner_rows=len(X), inner_splits=inner_splits, inner_seed=RANDOM_STATE + outer_fold,
                                inner_false_flag_cap=budget, cutoff=float(cutoff), **metrics))
    return dict(cutoffs=cutoffs, results=results, fit_diagnostics=diagnostics)


def _read_protocol(outer_splits, inner_splits, review_date):
    """I load the saved plan and stop if the code no longer matches it."""
    protocol = json.loads(PROTOCOL_FILE.read_text())
    declared_mlp = dict(protocol["mlp"])
    seeds = declared_mlp.pop("random_states")
    declared_mlp["hidden_layer_sizes"] = tuple(declared_mlp["hidden_layer_sizes"])
    if (protocol["models"] != list(MODEL_NAMES) or protocol["caps"] != list(CAPS)
            or declared_mlp != MLP_PARAMETERS or seeds != list(MLP_SEEDS)
            or protocol["outer_cv"]["random_state"] != RANDOM_STATE
            or protocol["inner_cv"]["random_state_rule"] != "42 + outer fold number"
            or protocol["hyperparameter_search"] or protocol["model_selection"]):
        raise ValueError("The implementation does not match the fixed neural-network protocol.")
    effective = json.loads(json.dumps(protocol))
    effective["date"] = review_date
    effective["outer_cv"]["n_splits"] = outer_splits
    effective["inner_cv"]["n_splits"] = inner_splits
    return effective


def _relative(path):
    """This gives me a path relative to the project folder where possible, for the saved provenance."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def _write_metadata(path, metadata):
    """I save the provenance as strict JSON."""
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _summaries(predictions, folds):
    """This gives me pooled results for each model and allowance, with paired fold differences from logistic
    regression."""
    rows = []
    for cap in CAPS:
        cap_label = CAP_LABELS[cap]
        baseline_folds = folds.loc[folds.model.eq("logistic_regression") & folds.cap.eq(cap)].set_index("fold")
        baseline = _metrics(predictions[TARGET], predictions["logistic_regression_probability"],
                            predictions[f"logistic_regression_{cap_label}_prediction"])
        for name in MODEL_NAMES:
            pooled = _metrics(predictions[TARGET], predictions[f"{name}_probability"],
                              predictions[f"{name}_{cap_label}_prediction"])
            row = dict(model=name, cap=cap, cap_label=cap_label, **pooled,
                       fp_difference_from_logistic=pooled["fp"] - baseline["fp"],
                       tp_difference_from_logistic=pooled["tp"] - baseline["tp"])
            paired = folds.loc[folds.model.eq(name) & folds.cap.eq(cap)].set_index("fold")
            for metric in METRICS:
                difference = paired[metric] - baseline_folds[metric]
                row[f"{metric}_fold_mean"] = float(paired[metric].mean())
                row[f"{metric}_fold_std"] = float(paired[metric].std(ddof=1))
                row[f"{metric}_paired_mean_difference"] = float(difference.mean())
                row[f"{metric}_paired_std_difference"] = float(difference.std(ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _seed_summary(summary):
    """This gives me the mean and range of each result across the three network seeds."""
    rows = []
    for cap in CAPS:
        seeds = summary.loc[summary.cap.eq(cap) & summary.model.str.startswith("mlp_seed_")]
        if len(seeds) != len(MLP_SEEDS) or seeds.applicants.nunique() != 1:
            raise RuntimeError("Seed summaries require three separate scores for the same applicant sample.")
        for metric in METRICS:
            values = seeds[metric]
            rows.append(dict(cap=cap, cap_label=CAP_LABELS[cap], metric=metric, seeds=len(seeds),
                             applicants_per_seed=int(seeds.applicants.iloc[0]),
                             mean=float(values.mean()), sample_std=float(values.std(ddof=1)),
                             minimum=float(values.min()), maximum=float(values.max())))
    return pd.DataFrame(rows)


def _plot_tradeoff(path, summary, applicants):
    """I plot false flags against caught defaults for every model at both allowances."""
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    colours = ["#176491", "#b04c31", "#36805b", "#8257a6", "#a17a1c"]
    markers = ["o", "s", "^", "D", "v"]
    offsets = [(-118, 34), (10, 30), (-125, -42), (12, -48), (-12, 62)]
    for axis, cap in zip(axes, CAPS):
        panel = summary.loc[summary.cap.eq(cap)].set_index("model")
        for name, colour, marker, offset in zip(MODEL_NAMES, colours, markers, offsets):
            row = panel.loc[name]
            axis.scatter(row.fp, row.tp, color=colour, marker=marker, s=65, zorder=4,
                         edgecolor="white", linewidth=0.7)
            axis.annotate(f"{LABELS[name]}\nFP {int(row.fp)}; detected {int(row.tp)}",
                          (row.fp, row.tp), xytext=offset, textcoords="offset points", fontsize=8.6, color=colour,
                          bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.95),
                          arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.9))
        x_pad = max(30, float(panel.fp.max() - panel.fp.min()) * 0.65)
        y_pad = max(65, float(panel.tp.max() - panel.tp.min()) * 0.6)
        axis.set_xlim(max(0, panel.fp.min() - x_pad), panel.fp.max() + x_pad)
        axis.set_ylim(max(0, panel.tp.min() - y_pad), panel.tp.max() + y_pad)
        axis.set_title(f"{'Primary' if cap == CAPS[0] else 'Secondary'}: {cap:.1%} inner FPR allowance", fontsize=12)
        axis.set_xlabel("False flags among observed non-defaults")
        axis.set_ylabel("Detected observed defaults")
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Separate neural-network benchmark: outer development results", fontsize=15)
    figure.text(0.5, 0.035,
                f"Each series uses the same {applicants:,} applicants; the three seeds do not triple the sample. No ensemble or best-seed selection.\n"
                "Inner cutoffs transfer unchanged; allowances are not guaranteed outer error rates. Axes focus on observed counts.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.10, 1, 0.94), w_pad=3)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def _write_report(path, metadata, summary, seeds):
    """I write the neural-network benchmark report."""
    lines = ["# Separate neural-network benchmark", "", f"Study date: {metadata['review_date']}", "",
             "I tested a small neural network as a separate offline benchmark, alongside the original logistic regression and histogram gradient boosting. I kept the live app, saved model, provisional cutoff and SHAP reference unchanged. I did not load the reserved test split.", "",
             "## Fixed plan and model", "",
             "The neural network has one hidden layer with eight tanh units and a binary output. With 47 transformed inputs it has 393 learned weights and biases. I used L-BFGS, alpha=1, max_iter=3000, max_fun=50000, tol=0.00001 and no early stopping. This is a deliberately small fixed architecture, not a claim that it is optimal. I ran the prespecified training seeds 42, 43 and 44 separately, without selecting the best seed or averaging them into an ensemble.", "",
             "I used the established preprocessing: validated raw inputs, account-holder savings imputation, address imputation, both income ratios and one-hot categories. Numeric inputs were scaled for logistic regression and the neural networks. Boosting kept the existing unscaled configuration. IDs, labels and the five audit attributes were excluded from prediction inputs. Every learned transformation was fitted within the relevant fitting fold.", "",
             "## Nested development assessment", "",
             f"I used {metadata['outer_splits']} shuffled stratified outer folds with seed 42. Within each outer training set, I used {metadata['inner_splits']} stratified inner folds with seed 42 plus the outer fold number. All five model series used the same partitions. For each model and seed, pooled inner held-out scores determined separate cutoffs for primary 5% and secondary 2.5% false-positive allowances among observed non-defaults. Count budgets were rounded down and ties stayed together.", "",
             "I refitted each model once on the outer training rows, then applied both inner-selected cutoffs unchanged to its outer validation scores. I did not retune using outer labels. Each seed therefore has one outer held-out probability per applicant. The seed runs share the same applicants; they are not three independent datasets. The experiment performs no architecture search, model selection, full-development refit or saved replacement model.", "",
             "## Outer held-out results", "",
             "The pooled counts combine fold-specific inner-selected cutoffs. They do not correspond to one final app cutoff. Inner allowances can be exceeded on outer rows or future applicants.", "",
             "| Inner allowance | Model series | False flags | Detected defaults | Missed defaults | Precision | Recall | FPR | Average precision | Brier |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.model]} | {row.fp} | {row.tp} | {row.fn} | {row.precision:.2%} | {row.recall:.2%} | {row.false_positive_rate:.2%} | {row.average_precision:.4f} | {row.brier_score:.4f} |")
    lines += ["", "![Outer error counts for all three MLP seeds and both comparators](tradeoff.png)", "",
              "## Paired outer-fold changes against logistic regression", "",
              "Each difference is the named series minus logistic regression on the same fold. The sample standard deviations describe spread across the folds, not confidence intervals or significance tests.", "",
              "| Inner allowance | Model series | Pooled FP change | Pooled detected-default change | Mean fold FPR difference, pp | Mean fold recall difference, pp | Mean fold AP difference |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.loc[~summary.model.eq("logistic_regression")].itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.model]} | {row.fp_difference_from_logistic:+d} | {row.tp_difference_from_logistic:+d} | {100 * row.false_positive_rate_paired_mean_difference:+.3f} ± {100 * row.false_positive_rate_paired_std_difference:.3f} | {100 * row.recall_paired_mean_difference:+.3f} ± {100 * row.recall_paired_std_difference:.3f} | {row.average_precision_paired_mean_difference:+.4f} ± {row.average_precision_paired_std_difference:.4f} |")
    lines += ["", "## Variation between the three neural-network seeds", "",
              "I report all three seeds. Their mean, sample standard deviation and range describe a limited training-seed sensitivity check on the same applicants. They do not quantify independent applicant sampling uncertainty. I have not pooled the three confusion matrices into a larger dataset.", "",
              "| Inner allowance | Metric | Mean across seeds | Sample standard deviation | Range |",
              "| --- | --- | ---: | ---: | --- |"]
    for row in seeds.loc[seeds.metric.isin(["fp", "tp", "recall", "false_positive_rate", "average_precision", "brier_score"])].itertuples(index=False):
        percentage = row.metric in {"recall", "false_positive_rate"}
        def formatted(value):
            """I format one value for the report table, as a percentage or to four places."""
            return f"{value:.2%}" if percentage else f"{value:.4f}"
        lines.append(f"| {row.cap:.1%} | {row.metric} | {formatted(row.mean)} | {formatted(row.sample_std)} | {formatted(row.minimum)} to {formatted(row.maximum)} |")
    lines += ["", "## Limits and implications for the project", "",
              "These are further development findings. Earlier exploration used this same development sample. The two false-positive allowances are discussion targets, not agreed business costs, tutor requirements or guaranteed error rates. Multiple model and seed comparisons limit claims based on small numerical differences. I consider fewer false flags, detected defaults, calibration and group errors together rather than treating accuracy or the lowest false-flag count as the only objective.", "",
              "The group table covers all five audit attributes using fixed age bands: under 25, 25–34, 35–44, 45–54, 55–64 and 65 and over. Missing audit values have a separate group. Some groups are small; descriptive differences do not establish causal fairness or regulatory compliance. Calibration bins assess the outer probability estimates. I did not fit a probability calibrator.", "",
              "A conventional neural network remains a benchmark under my chosen intrinsic-interpretability constraint. This is a design choice, not a claim that the assignment bans neural networks. The current app's exact coefficient calculation and linear SHAP helper are specific to logistic regression. Using a neural network live would need a separately justified model choice, a compatible SHAP method, new explanation references, applicant reasons and app tests. This experiment does not make those changes.", "",
              "I have not selected a winning training seed or automatically replaced the live model. I still need to justify the final model and acceptable error balance before freezing a common cutoff and evaluating the reserved test split. Convergence warnings stop the experiment as incomplete and record the failed fitting context; they are not silently ignored or followed by altered settings.", "",
              "## Saved evidence", "",
              "[Protocol](../protocol.json) · [Provenance](metadata.json) · [Outer probabilities and flags](oof_predictions.csv) · [Outer fold metrics](cv_folds.csv) · [Inner cutoffs](inner_results.csv) · [Pooled and paired summaries](summary.csv) · [Seed variation](seed_summary.csv) · [Group errors](group_errors.csv) · [Calibration bins](calibration.csv) · [Fit diagnostics](fit_diagnostics.csv)", "",
              "```bash", "python -m experiments.neural_network.run --review-date 2026-11-20", "```", ""]
    path.write_text("\n".join(lines))


def run_experiment(train_file=PROCESSED_DIR / "train.csv", output_dir=EXPERIMENT_DIR / "results",
                   outer_splits=5, inner_splits=3, review_date="2026-11-20"):
    """I run the nested benchmark of the network and its comparators, then save every result."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("Both validation levels require at least two folds.")
    protocol = _read_protocol(outer_splits, inner_splits, review_date)
    data = pd.read_csv(train_file)
    if not {ID_COL, TARGET, *PROTECTED}.issubset(data.columns):
        raise ValueError("The development split needs identity, target and all audit columns.")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Development identities must be unique and non-missing.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Development labels must contain both 0 and 1 without missing values.")
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    if y.value_counts().min() < outer_splits:
        raise ValueError("Each class needs enough rows for outer validation.")
    splits = list(StratifiedKFold(outer_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    if any(y.iloc[fit_rows].value_counts().min() < inner_splits for fit_rows, _ in splits):
        raise ValueError("Each outer training class needs enough rows for inner validation.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    sources = ["experiments/__init__.py", "experiments/neural_network/__init__.py", "experiments/neural_network/run.py",
               "src/core/config.py", "src/core/preprocessing.py", "src/model/train_baseline.py", "src/studies/compare_models.py",
               "src/studies/review_validation.py", "src/studies/review_threshold_options.py", "src/studies/tune_logistic_policy.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_reference_file=_relative(PROTOCOL_FILE),
                    protocol_reference_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    protocol_sha256=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                    training_file=_relative(train_file), training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_rows=len(data), default_count=int(y.sum()), applicants_per_seed=len(data),
                    outer_splits=outer_splits, inner_splits=inner_splits, completed_outer_folds=0,
                    model_names=list(MODEL_NAMES), input_columns=INPUT_COLUMNS, protected_excluded=PROTECTED,
                    final_test_used=False, live_app_changed=False, model_saved=False,
                    selected_model=None, selected_seed=None, ensemble_created=False,
                    model_parameters={name: make_model(name).named_steps["model"].get_params() for name in MODEL_NAMES},
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "matplotlib"]})
    _write_metadata(metadata_path, metadata)
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    for name in MODEL_NAMES:
        predictions[f"{name}_probability"] = np.nan
        for cap in CAPS:
            prefix = f"{name}_{CAP_LABELS[cap]}"
            predictions[f"{prefix}_cutoff"] = np.nan
            predictions[f"{prefix}_prediction"] = -1
    fold_rows, inner_rows, fit_rows_diagnostics, features = [], [], [], {}
    try:
        for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
            print(f"Neural experiment outer fold {fold}/{outer_splits}: fitting five inner model series", flush=True)
            inner = choose_inner_cutoffs(X.iloc[fit_rows], y.iloc[fit_rows], fold, inner_splits)
            inner_rows.extend(inner["results"])
            fit_rows_diagnostics.extend(inner["fit_diagnostics"])
            predictions.loc[validation_rows, "fold"] = fold
            for name in MODEL_NAMES:
                print(f"Outer fold {fold}: refitting {name} on outer training rows", flush=True)
                context = _fit_context(name, fold, "outer", len(fit_rows))
                fitted = _checked_fit(make_model(name), X.iloc[fit_rows], y.iloc[fit_rows], context)
                fit_rows_diagnostics.append(_diagnostics(fitted, context))
                scores = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
                predictions.loc[validation_rows, f"{name}_probability"] = scores
                features[name] = fitted.named_steps["preprocessing"].get_feature_names_out().tolist()
                for cap in CAPS:
                    cutoff = inner["cutoffs"][name][cap]
                    flags = (scores >= cutoff).astype(int)
                    prefix = f"{name}_{CAP_LABELS[cap]}"
                    predictions.loc[validation_rows, f"{prefix}_cutoff"] = cutoff
                    predictions.loc[validation_rows, f"{prefix}_prediction"] = flags
                    fold_rows.append(dict(model=name, cap=cap, cap_label=CAP_LABELS[cap], fold=fold,
                                          fit_rows=len(fit_rows), validation_rows=len(validation_rows),
                                          cutoff=cutoff, **_metrics(y.iloc[validation_rows], scores, flags)))
            metadata["completed_outer_folds"] = fold
            _write_metadata(metadata_path, metadata)
            print(f"Neural experiment outer fold {fold}: all series assessed with unchanged inner cutoffs", flush=True)
    except ExperimentFitError as exc:
        fit_rows_diagnostics.extend(exc.completed_fit_diagnostics)
        metadata.update(status="incomplete", failed_fit_context=exc.context,
                        failure=dict(type=type(exc.cause).__name__, message=str(exc.cause)),
                        completed_fit_count=len(fit_rows_diagnostics),
                        completed_fit_diagnostics=fit_rows_diagnostics, output_sha256={})
        _write_metadata(metadata_path, metadata)
        (output_dir / "report.md").write_text(
            "# Neural-network experiment incomplete\n\n"
            "The fixed experiment stopped during fitting. I have not reported partial scores as a completed comparison or changed the declared settings. "
            "The metadata records the failed model, fold, fitting level and exception. Any CSVs from an earlier run do not constitute results of this incomplete run.\n"
        )
        raise
    folds, inner_results = pd.DataFrame(fold_rows), pd.DataFrame(inner_rows)
    calibration, group_rows = [], []
    for name in MODEL_NAMES:
        scores = predictions[f"{name}_probability"]
        if not np.isfinite(scores).all() or predictions.fold.eq(0).any():
            raise RuntimeError("Every applicant needs one outer held-out score per model series.")
        calibration.extend(calibration_table(y, scores, name))
        for cap in CAPS:
            prefix = f"{name}_{CAP_LABELS[cap]}"
            if not predictions[f"{prefix}_prediction"].isin([0, 1]).all():
                raise RuntimeError("Every applicant needs a flag for each model series and allowance.")
            for attribute in PROTECTED:
                groups = audit_groups(predictions, attribute)
                for group_name in sorted(groups.unique(), key=str):
                    group = predictions.loc[groups.eq(group_name)]
                    group_rows.append(dict(model=name, cap=cap, cap_label=CAP_LABELS[cap],
                                           audit_attribute=attribute, group=str(group_name),
                                           **_metrics(group[TARGET], group[f"{name}_probability"], group[f"{prefix}_prediction"])))
    summary = _summaries(predictions, folds)
    seed_summary = _seed_summary(summary)
    frames = {"oof_predictions.csv": predictions, "cv_folds.csv": folds, "inner_results.csv": inner_results,
              "group_errors.csv": pd.DataFrame(group_rows), "calibration.csv": pd.DataFrame(calibration),
              "summary.csv": summary, "seed_summary.csv": seed_summary,
              "fit_diagnostics.csv": pd.DataFrame(fit_rows_diagnostics)}
    for filename, frame in frames.items():
        frame.to_csv(output_dir / filename, index=False, float_format="%.17g")
    _plot_tradeoff(output_dir / "tradeoff.png", summary, len(data))
    metadata.update(status="complete", inner_fit_count=len(MODEL_NAMES) * inner_splits * outer_splits,
                    outer_fit_count=len(MODEL_NAMES) * outer_splits,
                    completed_fit_count=len(fit_rows_diagnostics), transformed_feature_names=features,
                    transformed_feature_counts={name: len(names) for name, names in features.items()},
                    pooled_outer_results=[{key: row[key] for key in ["model", "cap", "cap_label", *METRICS]}
                                          for row in summary.to_dict(orient="records")],
                    output_sha256={filename: hashlib.sha256((output_dir / filename).read_bytes()).hexdigest() for filename in frames})
    _write_report(output_dir / "report.md", metadata, summary, seed_summary)
    for filename in ["report.md", "tradeoff.png"]:
        metadata["output_sha256"][filename] = hashlib.sha256((output_dir / filename).read_bytes()).hexdigest()
    _write_metadata(metadata_path, metadata)
    return dict(metadata=metadata, predictions=predictions, folds=folds, inner_results=inner_results,
                summary=summary, groups=frames["group_errors.csv"], calibration=frames["calibration.csv"],
                seed_summary=seed_summary)


def main():
    """When I run this file from the terminal, I run the benchmark and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENT_DIR / "results")
    parser.add_argument("--review-date", default="2026-11-20")
    args = parser.parse_args()
    result = run_experiment(args.train_file, args.output_dir, review_date=args.review_date)
    print(json.dumps(result["metadata"]["pooled_outer_results"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
