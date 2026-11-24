"""I compare four prespecified savings treatments using nested development folds.

The study changes neither the saved live model nor its cutoff or explanations.
Run from the project root with python -m src.studies.compare_savings_features.
"""

import argparse
import hashlib
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import (
    ApplicationFeatures, INPUT_COLUMNS, _validate_inputs, build_model_pipeline, select_model_inputs,
)
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget
from src.model.train_baseline import _fit, calibration_table
from src.studies.tune_logistic_policy import error_metrics, validate_training_path


VARIANTS = ("baseline", "log_savings", "missing_flags", "log_savings_and_missing_flags")
CAPS = (0.05, 0.025)
CAP_LABELS = {0.05: "5pct", 0.025: "2_5pct"}
LOG_SAVINGS = "log1p_savings_balance_gbp"
FLAG_COLUMNS = ("savings_balance_missing", "address_tenure_missing")
PROTOCOL_FILE = ROOT / "reports" / "09_savings_features" / "savings_study_protocol.json"
LABELS = {"baseline": "Baseline", "log_savings": "Log savings",
          "missing_flags": "Missingness flags", "log_savings_and_missing_flags": "Log savings and flags"}


class SavingsFeatures(ApplicationFeatures):
    """I keep original imputation rules and derive the declared savings features."""

    def __init__(self, log_savings=False, missing_flags=False):
        """I choose whether to add log savings, missing-value flags, or both."""
        self.log_savings = log_savings
        self.missing_flags = missing_flags

    def transform(self, X):
        # Validation preserves missing values and checks genuine structural zeros.
        """I apply the shared preparation, then add the chosen savings features."""
        raw = _validate_inputs(X)
        frame = super().transform(X)
        if self.missing_flags:
            frame[FLAG_COLUMNS[0]] = raw["savings_balance_gbp"].isna().astype(int)
            frame[FLAG_COLUMNS[1]] = raw["years_at_current_address"].isna().astype(int)
        if self.log_savings:
            # Account-holder median imputation has already taken place in GBP.
            frame[LOG_SAVINGS] = np.log1p(frame["savings_balance_gbp"])
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me the shared column names plus any added savings features."""
        names = list(super().get_feature_names_out(input_features))
        if self.missing_flags:
            names.extend(FLAG_COLUMNS)
        if self.log_savings:
            names.append(LOG_SAVINGS)
        return np.asarray(names, dtype=object)


def make_variant(name):
    """This gives me an independent pipeline; the raw application inputs stay the same."""
    if name not in VARIANTS:
        raise ValueError("Unknown savings feature variant.")
    log_savings = name in {"log_savings", "log_savings_and_missing_flags"}
    missing_flags = name in {"missing_flags", "log_savings_and_missing_flags"}
    pipeline = build_model_pipeline().set_params(
        preprocessing__features=SavingsFeatures(log_savings, missing_flags),
        model__C=1.0, model__class_weight=None,
    )
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    changed = []
    for group, transformer, selected in columns.transformers:
        selected = list(selected)
        if group == "numeric" and log_savings:
            selected = [LOG_SAVINGS if column == "savings_balance_gbp" else column for column in selected]
        if group == "binary" and missing_flags:
            selected.extend(FLAG_COLUMNS)
        changed.append((group, transformer, selected))
    columns.transformers = changed
    return pipeline


def _metrics(labels, scores, flags):
    """This gives me error counts and rates for one set of decisions, including the missed-default rate."""
    result = error_metrics(labels, scores, flags)
    defaults, non_defaults = result["tp"] + result["fn"], result["tn"] + result["fp"]
    result.update(applicants=defaults + non_defaults, defaults=defaults, non_defaults=non_defaults,
                  false_negative_rate=result["fn"] / defaults if defaults else None)
    return result


def _budget(non_defaults, cap):
    # Integer arithmetic keeps the two declared allowances rounded down.
    """This gives me the false-flag allowance for a number of non-defaulters, rounded down so it is never exceeded."""
    return non_defaults * (5 if cap == 0.05 else 25) // (100 if cap == 0.05 else 1000)


def choose_inner_cutoffs(X, y, outer_fold, inner_splits=3):
    """I use only outer training rows to fit all four variants' two cutoffs."""
    y = y.astype(int)
    splits = list(StratifiedKFold(inner_splits, shuffle=True,
                                 random_state=RANDOM_STATE + outer_fold).split(X, y))
    cutoffs, results = {}, []
    for variant in VARIANTS:
        scores = np.full(len(X), np.nan)
        for fit_rows, validation_rows in splits:
            fitted = _fit(make_variant(variant), X.iloc[fit_rows], y.iloc[fit_rows])
            scores[validation_rows] = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
        if not np.isfinite(scores).all():
            raise RuntimeError("Each inner validation row needs a finite held-out probability.")
        cutoffs[variant] = {}
        for cap in CAPS:
            budget = _budget(int(y.eq(0).sum()), cap)
            cutoff = cutoff_for_budget(scores, y.to_numpy(), budget)
            metrics = _metrics(y, scores, scores >= cutoff)
            if metrics["fp"] > budget:
                raise RuntimeError("An inner cutoff exceeded the declared false-flag allowance.")
            cutoffs[variant][cap] = float(cutoff)
            results.append(dict(variant=variant, cap=cap, cap_label=CAP_LABELS[cap], outer_fold=outer_fold,
                                inner_rows=len(X), inner_splits=inner_splits, inner_seed=RANDOM_STATE + outer_fold,
                                inner_false_flag_cap=budget, cutoff=float(cutoff), **metrics))
    return {"cutoffs": cutoffs, "results": results}


def _read_protocol(outer_splits, inner_splits, review_date):
    """I load the saved plan and stop if the code no longer matches it."""
    protocol = json.loads(PROTOCOL_FILE.read_text())
    if (protocol["variants"] != list(VARIANTS) or protocol["logistic_C"] != 1.0
            or protocol["class_weight"] is not None or protocol["primary_fpr_cap"] != CAPS[0]
            or protocol["secondary_fpr_cap"] != CAPS[1]
            or protocol["outer_cv"]["random_state"] != RANDOM_STATE
            or protocol["inner_cv"]["random_state_rule"] != "42 + outer fold number"):
        raise ValueError("The implementation does not match the prespecified savings protocol.")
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
    """This gives me pooled results for each variant and allowance, with paired fold differences from the baseline."""
    rows = []
    metrics = ["fp", "tp", "fn", "precision", "recall", "false_positive_rate",
               "average_precision", "roc_auc", "brier_score"]
    for cap in CAPS:
        cap_label = CAP_LABELS[cap]
        baseline_folds = folds.loc[folds.variant.eq("baseline") & folds.cap.eq(cap)].set_index("fold")
        baseline_pooled = _metrics(predictions[TARGET], predictions["baseline_probability"],
                                   predictions[f"baseline_{cap_label}_prediction"])
        for variant in VARIANTS:
            pooled = _metrics(predictions[TARGET], predictions[f"{variant}_probability"],
                              predictions[f"{variant}_{cap_label}_prediction"])
            row = dict(variant=variant, cap=cap, cap_label=cap_label, **pooled,
                       fp_difference_from_baseline=pooled["fp"] - baseline_pooled["fp"],
                       tp_difference_from_baseline=pooled["tp"] - baseline_pooled["tp"])
            paired = folds.loc[folds.variant.eq(variant) & folds.cap.eq(cap)].set_index("fold")
            for metric in metrics:
                difference = paired[metric] - baseline_folds[metric]
                row[f"{metric}_fold_mean"] = float(paired[metric].mean())
                row[f"{metric}_fold_std"] = float(paired[metric].std(ddof=1))
                row[f"{metric}_paired_mean_difference"] = float(difference.mean())
                row[f"{metric}_paired_std_difference"] = float(difference.std(ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _plot_tradeoff(path, summary):
    """I plot observed outer error counts without implying that the caps held."""
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    colours = ["#176491", "#b04c31", "#36805b", "#8257a6"]
    markers = ["o", "s", "^", "D"]
    offsets = [(10, 23), (-118, 35), (12, -35), (-133, -47)]
    for axis, cap in zip(axes, CAPS):
        panel = summary.loc[summary.cap.eq(cap)].set_index("variant")
        for variant, colour, marker, offset in zip(VARIANTS, colours, markers, offsets):
            row = panel.loc[variant]
            axis.scatter(row.fp, row.tp, color=colour, marker=marker, s=60, zorder=4,
                         edgecolor="white", linewidth=0.7)
            axis.annotate(f"{LABELS[variant]}\nFP {int(row.fp)}; detected {int(row.tp)}",
                          (row.fp, row.tp), xytext=offset, textcoords="offset points",
                          fontsize=8.8, color=colour,
                          bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.93),
                          arrowprops=dict(arrowstyle="-", color=colour, linewidth=0.9))
        x_pad = max(25, float(panel.fp.max() - panel.fp.min()) * 0.6)
        y_pad = max(55, float(panel.tp.max() - panel.tp.min()) * 0.6)
        axis.set_xlim(max(0, panel.fp.min() - x_pad), panel.fp.max() + x_pad)
        axis.set_ylim(max(0, panel.tp.min() - y_pad), panel.tp.max() + y_pad)
        axis.set_title(f"{'Primary' if cap == CAPS[0] else 'Secondary'}: {cap:.1%} inner FPR cap", fontsize=12)
        axis.set_xlabel("False flags among observed non-defaults")
        axis.set_ylabel("Detected observed defaults")
        axis.grid(alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("Outer development assessment; inner-selected cutoffs", fontsize=15)
    figure.text(0.5, 0.035,
                "Counts pool 4,800 outer held-out predictions. Inner allowances are targets, not guaranteed outer error rates.\n"
                "Axes focus on the observed counts. Lower false flags and higher default detection are preferable together.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.10, 1, 0.94), w_pad=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def _write_report(path, metadata, summary):
    """I write the savings comparison report from the summary."""
    lines = ["# Savings features and false-flag comparison", "", f"Study date: {metadata['review_date']}", "",
             "I tested four savings treatments to see whether changes to the representation of savings or missing values could improve the error trade-off. I kept the current app, saved model, SHAP reference and provisional cutoff unchanged. I did not use the reserved test split.", "",
             "## The four variants", "",
             "- Baseline: the established raw savings term and existing imputation rules.",
             "- Log savings: replace the raw numeric savings term with log1p(savings) after account-holder median imputation in original GBP units.",
             "- Missingness flags: retain the baseline features and add separate 0/1 flags for missing savings and missing address tenure, captured before imputation.",
             "- Log savings and flags: combine those two changes.", "",
             "The log transform tests a diminishing relationship between savings and log-odds, rather than assuming that each extra pound has the same effect. Logistic regression does not require normally distributed inputs. The flags let the model distinguish an imputed value from a genuinely recorded value near the median. A recorded zero remains zero and is not marked missing. I retained the savings-account input, both income ratios and all other established prediction inputs. The raw application form still has the same 20 inputs. IDs, labels and all five audit attributes remain outside the model. Logistic C stayed at 1 and class weighting stayed off.", "",
             "## Validation", "",
             f"I used {metadata['outer_splits']} shuffled stratified outer folds with seed 42 and {metadata['inner_splits']} inner folds with seed 42 plus the outer fold number. Each inner fit learned its own savings median, address median and scaling. For each variant, I used pooled inner held-out scores to choose two cutoffs: a primary 5% false-positive allowance and a secondary 2.5% allowance among inner non-defaults. Counts were rounded down and tied scores stayed together.", "",
             "I refitted each variant once on the outer training rows, then applied both inner-selected cutoffs unchanged to its outer validation scores. I did not retune using outer labels or select a winning variant inside this study. Each applicant has one outer held-out probability per variant. Both cutoff scenarios reuse those same scores. There is no full-development refit or saved replacement model.", "",
             "## Outer held-out results", "",
             "These pooled counts combine fold-specific cutoffs chosen inside the inner studies. They do not describe a single final cutoff for the live app. A lower inner allowance is not a guarantee of the same FPR on outer rows or future applicants.", "",
             "| Inner allowance | Variant | False flags | Detected defaults | Missed defaults | Precision | Recall | FPR | Brier |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.variant]} | {row.fp} | {row.tp} | {row.fn} | {row.precision:.2%} | {row.recall:.2%} | {row.false_positive_rate:.2%} | {row.brier_score:.4f} |")
    lines += ["", "![Outer development counts at the two inner false-positive allowances](figures/savings_tradeoff.png)", "",
              "## Changes against the baseline on the same outer folds", "",
              "Each difference is variant minus baseline within the same outer fold. The sample standard deviations describe the spread across the folds; they are not confidence intervals or significance tests. Counts pooled across all folds are shown separately from mean fold differences.", "",
              "| Inner allowance | Variant | Pooled FP change | Pooled detected-default change | Mean fold FPR difference, pp | Mean fold recall difference, pp | Mean fold average-precision difference |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.loc[~summary.variant.eq("baseline")].itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.variant]} | {row.fp_difference_from_baseline:+d} | {row.tp_difference_from_baseline:+d} | {100 * row.false_positive_rate_paired_mean_difference:+.3f} ± {100 * row.false_positive_rate_paired_std_difference:.3f} | {100 * row.recall_paired_mean_difference:+.3f} ± {100 * row.recall_paired_std_difference:.3f} | {row.average_precision_paired_mean_difference:+.4f} ± {row.average_precision_paired_std_difference:.4f} |")
    lines += ["", "## Interpretation and limits", ""]
    primary = summary.loc[summary.cap.eq(CAPS[0])]
    for row in primary.loc[~primary.variant.eq("baseline")].itertuples(index=False):
        lines.append(f"At the primary allowance, {LABELS[row.variant].lower()} changed the false-flag count by {row.fp_difference_from_baseline:+d} and the detected-default count by {row.tp_difference_from_baseline:+d} compared with the baseline strategy. I consider both errors together.")
        lines.append("")
    lines += ["I have not automatically applied a numerical winner to the app. The primary and secondary allowances are exploratory discussion targets, not tutor requirements, agreed business costs or guaranteed rates. Prior development exploration informed these four candidates. The outer results are further development evidence from the same sample, rather than a pristine final test. Comparing several variants and two allowances also limits claims from small differences.", "",
              "The group table covers all five audit attributes. Age uses fixed bands: under 25, 25–34, 35–44, 45–54, 55–64 and 65 and over. Missing audit values have a separate group. A missingness flag may reflect a data-collection process that changes over time or acts as a proxy for an audit attribute. Some groups are small; descriptive differences do not establish causal fairness or legal compliance. I have not added confidence intervals or adjusted for multiple comparisons in these secondary group tables.", "",
              "Calibration bins, average precision and Brier scores describe the outer probabilities. I have not fitted a probability calibrator. Fewer false flags alone do not establish a better model if more defaults are missed. Human review remains a proposal without measured reviewer outcomes.", "",
              "I still need to justify the final model, acceptable error balance and common app cutoff before the reserved test evaluation. A future replacement would need its own matching SHAP reference, explanation grouping, applicant reasons and policy checks. This study leaves those artifacts unchanged.", "",
              "## Saved evidence", "",
              "[Protocol](savings_study_protocol.json) · [Provenance](savings_metadata.json) · [Outer predictions](savings_oof_predictions.csv) · [Outer fold results](savings_cv_folds.csv) · [Inner cutoff results](savings_inner_results.csv) · [Pooled and paired summaries](savings_summary.csv) · [Group errors](savings_group_errors.csv) · [Calibration bins](savings_calibration.csv)", "",
              "```bash", "python -m src.studies.compare_savings_features --review-date 2026-11-20", "```", ""]
    path.write_text("\n".join(lines))


def run_comparison(train_file=PROCESSED_DIR / "train.csv", reports_dir=ROOT / "reports" / "09_savings_features",
                   outer_splits=5, inner_splits=3, review_date="2026-11-20"):
    """I run the nested comparison of the four savings treatments and save every result and the report."""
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
        raise ValueError("Each class needs enough rows for the outer folds.")
    splits = list(StratifiedKFold(outer_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    if any(y.iloc[fit_rows].value_counts().min() < inner_splits for fit_rows, _ in splits):
        raise ValueError("Each outer training class needs enough rows for inner validation.")
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    sources = ["core/config.py", "core/preprocessing.py", "model/train_baseline.py", "studies/review_validation.py",
               "studies/review_threshold_options.py", "studies/tune_logistic_policy.py", "studies/compare_savings_features.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_reference_file=_relative(PROTOCOL_FILE),
                    protocol_reference_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    protocol_sha256=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                    training_file=_relative(train_file), training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_rows=len(data), default_count=int(y.sum()), outer_splits=outer_splits,
                    inner_splits=inner_splits, model_C=1.0, class_weight=None, variants=list(VARIANTS),
                    caps=list(CAPS), input_columns=INPUT_COLUMNS, protected_excluded=PROTECTED,
                    final_test_used=False, final_model_refit=False, selected_variant=None,
                    live_app_changed=False, model_saved=False,
                    source_sha256={name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn"]})
    metadata_path = reports_dir / "savings_metadata.json"
    _write_metadata(metadata_path, metadata)
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    for variant in VARIANTS:
        predictions[f"{variant}_probability"] = np.nan
        for cap in CAPS:
            prefix = f"{variant}_{CAP_LABELS[cap]}"
            predictions[f"{prefix}_cutoff"] = np.nan
            predictions[f"{prefix}_prediction"] = -1
    fold_rows, inner_rows, feature_names = [], [], {}
    for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
        print(f"Savings outer fold {fold}/{outer_splits}: fitting four inner comparisons", flush=True)
        inner = choose_inner_cutoffs(X.iloc[fit_rows], y.iloc[fit_rows], fold, inner_splits)
        inner_rows.extend(inner["results"])
        predictions.loc[validation_rows, "fold"] = fold
        for variant in VARIANTS:
            fitted = _fit(make_variant(variant), X.iloc[fit_rows], y.iloc[fit_rows])
            scores = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            predictions.loc[validation_rows, f"{variant}_probability"] = scores
            feature_names[variant] = fitted.named_steps["preprocessing"].get_feature_names_out().tolist()
            for cap in CAPS:
                cutoff = inner["cutoffs"][variant][cap]
                flags = (scores >= cutoff).astype(int)
                prefix = f"{variant}_{CAP_LABELS[cap]}"
                predictions.loc[validation_rows, f"{prefix}_cutoff"] = cutoff
                predictions.loc[validation_rows, f"{prefix}_prediction"] = flags
                fold_rows.append(dict(variant=variant, cap=cap, cap_label=CAP_LABELS[cap], fold=fold,
                                      fit_rows=len(fit_rows), validation_rows=len(validation_rows),
                                      cutoff=cutoff, **_metrics(y.iloc[validation_rows], scores, flags)))
        print(f"Savings outer fold {fold}: all four variants assessed without changing inner cutoffs", flush=True)
    folds, inner_results = pd.DataFrame(fold_rows), pd.DataFrame(inner_rows)
    calibration, group_rows = [], []
    for variant in VARIANTS:
        scores = predictions[f"{variant}_probability"]
        if not np.isfinite(scores).all() or predictions.fold.eq(0).any():
            raise RuntimeError("Every development row needs one outer held-out score per variant.")
        calibration.extend(calibration_table(y, scores, variant))
        for cap in CAPS:
            prefix = f"{variant}_{CAP_LABELS[cap]}"
            if not predictions[f"{prefix}_prediction"].isin([0, 1]).all():
                raise RuntimeError("Every outer row needs a binary flag for each allowance.")
            for attribute in PROTECTED:
                groups = audit_groups(predictions, attribute)
                for group_name in sorted(groups.unique(), key=str):
                    group = predictions.loc[groups.eq(group_name)]
                    group_rows.append(dict(variant=variant, cap=cap, cap_label=CAP_LABELS[cap],
                                           audit_attribute=attribute, group=str(group_name),
                                           **_metrics(group[TARGET], group[f"{variant}_probability"], group[f"{prefix}_prediction"])))
    summary = _summaries(predictions, folds)
    frames = {"savings_oof_predictions.csv": predictions, "savings_cv_folds.csv": folds,
              "savings_inner_results.csv": inner_results, "savings_group_errors.csv": pd.DataFrame(group_rows),
              "savings_calibration.csv": pd.DataFrame(calibration), "savings_summary.csv": summary}
    for filename, frame in frames.items():
        frame.to_csv(reports_dir / filename, index=False, float_format="%.17g")
    _plot_tradeoff(reports_dir / "figures" / "savings_tradeoff.png", summary)
    metadata.update(status="complete", completed_outer_folds=outer_splits,
                    inner_fit_count=len(VARIANTS) * inner_splits * outer_splits,
                    outer_fit_count=len(VARIANTS) * outer_splits,
                    transformed_feature_names=feature_names,
                    transformed_feature_counts={variant: len(names) for variant, names in feature_names.items()},
                    pooled_outer_results=[{key: row[key] for key in ["variant", "cap", "cap_label", "tp", "fp", "tn", "fn", "precision", "recall", "false_positive_rate", "average_precision", "roc_auc", "brier_score"]}
                                          for row in summary.to_dict(orient="records")],
                    output_sha256={filename: hashlib.sha256((reports_dir / filename).read_bytes()).hexdigest() for filename in frames})
    _write_report(reports_dir / "savings_feature_comparison.md", metadata, summary)
    metadata["output_sha256"]["savings_feature_comparison.md"] = hashlib.sha256((reports_dir / "savings_feature_comparison.md").read_bytes()).hexdigest()
    metadata["output_sha256"]["figures/savings_tradeoff.png"] = hashlib.sha256((reports_dir / "figures" / "savings_tradeoff.png").read_bytes()).hexdigest()
    _write_metadata(metadata_path, metadata)
    return dict(metadata=metadata, predictions=predictions, folds=folds, inner_results=inner_results,
                groups=frames["savings_group_errors.csv"], calibration=frames["savings_calibration.csv"], summary=summary)


def main():
    """When I run this file from the terminal, I run the comparison and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "09_savings_features")
    parser.add_argument("--review-date", default="2026-11-20")
    args = parser.parse_args()
    result = run_comparison(args.train_file, args.reports_dir, review_date=args.review_date)
    print(json.dumps(result["metadata"]["pooled_outer_results"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
