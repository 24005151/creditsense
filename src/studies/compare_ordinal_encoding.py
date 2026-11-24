"""I compare one-hot and ordinal encodings of the two ordered categories using nested folds.

The data dictionary describes credit_history as ordinal and checking_account_status as ordinal
with a No account level that is not on its scale. This study tests whether encoding them as
ordered scores, with a separate flag for each off-scale level, changes the error trade-off.
It changes neither the saved live model nor its cutoff or explanations.
Run from the project root with python -m src.studies.compare_ordinal_encoding.
"""

import argparse
import hashlib
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import (
    ApplicationFeatures, CATEGORIES, INPUT_COLUMNS, build_model_pipeline, select_model_inputs,
)
from src.model.train_baseline import _fit, calibration_table
from src.studies.compare_savings_features import _budget, _metrics, _relative, _write_metadata
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget
from src.studies.tune_logistic_policy import validate_training_path


VARIANTS = ("baseline", "ordinal_checking", "ordinal_credit_history", "ordinal_both")
CAPS = (0.05, 0.025)
CAP_LABELS = {0.05: "5pct", 0.025: "2_5pct"}
REPORTS_DIR = ROOT / "reports" / "13_ordinal_encoding"
PROTOCOL_FILE = REPORTS_DIR / "ordinal_study_protocol.json"
LABELS = {"baseline": "One-hot (baseline)", "ordinal_checking": "Ordinal current account",
          "ordinal_credit_history": "Ordinal credit history", "ordinal_both": "Both ordinal"}
# Ordered from the category meanings in the data dictionary, not from observed default rates.
ORDINAL_SCALES = {
    "checking_account_status": dict(scale=["Overdrawn", "0 to 500 GBP", "500 GBP or more"],
                                    off_scale="No account", score="checking_balance_score",
                                    flag="no_current_account"),
    "credit_history": dict(scale=["All paid on time", "Existing credits paid", "Past delays", "Critical account"],
                           off_scale="No credits taken", score="credit_history_score", flag="no_credits_taken"),
}
VARIANT_COLUMNS = {"baseline": (), "ordinal_checking": ("checking_account_status",),
                   "ordinal_credit_history": ("credit_history",),
                   "ordinal_both": ("checking_account_status", "credit_history")}


class OrdinalFeatures(ApplicationFeatures):
    """I keep the existing features and add an ordered score and off-scale flag per selected category."""

    def __init__(self, ordinal_columns=()):
        """I choose which of the two ordered categories get a position score instead of one-hot columns."""
        self.ordinal_columns = ordinal_columns

    def transform(self, X):
        """I add each chosen category's position on its scale, with a separate flag for its off-scale level."""
        frame = super().transform(X)
        for column in self.ordinal_columns:
            spec = ORDINAL_SCALES[column]
            positions = {level: position for position, level in enumerate(spec["scale"])}
            off_scale = frame[column].eq(spec["off_scale"])
            # The off-scale level is not placed on the scale; its flag carries its own effect.
            frame[spec["score"]] = frame[column].map(positions).where(~off_scale, 0).astype(float)
            frame[spec["flag"]] = off_scale.astype(int)
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me the shared column names plus a score and a flag for each chosen category."""
        names = list(super().get_feature_names_out(input_features))
        for column in self.ordinal_columns:
            names.extend([ORDINAL_SCALES[column]["score"], ORDINAL_SCALES[column]["flag"]])
        return np.asarray(names, dtype=object)


def make_variant(name):
    """This gives me an independent pipeline; the raw application inputs stay the same."""
    if name not in VARIANTS:
        raise ValueError("Unknown ordinal encoding variant.")
    ordinal = VARIANT_COLUMNS[name]
    pipeline = build_model_pipeline().set_params(
        preprocessing__features=OrdinalFeatures(ordinal), model__C=1.0, model__class_weight=None,
    )
    columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
    changed = []
    for group, transformer, selected in columns.transformers:
        selected = list(selected)
        if group == "numeric":
            selected.extend(ORDINAL_SCALES[column]["score"] for column in ordinal)
        elif group == "binary":
            selected.extend(ORDINAL_SCALES[column]["flag"] for column in ordinal)
        elif group == "categorical":
            selected = [column for column in selected if column not in ordinal]
            # I rebuild the encoder so its fixed categories match the remaining one-hot columns.
            transformer = OneHotEncoder(categories=[CATEGORIES[column] for column in selected], drop="first",
                                        handle_unknown="error", sparse_output=False)
        changed.append((group, transformer, selected))
    columns.transformers = changed
    return pipeline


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
    scales = {column: dict(scale=spec["scale"], off_scale_level=spec["off_scale"], score_column=spec["score"],
                           flag_column=spec["flag"]) for column, spec in ORDINAL_SCALES.items()}
    if (protocol["variants"] != list(VARIANTS) or protocol["ordinal_scales"] != scales
            or protocol["logistic_C"] != 1.0 or protocol["class_weight"] is not None
            or protocol["primary_fpr_cap"] != CAPS[0] or protocol["secondary_fpr_cap"] != CAPS[1]
            or protocol["outer_cv"]["random_state"] != RANDOM_STATE
            or protocol["inner_cv"]["random_state_rule"] != "42 + outer fold number"):
        raise ValueError("The implementation does not match the prespecified ordinal protocol.")
    effective = json.loads(json.dumps(protocol))
    effective["date"] = review_date
    effective["outer_cv"]["n_splits"] = outer_splits
    effective["inner_cv"]["n_splits"] = inner_splits
    return effective


def _summaries(predictions, folds):
    """This gives me pooled results for each variant and allowance, with paired fold differences from the baseline."""
    rows = []
    metrics = ["fp", "tp", "fn", "precision", "recall", "false_positive_rate", "average_precision", "roc_auc", "brier_score"]
    for cap in CAPS:
        cap_label = CAP_LABELS[cap]
        baseline_folds = folds.loc[folds.variant.eq("baseline") & folds.cap.eq(cap)].set_index("fold")
        baseline = _metrics(predictions[TARGET], predictions["baseline_probability"],
                            predictions[f"baseline_{cap_label}_prediction"])
        for variant in VARIANTS:
            pooled = _metrics(predictions[TARGET], predictions[f"{variant}_probability"],
                              predictions[f"{variant}_{cap_label}_prediction"])
            row = dict(variant=variant, cap=cap, cap_label=cap_label, **pooled,
                       fp_difference_from_baseline=pooled["fp"] - baseline["fp"],
                       tp_difference_from_baseline=pooled["tp"] - baseline["tp"])
            paired = folds.loc[folds.variant.eq(variant) & folds.cap.eq(cap)].set_index("fold")
            for metric in metrics:
                difference = paired[metric] - baseline_folds[metric]
                row[f"{metric}_paired_mean_difference"] = float(difference.mean())
                row[f"{metric}_paired_std_difference"] = float(difference.std(ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _level_rates(data):
    """I describe development default rates by level; the scales were fixed before this table."""
    rows = []
    for column, spec in ORDINAL_SCALES.items():
        for level in [*spec["scale"], spec["off_scale"]]:
            members = data.loc[data[column].eq(level), TARGET]
            rows.append(dict(category=column, level=level, on_scale=level != spec["off_scale"],
                             score=spec["scale"].index(level) if level in spec["scale"] else 0,
                             applicants=len(members), default_rate=float(members.mean()) if len(members) else None))
    return pd.DataFrame(rows)


def _write_report(path, metadata, summary, levels, feature_counts):
    """I write the ordinal encoding report from the summary and level default rates."""
    lines = ["# Ordinal encoding comparison", "", f"Study date: {metadata['review_date']}", "",
             "The brief asks me to justify how I encode two categories that are genuinely ordinal and one level that sits "
             "outside its own scale. The data dictionary describes credit history as ordinal and current-account status as "
             "ordinal with a No account level that is not on the scale. My baseline one-hot encodes both. Until now I had "
             "argued for one-hot without testing the ordinal alternative, so this study compares them. I kept the app, saved "
             "model, SHAP reference and provisional cutoff unchanged and did not use the reserved test split.", "",
             "## The encodings", "",
             "- One-hot (baseline): a separate indicator for every level except the reference, so each level has its own effect.",
             "- Ordinal: each on-scale level gets its position on the scale (0, 1, 2, ...), so the model learns one effect per "
             "step and assumes the steps are equal. The off-scale level gets score 0 and its own 0/1 flag, so it is not forced "
             "onto the scale.", "",
             "I took the order of each scale from the meaning of the categories in the data dictionary and fixed it in the "
             "protocol before fitting any variant. The table below describes the development default rate for each level; "
             "the order follows the category meanings rather than these rates.", "",
             "| Category | Level | On the scale | Score | Applicants | Default rate |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in levels.itertuples(index=False):
        lines.append(f"| {row.category} | {row.level} | {'Yes' if row.on_scale else 'No (flagged)'} | {row.score} | "
                     f"{row.applicants} | {row.default_rate:.1%} |")
    lines.append("")
    for column, spec in ORDINAL_SCALES.items():
        block = levels.loc[levels.category.eq(column)].set_index("level")
        rates = [block.loc[level, "default_rate"] for level in spec["scale"]]
        steps = np.diff(rates) * 100
        lines.append(f"Along the {column} scale the default rates are {', '.join(f'{rate:.1%}' for rate in rates)}, so adjacent "
                     f"steps range from {steps.min():+.1f} to {steps.max():+.1f} points. The off-scale level, "
                     f"{spec['off_scale']}, has {block.loc[spec['off_scale'], 'default_rate']:.1%}. The ordinal encoding assumes "
                     "equal steps, which is what this comparison tests.")
        lines.append("")
    lines += ["| Variant | Transformed model inputs |", "| --- | ---: |"]
    lines += [f"| {LABELS[variant]} | {feature_counts[variant]} |" for variant in VARIANTS]
    lines += ["", "## Validation", "",
              f"I used {metadata['outer_splits']} shuffled stratified outer folds with seed 42 and {metadata['inner_splits']} "
              "inner folds with seed 42 plus the outer fold number, the same design as the savings study. Each inner fit "
              "learned its own imputation and scaling. For each variant, I used pooled inner held-out scores to choose a primary "
              "cutoff at a 5% false-positive allowance and a secondary cutoff at 2.5%, then applied both unchanged to the outer "
              "validation scores. I did not choose a winning variant inside the study.", "",
              "## Outer held-out results", "",
              "| Inner allowance | Variant | False flags | Detected defaults | Missed defaults | Precision | Recall | Average precision | Brier |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.variant]} | {row.fp} | {row.tp} | {row.fn} | {row.precision:.2%} | "
                     f"{row.recall:.2%} | {row.average_precision:.4f} | {row.brier_score:.4f} |")
    lines += ["", "## Changes against the baseline on the same outer folds", "",
              "Each difference is variant minus baseline within the same outer fold. The spreads are standard deviations across "
              "folds, not confidence intervals.", "",
              "| Inner allowance | Variant | Pooled FP change | Pooled detected-default change | Mean fold AP difference | Mean fold Brier difference |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary.loc[~summary.variant.eq("baseline")].itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.variant]} | {row.fp_difference_from_baseline:+d} | "
                     f"{row.tp_difference_from_baseline:+d} | {row.average_precision_paired_mean_difference:+.4f} ± "
                     f"{row.average_precision_paired_std_difference:.4f} | {row.brier_score_paired_mean_difference:+.4f} ± "
                     f"{row.brier_score_paired_std_difference:.4f} |")
    lines += ["", "## What this shows", ""]
    primary = summary.loc[summary.cap.eq(CAPS[0])].set_index("variant")
    secondary = summary.loc[summary.cap.eq(CAPS[1])].set_index("variant")
    for variant in VARIANTS[1:]:
        first, second = primary.loc[variant], secondary.loc[variant]
        lines.append(f"{LABELS[variant]}: {first.fp_difference_from_baseline:+d} false flags and "
                     f"{first.tp_difference_from_baseline:+d} detected defaults at the primary allowance; "
                     f"{second.fp_difference_from_baseline:+d} and {second.tp_difference_from_baseline:+d} at the secondary "
                     f"allowance. Average precision changes by {first.average_precision_paired_mean_difference:+.4f} on average "
                     "across folds.")
        lines.append("")
    lines += ["I have not changed the live model. The comparison gives me evidence for the encoding decision the brief asks "
              "me to justify, rather than an argument alone. Small differences across four variants and two allowances do "
              "not prove that one encoding is best, and these are further development results from the same sample.", "",
              "## Saved evidence", "",
              "[Protocol](ordinal_study_protocol.json) · [Provenance](ordinal_metadata.json) · [Outer predictions](ordinal_oof_predictions.csv) · "
              "[Outer fold results](ordinal_cv_folds.csv) · [Inner cutoff results](ordinal_inner_results.csv) · "
              "[Pooled and paired summaries](ordinal_summary.csv) · [Group errors](ordinal_group_errors.csv) · "
              "[Calibration bins](ordinal_calibration.csv) · [Level default rates](ordinal_level_rates.csv)", "",
              "```bash", f"python -m src.studies.compare_ordinal_encoding --review-date {metadata['review_date']}", "```", ""]
    path.write_text("\n".join(lines))


def run_comparison(train_file=PROCESSED_DIR / "train.csv", reports_dir=REPORTS_DIR,
                   outer_splits=5, inner_splits=3, review_date="2026-11-22"):
    """I run the nested comparison of the four encodings and save every result and the report."""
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
    splits = list(StratifiedKFold(outer_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    if any(y.iloc[fit_rows].value_counts().min() < inner_splits for fit_rows, _ in splits):
        raise ValueError("Each outer training class needs enough rows for inner validation.")
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    sources = ["core/config.py", "core/preprocessing.py", "model/train_baseline.py", "studies/review_validation.py",
               "studies/review_threshold_options.py", "studies/tune_logistic_policy.py",
               "studies/compare_savings_features.py", "studies/compare_ordinal_encoding.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_reference_file=_relative(PROTOCOL_FILE),
                    protocol_reference_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    training_file=_relative(train_file), training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_rows=len(data), default_count=int(y.sum()), outer_splits=outer_splits,
                    inner_splits=inner_splits, model_C=1.0, class_weight=None, variants=list(VARIANTS),
                    caps=list(CAPS), input_columns=INPUT_COLUMNS, protected_excluded=PROTECTED,
                    final_test_used=False, final_model_refit=False, selected_variant=None,
                    live_app_changed=False, model_saved=False,
                    source_sha256={name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn"]})
    metadata_path = reports_dir / "ordinal_metadata.json"
    _write_metadata(metadata_path, metadata)
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    for variant in VARIANTS:
        predictions[f"{variant}_probability"] = np.nan
        for cap in CAPS:
            predictions[f"{variant}_{CAP_LABELS[cap]}_cutoff"] = np.nan
            predictions[f"{variant}_{CAP_LABELS[cap]}_prediction"] = -1
    fold_rows, inner_rows, feature_names = [], [], {}
    for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
        print(f"Ordinal outer fold {fold}/{outer_splits}: fitting four inner comparisons", flush=True)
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
    folds, inner_results = pd.DataFrame(fold_rows), pd.DataFrame(inner_rows)
    calibration, group_rows = [], []
    for variant in VARIANTS:
        scores = predictions[f"{variant}_probability"]
        if not np.isfinite(scores).all() or predictions.fold.eq(0).any():
            raise RuntimeError("Every development row needs one outer held-out score per variant.")
        calibration.extend(calibration_table(y, scores, variant))
        for cap in CAPS:
            prefix = f"{variant}_{CAP_LABELS[cap]}"
            for attribute in PROTECTED:
                groups = audit_groups(predictions, attribute)
                for group_name in sorted(groups.unique(), key=str):
                    group = predictions.loc[groups.eq(group_name)]
                    group_rows.append(dict(variant=variant, cap=cap, cap_label=CAP_LABELS[cap],
                                           audit_attribute=attribute, group=str(group_name),
                                           **_metrics(group[TARGET], group[f"{variant}_probability"], group[f"{prefix}_prediction"])))
    summary = _summaries(predictions, folds)
    levels = _level_rates(data)
    frames = {"ordinal_oof_predictions.csv": predictions, "ordinal_cv_folds.csv": folds,
              "ordinal_inner_results.csv": inner_results, "ordinal_group_errors.csv": pd.DataFrame(group_rows),
              "ordinal_calibration.csv": pd.DataFrame(calibration), "ordinal_summary.csv": summary,
              "ordinal_level_rates.csv": levels}
    for filename, frame in frames.items():
        frame.to_csv(reports_dir / filename, index=False, float_format="%.17g")
    feature_counts = {variant: len(names) for variant, names in feature_names.items()}
    metadata.update(status="complete", completed_outer_folds=outer_splits,
                    inner_fit_count=len(VARIANTS) * inner_splits * outer_splits,
                    outer_fit_count=len(VARIANTS) * outer_splits,
                    transformed_feature_names=feature_names, transformed_feature_counts=feature_counts,
                    pooled_outer_results=[{key: row[key] for key in ["variant", "cap", "cap_label", "tp", "fp", "tn", "fn", "precision", "recall", "false_positive_rate", "average_precision", "roc_auc", "brier_score"]}
                                          for row in summary.to_dict(orient="records")],
                    output_sha256={filename: hashlib.sha256((reports_dir / filename).read_bytes()).hexdigest() for filename in frames})
    _write_report(reports_dir / "ordinal_encoding_comparison.md", metadata, summary, levels, feature_counts)
    metadata["output_sha256"]["ordinal_encoding_comparison.md"] = hashlib.sha256(
        (reports_dir / "ordinal_encoding_comparison.md").read_bytes()).hexdigest()
    _write_metadata(metadata_path, metadata)
    return dict(metadata=metadata, predictions=predictions, folds=folds, inner_results=inner_results,
                groups=frames["ordinal_group_errors.csv"], calibration=frames["ordinal_calibration.csv"],
                summary=summary, levels=levels)


def main():
    """When I run this file from the terminal, I run the comparison and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--review-date", default="2026-11-22")
    args = parser.parse_args()
    result = run_comparison(args.train_file, args.reports_dir, review_date=args.review_date)
    print(json.dumps(result["metadata"]["pooled_outer_results"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
