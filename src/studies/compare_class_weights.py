"""I compare class weighting and report initial errors by sex."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import build_model_pipeline, select_model_inputs
from src.model.train_baseline import THRESHOLD, _fit, evaluate_predictions


N_SPLITS = 5
VARIANTS = {"unweighted": None, "balanced": "balanced"}
METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
    "recall": "Default recall",
    "precision": "Default precision",
    "false_positive_rate": "False-positive rate",
    "brier_score": "Brier score",
    "accuracy": "Accuracy",
}


def errors_by_sex(predictions):
    """This gives me false flags and missed defaults by sex for each weighting variant at its cutoff."""
    rows = []
    # I keep rows with missing sex visible and use the same cutoff within each variant.
    for variant in VARIANTS:
        for sex, group in predictions.groupby("sex", dropna=False, sort=True):
            tn, fp, fn, tp = confusion_matrix(
                group[TARGET], group[f"{variant}_prediction"], labels=[0, 1]
            ).ravel()
            # I keep the denominators so each rate can be traced back to its group count.
            rows.append({
                "variant": variant,
                "sex": sex,
                "applicants": len(group),
                "non_defaults": tn + fp,
                "defaults": fn + tp,
                "false_flags": fp,
                "missed_defaults": fn,
                "detected_defaults": tp,
                "false_positive_rate": fp / (tn + fp) if tn + fp else np.nan,
                "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
                "flag_rate": (fp + tp) / len(group),
            })
    return pd.DataFrame(rows)


def _rate(value):
    """This gives me a rate as a percentage, or a dash when there is no value."""
    return f"{value:.2%}" if pd.notna(value) else "—"


def _write_report(path, train_file, folds, predictions, pooled, groups):
    """I write the class-weighting report from the fold, pooled and by-sex results."""
    lines = [
        "# Class-weighting comparison",
        "",
        f"Both logistic models use {len(predictions):,} training applications "
        f"({int(predictions[TARGET].sum()):,} defaults) and the two income ratios. "
        f"The comparison uses {N_SPLITS} shuffled, stratified folds with seed {RANDOM_STATE}. "
        "Each fold fits preprocessing and the model on its training rows. "
        "Balanced weighting gives the less common default class more weight during fitting. "
        "The remaining model settings follow the existing logistic baseline. "
        "The final test split is reserved for the final evaluation.",
        "",
        "## Validation scores",
        "",
        f"Scores are means ± sample standard deviations across the {N_SPLITS} folds. "
        "Average precision is the primary ranking measure. Lower Brier scores indicate "
        "lower probability error. Classification scores use the provisional cutoff of 0.5.",
        "",
        "| Metric | Unweighted | Balanced |",
        "| --- | ---: | ---: |",
    ]
    # I show how much each score varies across folds.
    for metric, label in METRIC_LABELS.items():
        scores = [folds.loc[folds.variant.eq(variant), metric] for variant in VARIANTS]
        values = [f"{score.mean():.4f} ± {score.std(ddof=1):.4f}" for score in scores]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += [
        "",
        "## Errors at the provisional cutoff",
        "",
        "Counts pool one held-out prediction per training applicant for each variant. "
        "A false flag is an applicant flagged for default whose label records no default within 24 months.",
        "",
        "| Variant | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant, result in pooled.items():
        lines.append(
            f"| {variant.capitalize()} | {result['tn']} | {result['fp']} | "
            f"{result['fn']} | {result['tp']} |"
        )
    defaults_change = pooled["balanced"]["tp"] - pooled["unweighted"]["tp"]
    flags_change = pooled["balanced"]["fp"] - pooled["unweighted"]["fp"]
    lines += [
        "",
        f"At 0.5, balanced minus unweighted gives {defaults_change:+d} detected defaults "
        f"and {flags_change:+d} false flags. The overall observed default rate is "
        f"{predictions[TARGET].mean():.2%}. Mean predicted scores are "
        f"{predictions['unweighted_probability'].mean():.2%} for unweighted and "
        f"{predictions['balanced_probability'].mean():.2%} for balanced.",
        "",
        "## First fairness check by sex",
        "",
        "Sex is used to group the validation predictions. The model uses the established inputs, "
        "with all five audit attributes excluded. False-positive rates divide false flags by "
        "observed non-defaults. False-negative rates divide missed defaults by observed defaults.",
        "",
        "| Variant | Sex | Applicants | Non-defaults | Defaults | False flags | Missed defaults | FPR | FNR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in groups.itertuples(index=False):
        sex = row.sex if pd.notna(row.sex) else "Missing"
        lines.append(
            f"| {row.variant.capitalize()} | {sex} | {row.applicants} | {row.non_defaults} | "
            f"{row.defaults} | {row.false_flags} | {row.missed_defaults} | "
            f"{_rate(row.false_positive_rate)} | {_rate(row.false_negative_rate)} |"
        )
    lines += [
        "",
        "These rates describe the synthetic development sample at one cutoff. "
        "For the next audit, I planned to examine uncertainty and the effect of alternative cutoffs. "
        "I would use the saved scores to check calibration and compare error trade-offs at a common false-positive rate.",
        "",
        "**Update on 16 November:** I have since completed that review in "
        "[Calibration, cutoffs and fairness](../05_calibration_cutoffs/calibration_and_cutoffs.md). "
        "The final cutoff and the response to the measured group differences remain open.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OMP_NUM_THREADS=1 python -m src.studies.compare_class_weights",
        "```",
        "",
        "The CSVs contain fold scores, held-out predictions and group counts. "
        f"Training file SHA-256 is `{hashlib.sha256(train_file.read_bytes()).hexdigest()}`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def compare_class_weights(reports_dir):
    # I resolve the path first so a link to the reserved split is caught too.
    """I cross-validate unweighted and balanced logistic regression on the same folds and save the results."""
    train_file = PROCESSED_DIR / "train.csv"
    resolved = train_file.resolve()
    if resolved.name.lower() == "test.csv" or resolved == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The class-weighting comparison requires the training split.")
    data = pd.read_csv(train_file)
    # The audit needs one validation prediction per applicant in each variant.
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Training application IDs must be non-missing and unique.")
    labels = data[TARGET]
    if not labels.isin([0, 1]).all():
        raise ValueError("Training labels must be 0 or 1.")
    # Both labels need enough rows to appear in every stratified fold.
    class_counts = labels.value_counts().reindex([0, 1], fill_value=0)
    if class_counts.min() < N_SPLITS:
        raise ValueError("Each class needs at least one applicant per validation fold.")

    # I reuse the same folds and input features to isolate the effect of class weighting.
    X = select_model_inputs(data)
    y = labels.astype(int)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(splitter.split(X, y))
    # I keep identifiers and audit columns alongside the scores for later group checks.
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    fold_rows, pooled = [], {}
    for variant, weight in VARIANTS.items():
        # Empty positions make it possible to catch rows missed by the validation loop.
        probabilities = np.full(len(data), np.nan)
        for fold, (fit_rows, validation_rows) in enumerate(splits, start=1):
            # I fit imputation, scaling and the model together on this fold's training rows.
            candidate = build_model_pipeline().set_params(model__class_weight=weight)
            fitted = _fit(candidate, X.iloc[fit_rows], y.iloc[fit_rows])
            scores = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            # I put held-out scores back in the original application order.
            probabilities[validation_rows] = scores
            predictions.loc[validation_rows, "fold"] = fold
            fold_rows.append({
                "variant": variant, "fold": fold, "fit_rows": len(fit_rows),
                "validation_rows": len(validation_rows), "threshold": THRESHOLD,
                **evaluate_predictions(y.iloc[validation_rows], scores),
            })
        if not np.isfinite(probabilities).all():
            raise RuntimeError("Every applicant needs a finite held-out score.")
        predictions[f"{variant}_probability"] = probabilities
        predictions[f"{variant}_prediction"] = (probabilities >= THRESHOLD).astype(int)
        # I pool held-out scores to count each applicant once at the provisional cutoff.
        pooled[variant] = evaluate_predictions(y, probabilities)

    folds = pd.DataFrame(fold_rows)
    groups = errors_by_sex(predictions)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    # I save both the fold summaries and row-level scores for calibration and cutoff checks.
    folds.to_csv(reports_dir / "class_weight_cv_folds.csv", index=False, float_format="%.10f")
    predictions.to_csv(reports_dir / "class_weight_oof_predictions.csv", index=False, float_format="%.10f")
    groups.to_csv(reports_dir / "class_weight_fairness_by_sex.csv", index=False, float_format="%.10f")
    _write_report(reports_dir / "class_weighting.md", train_file, folds, predictions, pooled, groups)


def main():
    """When I run this file from the terminal, I run the comparison and say where the report was saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "04_class_weighting")
    args = parser.parse_args()
    compare_class_weights(args.reports_dir)
    print(f"Results saved to {args.reports_dir / 'class_weighting.md'}")


if __name__ == "__main__":
    main()
