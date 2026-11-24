"""This is my nested development comparison of logistic settings and false-flag cutoffs.

Run with python -m src.studies.tune_logistic_policy. No selected model is saved and the
live app, current policy and reserved test split are left outside this study.
"""

import argparse
import hashlib
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import ApplicationFeatures, INPUT_COLUMNS, RATIO_COLUMNS, build_model_pipeline, select_model_inputs
from src.studies.review_validation import cutoff_for_budget
from src.model.train_baseline import _fit, calibration_table


C_GRID = (0.1, 1.0, 10.0)
FEATURE_VARIANTS = ("original_ratios", "original_ratios_plus_log1p_ratios")
LOG_COLUMNS = [f"log1p_{column}" for column in RATIO_COLUMNS]
FALSE_POSITIVE_CAP = 0.05
BASELINE = ("original_ratios", 1.0)
PROTOCOL_FILE = ROOT / "reports" / "07_cutoff_options" / "false_flag_study_protocol.json"


class Log1pRatioFeatures(ApplicationFeatures):
    """I retain every original feature and add two diminishing ratio terms."""

    def transform(self, X):
        """I apply the shared preparation, then add log-transformed versions of the two ratios."""
        frame = super().transform(X)
        for ratio, derived in zip(RATIO_COLUMNS, LOG_COLUMNS):
            frame[derived] = np.log1p(frame[ratio])
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me the shared column names plus the two log-ratio columns."""
        return np.concatenate([super().get_feature_names_out(input_features), LOG_COLUMNS])


def make_candidate(feature_variant, C):
    """I build one logistic candidate from the declared grid of settings and feature variants."""
    if feature_variant not in FEATURE_VARIANTS or C not in C_GRID:
        raise ValueError("Candidate settings must come from the declared study grid.")
    pipeline = build_model_pipeline().set_params(model__C=C)
    if feature_variant == FEATURE_VARIANTS[1]:
        pipeline.set_params(preprocessing__features=Log1pRatioFeatures())
        columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
        columns.transformers = [
            (name, transformer, list(selected) + LOG_COLUMNS if name == "numeric" else selected)
            for name, transformer, selected in columns.transformers
        ]
    return pipeline


def error_metrics(labels, probabilities, predictions):
    """This gives me confusion-matrix counts, rates, average precision and Brier score for one set of decisions."""
    labels, probabilities, predictions = map(np.asarray, (labels, probabilities, predictions))
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=float(tp / (tp + fp)) if tp + fp else 0.0,
                recall=float(tp / (tp + fn)) if tp + fn else None,
                false_positive_rate=float(fp / (tn + fp)) if tn + fp else None,
                roc_auc=float(roc_auc_score(labels, probabilities)) if len(np.unique(labels)) == 2 else None,
                average_precision=float(average_precision_score(labels, probabilities)) if tp + fn else None,
                brier_score=float(brier_score_loss(labels, probabilities)))


def selection_key(candidate):
    """This gives me the sort order for choosing settings: most defaults caught, then fewest false flags, then
    highest average precision, then the original features, then the smaller C. Every value comes from the
    current outer training rows only."""
    return (-candidate["tp"], candidate["fp"], -candidate["average_precision"],
            candidate["feature_variant"] != FEATURE_VARIANTS[0], candidate["C"])


def choose_inner_candidate(X, y, outer_fold, inner_splits=3):
    """I select settings and cutoffs without receiving outer validation labels."""
    y = y.astype(int)
    splits = list(StratifiedKFold(inner_splits, shuffle=True,
                                 random_state=RANDOM_STATE + outer_fold).split(X, y))
    budget = int((y == 0).sum()) * 5 // 100
    candidates = []
    for feature_variant in FEATURE_VARIANTS:
        for C in C_GRID:
            scores = np.full(len(X), np.nan)
            for fit_rows, validation_rows in splits:
                fitted = _fit(make_candidate(feature_variant, C), X.iloc[fit_rows], y.iloc[fit_rows])
                scores[validation_rows] = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            if not np.isfinite(scores).all():
                raise RuntimeError("Every inner validation row needs a finite probability.")
            cutoff = cutoff_for_budget(scores, y.to_numpy(), budget)
            metrics = error_metrics(y, scores, scores >= cutoff)
            if metrics["fp"] > budget:
                raise RuntimeError("Inner candidate exceeded its declared false-flag budget.")
            candidates.append(dict(outer_fold=outer_fold, feature_variant=feature_variant, C=C,
                                   inner_rows=len(X), inner_splits=inner_splits,
                                   inner_seed=RANDOM_STATE + outer_fold,
                                   inner_false_flag_cap=budget, cutoff=float(cutoff), **metrics))
    selected = min(candidates, key=selection_key)
    baseline = next(row for row in candidates if (row["feature_variant"], row["C"]) == BASELINE)
    return selected.copy(), baseline.copy(), candidates


def validate_training_path(train_file):
    """I refuse the reserved test file, by name or by resolved path, before any rows are read."""
    path = Path(train_file)
    resolved = path.resolve()
    if path.name.lower() == "test.csv" or resolved.name.lower() == "test.csv" or resolved == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The reserved test split cannot be used for development tuning.")
    return path


def _protocol(outer_splits, inner_splits, review_date):
    """I load the saved plan and stop if the code no longer matches it."""
    reference = json.loads(PROTOCOL_FILE.read_text())
    if (reference["logistic_C_grid"] != list(C_GRID)
            or reference["feature_variants"] != list(FEATURE_VARIANTS)
            or reference["matched_model_false_positive_rate_cap"] != FALSE_POSITIVE_CAP
            or reference["outer_cv"]["random_state"] != RANDOM_STATE
            or reference["inner_cv"]["random_state_rule"] != "42 + outer fold number"):
        raise ValueError("The study settings do not match the saved protocol.")
    return dict(**{key: value for key, value in reference.items() if key not in {"date", "status", "outer_cv", "inner_cv", "logistic_C_grid", "feature_variants", "feature_justification", "inner_objective", "selection_ties", "baseline_comparator", "outer_evaluation", "final_model_refit", "live_app_changed", "test_set_used"}},
                date=review_date, status="exploratory development study, specified before new fits",
                outer_cv=dict(n_splits=outer_splits, shuffle=True, random_state=RANDOM_STATE),
                inner_cv=dict(n_splits=inner_splits, shuffle=True,
                              random_state_rule="42 + outer fold number"),
                logistic_C_grid=list(C_GRID), feature_variants=list(FEATURE_VARIANTS),
                feature_justification="Two log1p ratio terms allow a diminishing relationship with log-odds while retaining the original ratios and an additive interpretable logistic model.",
                inner_objective="Maximise detected defaults subject to <= floor(0.05 * inner nondefaults) false flags on pooled inner held-out predictions; choose cutoff with ties intact.",
                selection_ties="fewer false flags, higher average precision, original feature variant, stronger regularisation (smaller C)",
                baseline_comparator="C=1.0, original ratios; its cutoff chosen on the same inner folds using the same 5% prototype cap",
                outer_evaluation="Apply selected settings and inner cutoff to untouched outer fold; do not retune on outer labels.",
                false_positive_rate_cap=FALSE_POSITIVE_CAP, final_model_refit=False,
                live_app_changed=False, test_set_used=False)


def _write_report(path, metadata, pooled, folds):
    """I write the nested logistic study report."""
    selected, baseline = pooled["selected"], pooled["baseline"]
    lines = ["# Nested logistic settings and cutoff study", "",
             f"Study date: {metadata['review_date']}", "",
             "I compared a small, declared set of logistic settings to see whether I could detect more defaults while controlling false flags. I used only the development split. I kept the live app, its saved model and its current cutoff unchanged.", "",
             "## Method", "",
             f"I used {metadata['outer_splits']} shuffled stratified outer folds with seed 42. Within each outer training set, I used {metadata['inner_splits']} shuffled stratified inner folds with seed 42 plus the outer fold number. I fitted imputation, scaling and the logistic model separately on each fitting fold.", "",
             "I compared C values of 0.1, 1 and 10, each with the original features or the original features plus log1p of the two income ratios. The extra terms allow a diminishing relationship with log-odds. I retained the original ratios and all other established inputs. Class weighting stayed off. IDs, labels and the five audit attributes were excluded from prediction inputs.", "",
             "For each candidate, I chose its cutoff using pooled inner held-out scores, keeping tied scores together and allowing at most floor(5% of inner non-defaults) false flags. I selected the candidate that detected the most inner defaults; ties favoured fewer false flags, higher average precision, original features, then smaller C. The fixed comparator used C=1 and original features, with its own cutoff chosen on the same inner folds and allowance.", "",
             "I refitted each selected candidate and comparator on the outer training rows, then applied their already chosen cutoffs to the outer validation rows. I did not retune using outer labels. Each application therefore has one outer held-out prediction per strategy. There is no full-development refit or saved tuned model.", "",
             "## Outer held-out results", "",
             "The pooled counts apply fold-specific cutoffs fixed by the inner studies. They are not results from one universal final cutoff.", "",
             "| Result | Fixed logistic with inner cutoff | Selected settings with inner cutoff |",
             "| --- | ---: | ---: |"]
    for label, key in [("False flags", "fp"), ("Detected defaults", "tp"), ("Missed defaults", "fn"),
                       ("Correctly unflagged non-defaults", "tn"), ("Precision", "precision"),
                       ("Default recall", "recall"), ("False-positive rate", "false_positive_rate"),
                       ("Average precision", "average_precision"), ("Brier score", "brier_score")]:
        def formatted(result):
            """I format one value for the report table: counts as whole numbers, rates to four places."""
            value = result[key]
            return str(value) if key in {"fp", "tp", "fn", "tn"} else f"{value:.4f}"
        lines.append(f"| {label} | {formatted(baseline)} | {formatted(selected)} |")
    lines += ["", f"Compared with the fixed logistic strategy, the selected strategy produced {selected['fp'] - baseline['fp']:+d} false flags and {selected['tp'] - baseline['tp']:+d} detected defaults. I consider these changes together rather than claiming an improvement from either count alone.", "",
              "## Settings chosen inside each outer fold", "",
              "| Outer fold | Feature variant | C | Inner-selected cutoff | Outer false flags | Outer detected defaults |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in folds.loc[folds.strategy.eq("selected")].itertuples(index=False):
        cutoff = f"{row.cutoff:.10f}" if np.isfinite(row.cutoff) else "No flags (infinite cutoff)"
        lines.append(f"| {row.fold} | {row.feature_variant} | {row.C:g} | {cutoff} | {row.fp} | {row.tp} |")
    lines += ["", "## Limits and next decision", "",
              "The five per cent allowance remains a prototype discussion target, not an agreed lending cost, tutor requirement or guaranteed error rate on unseen applicants. An inner cap can be exceeded on outer validation rows. Earlier exploration used this same development sample, so these outer results are further development evidence, rather than a pristine final test or proof that the selected strategy will improve the app.", "",
              "I retained separate group counts for all five audit attributes, including exact recorded ages. Some groups are small. These are descriptive counts, not causal findings or proof of fairness; lower overall false flags do not establish equal treatment. Calibration bins and Brier scores describe the outer scores; I have not fitted a probability calibrator. Human review remains a proposal without measured reviewer outcomes.", "",
              "I still need to justify the acceptable error balance, final model and common app cutoff before evaluating the reserved 1,200-row test split. Any later model change would also need new explanation references and a review of the applicant notice. This study does not apply a new model or policy to the live app.", "",
              "## Saved evidence", "",
              "[Outer predictions](tuning_oof_predictions.csv) · [Outer fold results](tuning_cv_folds.csv) · [Inner candidates](tuning_inner_candidates.csv) · [Group errors](tuning_group_errors.csv) · [Calibration bins](tuning_calibration.csv) · [Protocol and provenance](tuning_metadata.json)", "",
              "```bash", "python -m src.studies.tune_logistic_policy", "```", ""]
    path.write_text("\n".join(lines))


def run_tuning(train_file=PROCESSED_DIR / "train.csv", reports_dir=ROOT / "reports" / "08_nested_logistic",
               outer_splits=5, inner_splits=3, review_date="2026-11-20"):
    """I run the nested search: choose settings and cutoffs in inner folds, then test them on outer folds."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("Both validation levels require at least two folds.")
    data = pd.read_csv(train_file)
    required = {ID_COL, TARGET, *PROTECTED}
    if not required.issubset(data.columns):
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
    metadata_path = reports_dir / "tuning_metadata.json"
    protocol = _protocol(outer_splits, inner_splits, review_date)
    sources = ["core/config.py", "core/preprocessing.py", "model/train_baseline.py", "studies/review_validation.py", "studies/tune_logistic_policy.py"]
    try:
        training_reference = str(train_file.resolve().relative_to(ROOT))
    except ValueError:
        training_reference = str(train_file.resolve())
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_sha256=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                    protocol_reference_file=str(PROTOCOL_FILE.relative_to(ROOT)),
                    protocol_reference_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    training_file=training_reference, training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_rows=len(data), default_count=int(y.sum()), outer_splits=outer_splits,
                    inner_splits=inner_splits, selected_model_saved=False, live_app_changed=False,
                    final_test_used=False, input_columns=INPUT_COLUMNS, protected_excluded=PROTECTED,
                    source_sha256={name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn"]})
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    for strategy in ["baseline", "selected"]:
        predictions[f"{strategy}_probability"] = np.nan
        predictions[f"{strategy}_prediction"] = -1
        predictions[f"{strategy}_cutoff"] = np.nan
        predictions[f"{strategy}_C"] = np.nan
        predictions[f"{strategy}_feature_variant"] = ""
    fold_rows, inner_rows = [], []
    for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
        print(f"Outer fold {fold}/{outer_splits}: selecting from six inner candidates", flush=True)
        chosen, baseline, candidates = choose_inner_candidate(X.iloc[fit_rows], y.iloc[fit_rows], fold, inner_splits)
        inner_rows.extend(candidates)
        predictions.loc[validation_rows, "fold"] = fold
        for strategy, settings in [("baseline", baseline), ("selected", chosen)]:
            fitted = _fit(make_candidate(settings["feature_variant"], settings["C"]), X.iloc[fit_rows], y.iloc[fit_rows])
            scores = fitted.predict_proba(X.iloc[validation_rows])[:, 1]
            flags = (scores >= settings["cutoff"]).astype(int)
            for suffix, value in [("probability", scores), ("prediction", flags), ("cutoff", settings["cutoff"]),
                                  ("C", settings["C"]), ("feature_variant", settings["feature_variant"])]:
                predictions.loc[validation_rows, f"{strategy}_{suffix}"] = value
            fold_rows.append(dict(strategy=strategy, fold=fold, fit_rows=len(fit_rows), validation_rows=len(validation_rows),
                                  C=settings["C"], feature_variant=settings["feature_variant"], cutoff=settings["cutoff"],
                                  **error_metrics(y.iloc[validation_rows], scores, flags)))
        print(f"Outer fold {fold}: selected {chosen['feature_variant']}, C={chosen['C']:g}, inner cutoff={chosen['cutoff']:.10f}", flush=True)
    pooled, calibration, group_rows = {}, [], []
    for strategy in ["baseline", "selected"]:
        scores, flags = predictions[f"{strategy}_probability"], predictions[f"{strategy}_prediction"]
        if not np.isfinite(scores).all() or not flags.isin([0, 1]).all() or predictions["fold"].eq(0).any():
            raise RuntimeError("Every development row needs one outer held-out score and flag.")
        pooled[strategy] = error_metrics(y, scores, flags)
        calibration.extend(calibration_table(y, scores, strategy))
        for attribute in PROTECTED:
            for group_name, group in predictions.groupby(attribute, dropna=False, sort=True):
                group_rows.append(dict(strategy=strategy, attribute=attribute, group=str(group_name), applicants=len(group),
                                       **error_metrics(group[TARGET], group[f"{strategy}_probability"], group[f"{strategy}_prediction"])))
    folds = pd.DataFrame(fold_rows)
    inner = pd.DataFrame(inner_rows)
    outputs = {"tuning_oof_predictions.csv": predictions, "tuning_cv_folds.csv": folds,
               "tuning_inner_candidates.csv": inner, "tuning_group_errors.csv": pd.DataFrame(group_rows),
               "tuning_calibration.csv": pd.DataFrame(calibration)}
    for filename, frame in outputs.items():
        frame.to_csv(reports_dir / filename, index=False, float_format="%.17g")
    metadata.update(status="complete", completed_outer_folds=outer_splits, pooled_outer_results=pooled,
                    outer_fit_count=2 * outer_splits, inner_fit_count=len(FEATURE_VARIANTS) * len(C_GRID) * outer_splits * inner_splits,
                    output_sha256={filename: hashlib.sha256((reports_dir / filename).read_bytes()).hexdigest()
                                   for filename in outputs},
                    selection_counts=[dict(feature_variant=str(name[0]), C=float(name[1]), folds=int(count))
                                      for name, count in folds.loc[folds.strategy.eq("selected")].groupby(["feature_variant", "C"]).size().items()])
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    _write_report(reports_dir / "tuning_logistic_policy.md", metadata, pooled, folds)
    return dict(metadata=metadata, predictions=predictions, folds=folds, inner_candidates=inner,
                groups=outputs["tuning_group_errors.csv"], calibration=outputs["tuning_calibration.csv"])


def main():
    """When I run this file from the terminal, I run the study and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "08_nested_logistic")
    parser.add_argument("--review-date", default="2026-11-20")
    args = parser.parse_args()
    result = run_tuning(args.train_file, args.reports_dir, review_date=args.review_date)
    print(json.dumps(result["metadata"]["pooled_outer_results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
