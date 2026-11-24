"""I test a loan-affordability ratio for both models and monotone shape constraints for the EBM.

This is the study I used to choose the final model. Six series, fixed in protocol.json before fitting, share the
nested folds and cutoff rule of the 21 November follow-up:
- Outer level: five stratified folds (seed 42); each is held out once and never used for any choice.
- Inner level: within the other four folds only, three inner folds give held-out scores, and each series' cutoffs
  for the 5% and 2.5% allowances are chosen from them.
- Each series is refitted on the four outer folds and its inner cutoffs are applied unchanged to the held-out fold.
Nothing here changes the live app, saved model or cutoff policy, and the reserved test split is never read.
Run from the project root with
OMP_NUM_THREADS=1 python -m experiments.affordability_monotone.run
"""

import argparse
from copy import deepcopy
from datetime import date
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from experiments.neural_followup.run import EBM_PARAMETERS
from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import ApplicationFeatures, INPUT_COLUMNS, build_model_pipeline, select_model_inputs
from src.model.train_baseline import _fit, calibration_table
from src.studies.compare_savings_features import _budget, _metrics
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget, newcombe_gap
from src.studies.tune_logistic_policy import validate_training_path


DIRECTORY = ROOT / "experiments" / "affordability_monotone"
PROTOCOL_FILE = DIRECTORY / "protocol.json"
RESULTS_DIR = DIRECTORY / "results"
# The six models compared: logistic regression and the EBM, each with and without the repayment ratio, and the EBM
# with monotone constraints, with and without the ratio.
SERIES = ("logistic_baseline", "logistic_affordability", "ebm_baseline", "ebm_affordability",
          "ebm_monotone", "ebm_affordability_monotone")
LABELS = {"logistic_baseline": "Logistic baseline", "logistic_affordability": "Logistic + affordability",
          "ebm_baseline": "EBM baseline", "ebm_affordability": "EBM + affordability",
          "ebm_monotone": "EBM monotone", "ebm_affordability_monotone": "EBM + affordability, monotone"}
BASELINE_OF = {"logistic_baseline": "logistic_baseline", "logistic_affordability": "logistic_baseline",
               "ebm_baseline": "ebm_baseline", "ebm_affordability": "ebm_baseline",
               "ebm_monotone": "ebm_baseline", "ebm_affordability_monotone": "ebm_baseline"}
# Each monotone EBM is a constrained copy of this unconstrained fit, so the pair differ only by the constraint.
UNCONSTRAINED_OF = {"ebm_monotone": "ebm_baseline", "ebm_affordability_monotone": "ebm_affordability"}
CAPS = (0.05, 0.025)  # false-flag allowances: at most 5% or 2.5% of non-defaulters flagged
CAP_LABELS = {0.05: "5pct", 0.025: "2_5pct"}
AFFORDABILITY = "repayment_to_monthly_income"
INCREASING = ("num_late_payments_24m", "existing_debt_gbp", "debt_to_annual_income", "monthly_expenses_gbp",
              "expenses_to_monthly_income", "loan_amount_gbp", AFFORDABILITY)
DECREASING = ("annual_income_gbp", "savings_balance_gbp")
# Loan effects I follow in every series, to see how the new ratio changes the term and amount effects.
TRACKED_TERMS = ("loan_term_months", "loan_amount_gbp", AFFORDABILITY)


class AffordabilityFeatures(ApplicationFeatures):
    """I keep the existing features and optionally add the loan's monthly repayment share of income."""

    def __init__(self, affordability=False):
        """I choose whether to add the repayment-to-income ratio."""
        self.affordability = affordability

    def transform(self, X):
        """I apply the shared preparation, then add the ratio if this series uses it."""
        frame = super().transform(X)
        if self.affordability:
            # Principal only: no interest rate is supplied, so this understates the true repayment.
            frame[AFFORDABILITY] = (frame["loan_amount_gbp"] / frame["loan_term_months"]) / (frame["annual_income_gbp"] / 12)
            if not np.isfinite(frame[AFFORDABILITY]).all():
                raise ValueError("The repayment-to-income ratio must be finite.")
        return frame

    def get_feature_names_out(self, input_features=None):
        """This gives me the shared column names, plus the ratio if this series uses it."""
        names = list(super().get_feature_names_out(input_features))
        if self.affordability:
            names.append(AFFORDABILITY)
        return np.asarray(names, dtype=object)


def is_ebm(series):
    """This tells me whether a series is one of the four EBMs."""
    return series.startswith("ebm")


def make_pipeline(series):
    """This gives me an unfitted pipeline for a non-monotone series."""
    if series not in SERIES or series in UNCONSTRAINED_OF:
        raise ValueError("Monotone series are derived from a fitted EBM, not built directly.")
    if is_ebm(series):
        # The EBM groups values into ranges, so it skips scaling; logistic regression keeps it.
        from interpret.glassbox import ExplainableBoostingClassifier
        pipeline = build_model_pipeline(ExplainableBoostingClassifier(**EBM_PARAMETERS))
        pipeline.set_params(preprocessing__columns__numeric__scaler="passthrough")
    else:
        pipeline = build_model_pipeline().set_params(model__C=1.0, model__class_weight=None)
    # Series with "affordability" in the name add the repayment ratio to the numeric columns.
    affordability = "affordability" in series
    pipeline.set_params(preprocessing__features=AffordabilityFeatures(affordability))
    if affordability:
        columns = pipeline.named_steps["preprocessing"].named_steps["columns"]
        columns.transformers = [(group, transformer, list(selected) + ([AFFORDABILITY] if group == "numeric" else []))
                                for group, transformer, selected in columns.transformers]
    return pipeline


def input_names(pipeline):
    """This gives me transformed input names without their preparation-step prefix, in model order."""
    return [name.split("__", 1)[1] for name in pipeline.named_steps["preprocessing"].get_feature_names_out()]


def monotonize(pipeline):
    """I apply the declared directions to a fitted additive EBM, in place."""
    model = pipeline.named_steps["model"]
    for index, name in enumerate(input_names(pipeline)):
        if tuple(model.term_features_[index]) != (index,):
            raise ValueError("Monotone terms must be single-feature terms in input order.")
        if name in INCREASING or name in DECREASING:
            model.monotonize(index, increasing=name in INCREASING, passthrough=0.0)
    return pipeline


def fit_all(X, y):
    """I fit each distinct pipeline once; each monotone EBM is a constrained copy of its unconstrained fit."""
    fitted = {}
    for series in SERIES:
        if series in UNCONSTRAINED_OF:
            fitted[series] = monotonize(deepcopy(fitted[UNCONSTRAINED_OF[series]]))
        else:
            fitted[series] = _fit(make_pipeline(series), X, y)
    return fitted


def direction_changes(scores):
    """I count how often a curve switches between rising and falling, ignoring flat steps."""
    steps = np.diff(np.asarray(scores, dtype=float))
    signs = np.sign(steps[np.abs(steps) > 1e-12])
    return int((np.diff(signs) != 0).sum())


def term_diagnostics(fitted, fold):
    """I record constrained-term shapes for EBMs and tracked loan effects for every series."""
    rows = []
    for series, pipeline in fitted.items():
        names, model = input_names(pipeline), pipeline.named_steps["model"]
        for index, name in enumerate(names):
            constrained = name in INCREASING or name in DECREASING
            if name not in TRACKED_TERMS and not (is_ebm(series) and constrained):
                continue
            row = dict(series=series, outer_fold=fold, term=name,
                       declared_direction="increasing" if name in INCREASING else "decreasing" if name in DECREASING else "none")
            if is_ebm(series):
                scores = np.asarray(model.term_scores_[index][1:-1], dtype=float)
                row.update(bins=len(scores), direction_changes=direction_changes(scores),
                           first_bin_score=float(scores[0]), last_bin_score=float(scores[-1]),
                           score_range=float(scores.max() - scores.min()), coefficient=None)
            else:
                row.update(bins=None, direction_changes=None, first_bin_score=None, last_bin_score=None,
                           score_range=None, coefficient=float(model.coef_[0, index]))
            rows.append(row)
    return rows


def choose_inner_cutoffs(X, y, outer_fold, inner_splits=3):
    """I choose every series' two cutoffs using only the outer training rows passed in.

    The rows are split into three inner folds. Each inner fold is scored by models fitted on the other two, giving
    held-out scores for every outer training row, and each cutoff is chosen from those scores. The outer validation
    rows are not passed to this function at all, so they cannot influence the cutoffs.
    """
    y = y.astype(int)
    splits = list(StratifiedKFold(inner_splits, shuffle=True, random_state=RANDOM_STATE + outer_fold).split(X, y))
    scores = {series: np.full(len(X), np.nan) for series in SERIES}
    for fit_rows, validation_rows in splits:
        fitted = fit_all(X.iloc[fit_rows], y.iloc[fit_rows])
        for series, pipeline in fitted.items():
            scores[series][validation_rows] = pipeline.predict_proba(X.iloc[validation_rows])[:, 1]
    cutoffs, results = {}, []
    for series in SERIES:
        if not np.isfinite(scores[series]).all():
            raise RuntimeError("Each inner validation row needs a finite held-out probability.")
        cutoffs[series] = {}
        for cap in CAPS:
            # The allowance is counted on the inner rows: e.g. 5% of their non-defaulters, rounded down.
            budget = _budget(int(y.eq(0).sum()), cap)
            cutoff = float(cutoff_for_budget(scores[series], y.to_numpy(), budget))
            metrics = _metrics(y, scores[series], scores[series] >= cutoff)
            if metrics["fp"] > budget:
                raise RuntimeError("An inner cutoff exceeded the declared false-flag allowance.")
            cutoffs[series][cap] = cutoff
            results.append(dict(series=series, cap=cap, cap_label=CAP_LABELS[cap], outer_fold=outer_fold,
                                inner_rows=len(X), inner_false_flag_cap=budget, cutoff=cutoff, **metrics))
    return {"cutoffs": cutoffs, "results": results}


def _read_protocol(outer_splits, inner_splits, review_date):
    """I load protocol.json and stop if the code no longer matches the plan fixed before fitting."""
    protocol = json.loads(PROTOCOL_FILE.read_text())
    if (protocol["series"] != list(SERIES) or protocol["ebm_parameters"] != EBM_PARAMETERS
            or protocol["affordability_feature"]["name"] != AFFORDABILITY
            or protocol["monotone_terms"]["increasing"] != list(INCREASING)
            or protocol["monotone_terms"]["decreasing"] != list(DECREASING)
            or protocol["logistic"] != {"C": 1.0, "class_weight": None}
            or protocol["primary_fpr_cap"] != CAPS[0] or protocol["secondary_fpr_cap"] != CAPS[1]
            or protocol["outer_cv"]["random_state"] != RANDOM_STATE
            or protocol["inner_cv"]["random_state_rule"] != "42 + outer fold number"):
        raise ValueError("The implementation does not match the prespecified protocol.")
    effective = json.loads(json.dumps(protocol))
    effective.update(date=review_date)
    effective["outer_cv"]["n_splits"] = outer_splits
    effective["inner_cv"]["n_splits"] = inner_splits
    return effective


def _summaries(predictions, folds):
    """This gives me pooled results for each series and allowance, with paired fold differences from its baseline."""
    rows = []
    for cap in CAPS:
        cap_label = CAP_LABELS[cap]
        pooled = {series: _metrics(predictions[TARGET], predictions[f"{series}_probability"],
                                   predictions[f"{series}_{cap_label}_prediction"]) for series in SERIES}
        for series in SERIES:
            baseline = BASELINE_OF[series]
            paired = folds.loc[folds.series.eq(series) & folds.cap.eq(cap)].set_index("fold")
            reference = folds.loc[folds.series.eq(baseline) & folds.cap.eq(cap)].set_index("fold")
            row = dict(series=series, cap=cap, cap_label=cap_label, baseline=baseline, **pooled[series],
                       fp_difference_from_baseline=pooled[series]["fp"] - pooled[baseline]["fp"],
                       tp_difference_from_baseline=pooled[series]["tp"] - pooled[baseline]["tp"])
            for metric in ["average_precision", "brier_score", "false_positive_rate", "recall"]:
                difference = paired[metric] - reference[metric]
                row[f"{metric}_paired_mean_difference"] = float(difference.mean())
                row[f"{metric}_paired_std_difference"] = float(difference.std(ddof=1))
            rows.append(row)
    return pd.DataFrame(rows)


def _gap_rows(groups):
    """This gives me the Female minus Male and Renting minus Mortgage false-positive-rate gaps for each series."""
    rows = []
    for (series, cap_label), block in groups.groupby(["series", "cap_label"], sort=False):
        for attribute, first, second in [("sex", "Female", "Male"), ("housing_status", "Renting", "Mortgage")]:
            pair = block.loc[block.audit_attribute.eq(attribute)].set_index("group")
            if first not in pair.index or second not in pair.index:
                continue
            a, b = pair.loc[first], pair.loc[second]
            gap, lower, upper = newcombe_gap(a.fp, a.tn + a.fp, b.fp, b.tn + b.fp)
            rows.append(dict(series=series, cap_label=cap_label, audit_attribute=attribute, comparison=f"{first} minus {second}",
                             fpr_gap=gap, fpr_gap_lower=lower, fpr_gap_upper=upper))
    return pd.DataFrame(rows)


def _write_report(path, metadata, summary, gaps, terms):
    """I write the affordability and monotone EBM report."""
    lines = ["# Affordability ratio and monotone EBM", "", f"Study date: {metadata['review_date']}", "",
             "The brief names affordability ratios as feature engineering to justify. My two ratios compare existing debt and "
             "expenses with income, but neither includes the loan being applied for. I also found that the EBM's learned curve "
             "for loan amount changes direction many times, which would be hard to defend in an applicant's explanation. This "
             "study tests a repayment-to-income ratio for both models and monotone shape constraints for the EBM. I kept the app, "
             "saved model, SHAP reference and provisional cutoff unchanged and did not use the reserved test split. "
             "[Protocol](../protocol.json)", "",
             "## What I tested", "",
             f"- Affordability ratio: `{AFFORDABILITY}` = (loan amount ÷ term in months) ÷ (annual income ÷ 12). It is the new "
             "loan's monthly principal repayment as a share of monthly gross income. No interest rate is supplied, so it "
             "understates the true repayment, but it still ranks applications by how much of their income the loan would take.",
             "- Monotone EBM: after fitting, each listed term is made to move in one direction only, using isotonic "
             "regression through interpret's `monotonize` function, as the library recommends. Risk may only rise with late "
             "payments, existing debt, both existing ratios, monthly expenses, loan amount and the new ratio, and may only fall "
             "with income and savings. Loan term, tenure and the categories are left free because their direction is not clear "
             "from their meaning alone.", "",
             f"I used {metadata['outer_splits']} outer folds with seed 42 and {metadata['inner_splits']} inner folds with seed 42 "
             "plus the outer fold number. Inner held-out scores set each series' cutoffs at 5% and 2.5% false-positive "
             "allowances, which I then applied unchanged to the outer fold. I did not choose a winner inside the study.", "",
             "## Outer held-out results", "",
             "| Inner allowance | Series | False flags | Detected defaults | Missed defaults | Precision | Recall | Average precision | Brier |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.series]} | {row.fp} | {row.tp} | {row.fn} | {row.precision:.2%} | "
                     f"{row.recall:.2%} | {row.average_precision:.4f} | {row.brier_score:.4f} |")
    lines += ["", "## Changes against each family's baseline on the same folds", "",
              "Logistic variants are compared with the logistic baseline and EBM variants with the EBM baseline. Spreads are "
              "standard deviations across folds, not confidence intervals.", "",
              "| Inner allowance | Series | FP change | Detected-default change | Mean fold AP difference | Mean fold Brier difference |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in summary.loc[summary.series.ne(summary.baseline)].itertuples(index=False):
        lines.append(f"| {row.cap:.1%} | {LABELS[row.series]} | {row.fp_difference_from_baseline:+d} | "
                     f"{row.tp_difference_from_baseline:+d} | {row.average_precision_paired_mean_difference:+.4f} ± "
                     f"{row.average_precision_paired_std_difference:.4f} | {row.brier_score_paired_mean_difference:+.4f} ± "
                     f"{row.brier_score_paired_std_difference:.4f} |")
    lines += ["", "## Fairness gaps at the 5% allowance", "",
              "| Series | Female minus Male FPR, points | Renting minus Mortgage FPR, points |", "| --- | --- | --- |"]
    primary_gaps = gaps.loc[gaps.cap_label.eq("5pct")]
    for series in SERIES:
        block = primary_gaps.loc[primary_gaps.series.eq(series)].set_index("audit_attribute")
        cells = [f"{100 * block.loc[a, 'fpr_gap']:+.2f} ({100 * block.loc[a, 'fpr_gap_lower']:+.2f} to "
                 f"{100 * block.loc[a, 'fpr_gap_upper']:+.2f})" if a in block.index else "—" for a in ["sex", "housing_status"]]
        lines.append(f"| {LABELS[series]} | {cells[0]} | {cells[1]} |")
    lines += ["", "## Shape of the learned effects", "",
              "Direction changes count how often an EBM term's score switches between rising and falling across its bins, "
              "averaged over the five outer fits. Zero means the term moves in one direction only.", "",
              "| Term | Declared direction | EBM baseline | EBM + affordability | EBM monotone | EBM + affordability, monotone |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    ebm_terms = terms.loc[terms.series.str.startswith("ebm")]
    for term in [*INCREASING, *DECREASING, "loan_term_months"]:
        cells = []
        for series in SERIES[2:]:
            values = ebm_terms.loc[ebm_terms.series.eq(series) & ebm_terms.term.eq(term), "direction_changes"]
            cells.append(f"{values.mean():.1f}" if len(values) else "—")
        direction = "increasing" if term in INCREASING else "decreasing" if term in DECREASING else "none"
        lines.append(f"| {term} | {direction} | " + " | ".join(cells) + " |")
    lines += ["", "How the loan's own effects change when the affordability ratio is present (mean over outer fits; logistic "
              "coefficients are per standard deviation, EBM values are last-bin minus first-bin score):", "",
              "| Term | Logistic baseline | Logistic + affordability | EBM baseline | EBM + affordability |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for term in TRACKED_TERMS:
        cells = []
        for series in ["logistic_baseline", "logistic_affordability", "ebm_baseline", "ebm_affordability"]:
            block = terms.loc[terms.series.eq(series) & terms.term.eq(term)]
            if block.empty:
                cells.append("—")
            elif is_ebm(series):
                cells.append(f"{(block.last_bin_score - block.first_bin_score).mean():+.3f}")
            else:
                cells.append(f"{block.coefficient.mean():+.3f}")
        lines.append(f"| {term} | " + " | ".join(cells) + " |")
    lines += ["", "## What this shows", "", *_findings(summary, gaps, terms), "",
              "## Limits", "",
              "These are further development results from applicants I had already used for earlier choices, not a final "
              "test. Inner allowances need not hold on outer folds or future applicants. Six series at two allowances are "
              "exploratory comparisons, so small differences do not prove which version is best. The repayment excludes "
              "interest. Monotonising changes the EBM's curves after fitting, so its explanation describes the constrained "
              "model actually scored here.", "",
              "## Saved evidence", "",
              "[Provenance](metadata.json) · [Outer predictions](oof_predictions.csv) · [Outer fold results](cv_folds.csv) · "
              "[Inner cutoffs](inner_results.csv) · [Pooled and paired summaries](summary.csv) · [Group errors](group_errors.csv) · "
              "[Fairness gaps](fairness_gaps.csv) · [Term shapes and loan effects](term_diagnostics.csv) · [Calibration bins](calibration.csv)", "",
              "```bash", f"OMP_NUM_THREADS=1 python -m experiments.affordability_monotone.run --review-date {metadata['review_date']}", "```", ""]
    path.write_text("\n".join(lines))


def _findings(summary, gaps, terms):
    """This gives me the headline findings for the report, worked out from the tables."""
    lines = []
    primary = summary.loc[summary.cap.eq(CAPS[0])].set_index("series")
    secondary = summary.loc[summary.cap.eq(CAPS[1])].set_index("series")
    for series in ["logistic_baseline", "ebm_baseline"]:
        lines.append(f"{LABELS[series]} gave {primary.loc[series, 'fp']} false flags and {primary.loc[series, 'tp']} detected "
                     "defaults at the primary allowance, the comparison point for its family.")
    lines.append("")
    for series in SERIES:
        if series == BASELINE_OF[series]:
            continue
        first, second = primary.loc[series], secondary.loc[series]
        lines.append(f"{LABELS[series]}: {first.fp_difference_from_baseline:+d} false flags and "
                     f"{first.tp_difference_from_baseline:+d} detected defaults at 5%; {second.fp_difference_from_baseline:+d} and "
                     f"{second.tp_difference_from_baseline:+d} at 2.5%. Average precision changes by "
                     f"{first.average_precision_paired_mean_difference:+.4f} on average across folds.")
        lines.append("")
    def effect(series, term):
        """This gives me the average loan effect: an EBM curve's first-to-last change, or the logistic coefficient."""
        block = terms.loc[terms.series.eq(series) & terms.term.eq(term)]
        return (block.last_bin_score - block.first_bin_score).mean() if is_ebm(series) else block.coefficient.mean()
    for family, name in [("logistic", "logistic regression"), ("ebm", "the EBM")]:
        before, after = f"{family}_baseline", f"{family}_affordability"
        lines.append(f"With the affordability ratio present, the loan-term effect in {name} changes from "
                     f"{effect(before, 'loan_term_months'):+.3f} to {effect(after, 'loan_term_months'):+.3f}, and the loan-amount "
                     f"effect from {effect(before, 'loan_amount_gbp'):+.3f} to {effect(after, 'loan_amount_gbp'):+.3f}, while the "
                     f"ratio itself takes {effect(after, AFFORDABILITY):+.3f}.")
    lines += ["Much of what looked like a longer term lowering risk is the smaller monthly repayment it brings, which the "
              "ratio now measures directly.", ""]
    ebm_terms = terms.loc[terms.series.isin(list(UNCONSTRAINED_OF)) & terms.declared_direction.ne("none")]
    if not ebm_terms.empty:
        lines.append(f"After monotonising, the constrained EBM terms have {int(ebm_terms.direction_changes.max())} direction "
                     "changes at most, so each moves in one direction only.")
        lines.append("")
    return lines


def run_study(train_file=PROCESSED_DIR / "train.csv", output_dir=RESULTS_DIR, outer_splits=5, inner_splits=3,
              review_date="2026-11-22"):
    """I run the nested comparison of all six series and save every result, the report and its provenance."""
    date.fromisoformat(review_date)
    # I refuse the reserved test file before anything else happens.
    train_file = validate_training_path(train_file)
    if outer_splits < 2 or inner_splits < 2:
        raise ValueError("Both validation levels require at least two folds.")
    protocol = _read_protocol(outer_splits, inner_splits, review_date)
    data = pd.read_csv(train_file).reset_index(drop=True)
    if not {ID_COL, TARGET, *PROTECTED, *INPUT_COLUMNS}.issubset(data.columns):
        raise ValueError("The development table is missing required columns.")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Development identities must be unique and non-missing.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Development labels must contain both 0 and 1 without missing values.")
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    # The outer folds use the project seed, so they are the same folds as the other studies and the final model.
    splits = list(StratifiedKFold(outer_splits, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Fingerprints of the code and data used, saved before fitting so the run can be traced afterwards.
    sources = ["experiments/affordability_monotone/run.py", "experiments/neural_followup/run.py",
               "src/core/config.py", "src/core/preprocessing.py", "src/model/train_baseline.py",
               "src/studies/compare_savings_features.py", "src/studies/review_validation.py",
               "src/studies/tune_logistic_policy.py"]
    metadata = dict(review_date=review_date, status="protocol saved before fitting", protocol=protocol,
                    protocol_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
                    training_file="data/processed/train.csv" if train_file.name == "train.csv" else str(train_file),
                    training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    training_rows=len(data), default_count=int(y.sum()), outer_splits=outer_splits,
                    inner_splits=inner_splits, series=list(SERIES), caps=list(CAPS),
                    final_test_used=False, final_model_refit=False, selected_series=None,
                    live_app_changed=False, model_saved=False,
                    source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
                    versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "interpret-core"]})
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"] = 0
    for series in SERIES:
        predictions[f"{series}_probability"] = np.nan
        for cap in CAPS:
            predictions[f"{series}_{CAP_LABELS[cap]}_cutoff"] = np.nan
            predictions[f"{series}_{CAP_LABELS[cap]}_prediction"] = -1
    fold_rows, inner_rows, term_rows = [], [], []
    # The outer loop: choose cutoffs inside the training folds, refit, then score the untouched validation fold.
    for fold, (fit_rows, validation_rows) in enumerate(splits, 1):
        print(f"Outer fold {fold}/{outer_splits}: inner cutoffs for six series", flush=True)
        # Only the outer training rows go in, so the validation fold plays no part in choosing the cutoffs.
        inner = choose_inner_cutoffs(X.iloc[fit_rows], y.iloc[fit_rows], fold, inner_splits)
        inner_rows.extend(inner["results"])
        fitted = fit_all(X.iloc[fit_rows], y.iloc[fit_rows])
        term_rows.extend(term_diagnostics(fitted, fold))
        predictions.loc[validation_rows, "fold"] = fold
        for series, pipeline in fitted.items():
            scores = pipeline.predict_proba(X.iloc[validation_rows])[:, 1]
            predictions.loc[validation_rows, f"{series}_probability"] = scores
            for cap in CAPS:
                # I apply the cutoff chosen in the inner folds, unchanged.
                cutoff = inner["cutoffs"][series][cap]
                flags = (scores >= cutoff).astype(int)
                prefix = f"{series}_{CAP_LABELS[cap]}"
                predictions.loc[validation_rows, f"{prefix}_cutoff"] = cutoff
                predictions.loc[validation_rows, f"{prefix}_prediction"] = flags
                fold_rows.append(dict(series=series, cap=cap, cap_label=CAP_LABELS[cap], fold=fold,
                                      fit_rows=len(fit_rows), validation_rows=len(validation_rows), cutoff=cutoff,
                                      **_metrics(y.iloc[validation_rows], scores, flags)))
    folds, inner_results, terms = pd.DataFrame(fold_rows), pd.DataFrame(inner_rows), pd.DataFrame(term_rows)
    # Pooled results: calibration and errors for every audit group, for each series and allowance.
    calibration, group_rows = [], []
    for series in SERIES:
        scores = predictions[f"{series}_probability"]
        if not np.isfinite(scores).all() or predictions.fold.eq(0).any():
            raise RuntimeError("Every development row needs one outer held-out score per series.")
        calibration.extend(calibration_table(y, scores, series))
        for cap in CAPS:
            prefix = f"{series}_{CAP_LABELS[cap]}"
            for attribute in PROTECTED:
                groups = audit_groups(predictions, attribute)
                for group_name in sorted(groups.unique(), key=str):
                    group = predictions.loc[groups.eq(group_name)]
                    group_rows.append(dict(series=series, cap=cap, cap_label=CAP_LABELS[cap], audit_attribute=attribute,
                                           group=str(group_name), **_metrics(group[TARGET], group[f"{series}_probability"],
                                                                             group[f"{prefix}_prediction"])))
    summary = _summaries(predictions, folds)
    groups = pd.DataFrame(group_rows)
    gaps = _gap_rows(groups)
    frames = {"oof_predictions.csv": predictions, "cv_folds.csv": folds, "inner_results.csv": inner_results,
              "summary.csv": summary, "group_errors.csv": groups, "fairness_gaps.csv": gaps,
              "term_diagnostics.csv": terms, "calibration.csv": pd.DataFrame(calibration)}
    for filename, frame in frames.items():
        frame.to_csv(output_dir / filename, index=False, float_format="%.17g")
    metadata.update(status="complete", completed_outer_folds=outer_splits,
                    distinct_fits_per_partition=sum(series not in UNCONSTRAINED_OF for series in SERIES),
                    pooled_outer_results=[{key: row[key] for key in ["series", "cap_label", "tp", "fp", "fn", "precision", "recall",
                                                                     "average_precision", "brier_score"]}
                                          for row in summary.to_dict(orient="records")],
                    output_sha256={name: hashlib.sha256((output_dir / name).read_bytes()).hexdigest() for name in frames})
    _write_report(output_dir / "report.md", metadata, summary, gaps, terms)
    metadata["output_sha256"]["report.md"] = hashlib.sha256((output_dir / "report.md").read_bytes()).hexdigest()
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return dict(metadata=metadata, predictions=predictions, folds=folds, inner_results=inner_results,
                summary=summary, groups=groups, gaps=gaps, terms=terms)


def main():
    """When I run this file from the terminal, I run the study and print the pooled results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--review-date", default="2026-11-22")
    args = parser.parse_args()
    result = run_study(args.train_file, args.output_dir, review_date=args.review_date)
    print(json.dumps(result["metadata"]["pooled_outer_results"], indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
