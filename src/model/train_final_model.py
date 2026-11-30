"""I choose the selected model's cutoff from held-out predictions, then fit and save it on all development records.

The steps are:
1. Five-fold cross-validation: each development applicant is scored by a model fitted without them.
2. The cutoff is the lowest score that flags no more than 5% of the non-defaulters in those held-out scores.
3. The model is fitted on all 4,800 records, checked against my interpretability test and saved, with four seed
   refits for the reason-stability check.
4. The cutoff policy records a fingerprint of both model files, so the app refuses a mismatched cutoff.
This command does not read the reserved test split. It refuses existing outputs, so a later
development run cannot replace the artifacts associated with an earlier evaluation.
Use --model-path and --report-dir to choose fresh output locations for another version.
"""

import argparse
from datetime import date, datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import INPUT_COLUMNS, select_model_inputs
from src.model.final_model import (
    AFFORDABILITY, DECREASING, EBM_PARAMETERS, INCREASING, MODEL_PATH, SEED_MODELS_PATH, STABILITY_SEEDS,
    check_constraint, fit_final,
)
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget, newcombe_gap, wilson_interval
from src.studies.tune_logistic_policy import validate_training_path


REPORT_DIR = ROOT / "reports" / "14_final_model"
EXPERIMENT_DIR = ROOT / "experiments" / "affordability_monotone" / "results"
LOGISTIC_POLICY = ROOT / "reports" / "06_false_flags" / "false_flag_policy.json"
ALLOWANCE = 0.05  # flag no more than 5% of development non-defaulters
MIN_CLASS = 50  # Fewer defaults or non-defaults than this marks a group as small.


def validate_output_paths(report_dir, model_path):
    """Resolve output aliases and refuse occupied or conflicting destinations before fitting."""
    requested_report = Path(report_dir).expanduser()
    requested_model = Path(model_path).expanduser()
    report_dir = requested_report.resolve()
    model_path = requested_model.resolve()
    seed_path = (model_path.parent / SEED_MODELS_PATH.name).resolve()
    occupied = []
    for requested, resolved in [(requested_model, model_path),
                                (model_path.parent / SEED_MODELS_PATH.name, seed_path)]:
        if requested.exists() or requested.is_symlink() or resolved.exists():
            occupied.append(str(requested))
    if requested_report.is_symlink() and not requested_report.exists():
        occupied.append(str(requested_report))
    elif report_dir.exists() and (not report_dir.is_dir() or any(report_dir.iterdir())):
        occupied.append(str(requested_report))
    for folder in [model_path.parent, report_dir.parent]:
        for parent in [folder, *folder.parents]:
            if parent.exists() and not parent.is_dir():
                occupied.append(str(parent))
    if occupied:
        raise FileExistsError("Training outputs already exist: " + ", ".join(occupied)
                              + ". Choose fresh --model-path and --report-dir locations; existing results are preserved.")
    report_files = [report_dir / name for name in [
        "final_model_oof_predictions.csv", "final_model_groups.csv", "final_model_policy.json",
        "final_model_metadata.json", "final_model.md",
    ]]
    output_files = [model_path, seed_path, *report_files]
    if (len(set(output_files)) != len(output_files)
            or any(path == report_dir or path in report_dir.parents for path in [model_path, seed_path])):
        raise ValueError("Training output paths conflict. Choose fresh, distinct model, seed and report-file locations.")
    return report_dir, model_path, seed_path


def resolve_review_date(review_date=None):
    """Use an explicit ISO date, or today's date in the project's UK time zone."""
    if review_date is None:
        return datetime.now(ZoneInfo("Europe/London")).date().isoformat()
    return date.fromisoformat(review_date).isoformat()


def evaluation_history_text(completed):
    """Distinguish this development run from an already completed reserved evaluation."""
    if completed:
        return ("A completed reserved evaluation is already recorded in reports/19_final_test/evaluation_completed.json. "
                "Its results belong to the frozen version identified there. This run is subsequent development; "
                "it does not inherit that evaluation. The original reserved sample must not be reused and described "
                "as an untouched final test.")
    return ("No completed reserved-evaluation marker was found in this project copy. That absence does not establish "
            "that the reserved sample is untouched. This run does not perform a final predictive evaluation; "
            "the intended version must be frozen and suitable independent data confirmed before one is undertaken.")


def completed_reserved_evaluation_recorded():
    """Check the completion marker without opening the reserved data or its results."""
    return (ROOT / "reports" / "19_final_test" / "evaluation_completed.json").is_file()


def held_out_predictions(X, y, folds=5):
    """I score every development record with a model fitted without it, using the project's usual folds."""
    scores, fold_ids = np.full(len(X), np.nan), np.zeros(len(X), dtype=int)
    # Stratified folds keep the default rate the same in each fold; the seed matches every other study.
    splits = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE).split(X, y)
    for fold, (fit_rows, check_rows) in enumerate(splits, 1):
        # A fresh pipeline is fitted on the other four folds only, so the fill values and curves never see check_rows.
        model = fit_final(X.iloc[fit_rows], y.iloc[fit_rows])
        scores[check_rows] = model.predict_proba(X.iloc[check_rows])[:, 1]
        fold_ids[check_rows] = fold
    # Every record must have been in exactly one checking fold.
    if not np.isfinite(scores).all():
        raise RuntimeError("Every development record needs one held-out score.")
    return scores, fold_ids


def counts(labels, flags):
    """This gives me the confusion matrix and the rates I report, from labels (1 = default) and flags (True =
    declined)."""
    labels, flags = np.asarray(labels), np.asarray(flags, dtype=bool)
    tp, fp = int((flags & (labels == 1)).sum()), int((flags & (labels == 0)).sum())
    fn, tn = int((~flags & (labels == 1)).sum()), int((~flags & (labels == 0)).sum())
    defaults, non_defaults = tp + fn, fp + tn
    return dict(applicants=len(labels), defaults=defaults, non_defaults=non_defaults, tp=tp, fp=fp, fn=fn, tn=tn,
                declined=tp + fp, decline_rate=(tp + fp) / len(labels) if len(labels) else None,
                default_rate=defaults / len(labels) if len(labels) else None,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / defaults if defaults else None,
                false_positive_rate=fp / non_defaults if non_defaults else None,
                false_negative_rate=fn / defaults if defaults else None)


def group_table(data, flags):
    """This gives me size, default rate, decline rate and both error rates, with Wilson ranges, for every audit
    group."""
    rows = []
    for attribute in PROTECTED:
        groups = audit_groups(data, attribute)
        for name in sorted(groups.unique(), key=str):
            members = groups.eq(name).to_numpy()
            row = dict(audit_attribute=attribute, group=str(name), **counts(data[TARGET].to_numpy()[members], flags[members]))
            row["fpr_lower"], row["fpr_upper"] = wilson_interval(row["fp"], row["non_defaults"])
            row["fnr_lower"], row["fnr_upper"] = wilson_interval(row["fn"], row["defaults"])
            # Fewer than 50 defaults or non-defaults makes a group's rates too uncertain to compare confidently.
            row["small_group"] = bool(row["defaults"] < MIN_CLASS or row["non_defaults"] < MIN_CLASS)
            rows.append(row)
    return pd.DataFrame(rows)


def _experiment_check(ids, scores):
    """I compare these held-out scores with the nested study's saved outer predictions for the same model."""
    path = EXPERIMENT_DIR / "oof_predictions.csv"
    if not path.is_file():
        return None
    saved = pd.read_csv(path, usecols=[ID_COL, "ebm_affordability_monotone_probability"]).set_index(ID_COL)
    if set(saved.index) != set(ids):
        return None
    return float(np.abs(saved.loc[list(ids), "ebm_affordability_monotone_probability"].to_numpy() - scores).max())


def _comparison_evidence():
    """I summarise the nested study's constrained-against-unconstrained comparison for the report."""
    folds_path, summary_path, terms_path = (EXPERIMENT_DIR / name for name in ["cv_folds.csv", "summary.csv", "term_diagnostics.csv"])
    if not all(path.is_file() for path in [folds_path, summary_path, terms_path]):
        return None
    folds, summary, terms = pd.read_csv(folds_path), pd.read_csv(summary_path), pd.read_csv(terms_path)
    free, constrained = "ebm_affordability", "ebm_affordability_monotone"
    evidence = {}
    for cap in ["5pct", "2_5pct"]:
        pooled = summary.loc[summary.cap_label.eq(cap)].set_index("series")
        a = folds.loc[folds.series.eq(free) & folds.cap_label.eq(cap)].set_index("fold")
        b = folds.loc[folds.series.eq(constrained) & folds.cap_label.eq(cap)].set_index("fold")
        evidence[cap] = dict(
            free_fp=int(pooled.loc[free, "fp"]), free_tp=int(pooled.loc[free, "tp"]),
            constrained_fp=int(pooled.loc[constrained, "fp"]), constrained_tp=int(pooled.loc[constrained, "tp"]),
            fold_fp_difference_min=int((b.fp - a.fp).min()), fold_fp_difference_max=int((b.fp - a.fp).max()),
            fold_tp_difference_min=int((b.tp - a.tp).min()), fold_tp_difference_max=int((b.tp - a.tp).max()),
            mean_ap_difference=float((b.average_precision - a.average_precision).mean()),
            folds_with_lower_ap=int(((b.average_precision - a.average_precision) < 0).sum()))
    shapes = terms.loc[terms.series.eq(free) & terms.declared_direction.ne("none")].groupby("term").direction_changes.mean()
    evidence["free_direction_changes"] = {term: float(value) for term, value in shapes.sort_values(ascending=False).items()}
    return evidence


def _rate(value, lower=None, upper=None):
    """I format a rate as a percentage, with its range when one is given."""
    if value is None or pd.isna(value):
        return "—"
    return f"{value:.1%}" if lower is None else f"{value:.1%} ({lower:.1%}–{upper:.1%})"


def _write_report(path, meta, groups, training):
    """I write reports/14_final_model/final_model.md from the saved results."""
    s, lr, ev, at_half = meta["selected"], meta["logistic_candidate"], meta["constrained_vs_unconstrained"], meta["selected_at_50"]
    prior_evaluation = bool(meta.get("prior_reserved_evaluation_completed", False)) or completed_reserved_evaluation_recorded()
    lines = [
        "# Final model and cutoff", "", f"Review date: {meta['review_date']}", "",
        "I selected an additive Explainable Boosting Machine (EBM) with the repayment-to-income ratio and monotone shape "
        "constraints. This report records the constraint test, the cutoff, the held-out errors, what those errors mean and "
        "the group results for this model. All figures are development results. This training command does not read "
        "the reserved test split or produce a final-test estimate. "
        + evaluation_history_text(prior_evaluation), "",
        "## The model and the constraint it must pass", "",
        "My design constraint is intrinsic interpretability, stated as a test of the saved model:", "",
        "1. Every prediction is an intercept plus one contribution per transformed input, with no interaction terms.",
        "2. Risk can only rise with late payments, existing debt, the two existing ratios, monthly expenses, the loan amount "
        "and the repayment ratio, and can only fall with income and savings.",
        "3. The intercept plus the contributions reproduce the model's log-odds exactly, so the explanation is the calculation.", "",
        f"Result for the saved model: {meta['constraint']['terms']} terms, all single-input: "
        f"{'yes' if meta['constraint']['single_input_terms'] else 'no'}. Each of the "
        f"{len(meta['constraint']['monotone_terms'])} constrained terms follows its direction with "
        f"{max(t['direction_changes'] for t in meta['constraint']['monotone_terms'].values())} changes of direction. "
        f"Test passed: {'yes' if meta['constraint']['passed'] else 'no'}. Loan term, tenure and the categories are left "
        "free because their direction is not clear from their meaning alone. The EBM uses the shared preparation with "
        "unscaled numbers, because it groups each input into ranges.", ""]
    if ev:
        five, half = ev["5pct"], ev["2_5pct"]
        lines += [
            "## Why the constrained version rather than the unconstrained one", "",
            f"In the nested study, the unconstrained EBM with the ratio made {five['free_fp']} false flags and caught "
            f"{five['free_tp']} defaults at the 5% allowance; the constrained version made {five['constrained_fp']} and "
            f"caught {five['constrained_tp']}. At 2.5% the figures were {half['free_fp']} and {half['free_tp']} against "
            f"{half['constrained_fp']} and {half['constrained_tp']}. Fold by fold, the constrained version's false flags "
            f"differed by {five['fold_fp_difference_min']:+d} to {five['fold_fp_difference_max']:+d} at 5% and by "
            f"{half['fold_fp_difference_min']:+d} to {half['fold_fp_difference_max']:+d} at 2.5%, so the pooled difference "
            "is within the variation between folds and changes direction between allowances.", "",
            f"The constraint has a small but consistent cost in ranking: average precision was lower in "
            f"{five['folds_with_lower_ap']} of 5 folds, by {abs(five['mean_ap_difference']):.4f} on average. In return, every "
            "constrained effect moves in one defensible direction. Without the constraint, the curves changed direction on "
            "average " + ", ".join(f"{value:.0f} times for {term}" for term, value in list(ev["free_direction_changes"].items())[:4])
            + ". An applicant could then be told that borrowing less, or having lower expenses, raised their risk, and the "
            "suggested changes in the notice could point the wrong way. Where the difference between models is within "
            "fold-to-fold variation, I prefer the one whose logic can be stated as rules.", ""]
    lines += [
        "## The cutoff", "",
        f"I kept the rule used for the earlier candidate: flag no more than {ALLOWANCE:.0%} of development applicants "
        f"labelled as non-defaulting. With {s['non_defaults']:,} non-defaulters that allows {meta['false_flag_budget']} false "
        f"flags, which gives a cutoff of {meta['cutoff']:.4f} ({meta['cutoff']:.2%}) on the held-out scores. The scores come "
        "from five-fold cross-validation with the project's seed, each record scored by a model fitted without it."
        + (f" They match the nested study's saved outer predictions to within {meta['experiment_max_difference']:.1e}."
           if meta.get("experiment_max_difference") is not None else ""), "",
        "| Held-out result at the cutoff | Recorded default | Recorded no default | Total |",
        "| --- | ---: | ---: | ---: |",
        f"| Declined (flagged) | {s['tp']:,} caught defaults | {s['fp']:,} false flags | {s['declined']:,} |",
        f"| Approved | {s['fn']:,} missed defaults | {s['tn']:,} correctly approved | {s['fn'] + s['tn']:,} |",
        f"| Total | {s['defaults']:,} | {s['non_defaults']:,} | {s['applicants']:,} |", "",
        f"Precision is {s['precision']:.2%}, recall {s['recall']:.2%} and the false-positive rate {s['false_positive_rate']:.2%}. "
        f"Logistic regression's candidate cutoff, chosen by the same rule, caught {lr['tp']} defaults with {lr['fp']} false "
        f"flags and missed {lr['fn']}. At the same number of false flags the EBM catches {s['tp'] - lr['tp']} more defaults.", "",
        "## What the errors mean in practice", "",
        f"A false flag is a declined applicant labelled as having no default within 24 months. That label does not "
        f"establish full repayment or affordability. At this cutoff that is {s['fp']} of "
        f"{s['non_defaults']:,} non-defaulters, about {1000 * s['fp'] / s['applicants']:.0f} in every 1,000 applicants. "
        f"Together they asked to borrow £{meta['money']['false_flag_loans']:,.0f}. For them the decision means losing access "
        "to this credit, possibly turning to a more expensive lender, and a declined application that some lenders ask "
        "about. For the lender it is lost lending to good customers.", "",
        f"A missed default is an applicant who is approved and then defaults within two years: {s['fn']} of "
        f"{s['defaults']:,} defaulters, about {1000 * s['fn'] / s['applicants']:.0f} in every 1,000 applicants. They asked "
        f"for £{meta['money']['missed_default_loans']:,.0f} in total. The lender loses part of that money, and the applicant "
        "may experience arrears and a damaged credit file. Requested principal is exposure, not measured loss; "
        "the data do not provide loss given default or the financial cost of an incorrect decline.", "",
        f"Moving the cutoff changes the balance. At 50% this model would make {at_half['fp']} false flags and catch "
        f"{at_half['tp']} defaults, so my cutoff turns away {at_half['fp'] - s['fp']} fewer people who would repay but "
        f"misses {at_half['tp'] - s['tp']} more defaults. I put more weight on false flags because a wrongful decline "
        "falls on an applicant who did nothing wrong and is the decision the FCA asks the firm to explain. Applicants close "
        "to the cutoff should go to a person, because outcomes there are uncertain.", "",
        "## Results by group for this model", "",
        "Rates use the held-out predictions at the final cutoff. The decline rate is the share of the whole group flagged. "
        "False-positive rates are out of each group's non-defaulters and false-negative rates out of its defaulters; ranges are "
        f"95% Wilson intervals. Groups with fewer than {MIN_CLASS} defaults or non-defaults are marked with an asterisk.", "",
        "| Attribute | Group | Size | Default rate | Decline rate | False flags | False-positive rate | Missed defaults | False-negative rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for row in groups.itertuples(index=False):
        lines.append(f"| {row.audit_attribute} | {row.group}{'*' if row.small_group else ''} | {row.applicants:,} | "
                     f"{_rate(row.default_rate)} | {_rate(row.decline_rate)} | {row.fp}/{row.non_defaults} | "
                     f"{_rate(row.false_positive_rate, row.fpr_lower, row.fpr_upper)} | {row.fn}/{row.defaults} | "
                     f"{_rate(row.false_negative_rate, row.fnr_lower, row.fnr_upper)} |")
    gaps = meta["gaps"]
    lines += [
        "", f"The Female minus Male false-positive-rate gap is {100 * gaps['sex'][0]:+.2f} points "
        f"({100 * gaps['sex'][1]:+.2f} to {100 * gaps['sex'][2]:+.2f}). The Renting minus Mortgage gap is "
        f"{100 * gaps['housing'][0]:+.2f} points ({100 * gaps['housing'][1]:+.2f} to {100 * gaps['housing'][2]:+.2f}). "
        "I prioritise the false-positive rate because a false flag is a wrongful decline. The groups also differ in recorded "
        "default rate, and when that happens equal error rates and equally calibrated scores cannot generally hold together, "
        "so these gaps need a decided response rather than an expectation that they disappear.", "",
        "Limits: " + (f"the small groups ({', '.join(groups.loc[groups.small_group, 'group'])}) have uncertain rates; "
                      if groups.small_group.any() else "") + "the intervals hold the scores and "
        "cutoff fixed and are not adjusted for the number of comparisons; the cutoff was chosen on these same predictions; the "
        "data are synthetic, so they may carry bias from how they were generated; and leaving the audit attributes out of the "
        "model does not stop other inputs acting as proxies for them. The proxy check and my fairness response are in "
        "[the proxy check report](../16_proxy_fairness/proxy_fairness.md).", "",
        "## Validation status", "",
        evaluation_history_text(prior_evaluation), "",
        "The model, preprocessing, cut-off and application-decision policy need to be identified together. "
        "A changed version needs its own justified validation evidence. A development failure can illustrate the "
        "consequences of an error, with its prediction scope labelled separately from any full-development app score.", "",
        "## Saved evidence", "",
        "[Policy](final_model_policy.json) · [Held-out predictions](final_model_oof_predictions.csv) · "
        "[Results by group](final_model_groups.csv) · [Provenance](final_model_metadata.json)", "",
        "```bash", "OMP_NUM_THREADS=1 python -m src.model.train_final_model", "```", ""]
    path.write_text("\n".join(lines))


def run(train_file=PROCESSED_DIR / "train.csv", report_dir=REPORT_DIR, model_path=MODEL_PATH,
        review_date=None, folds=5):
    """I run the whole procedure and save the model, the seed refits, the cutoff policy and the report."""
    # I stop at once if someone points this at the reserved test file.
    train_file = validate_training_path(train_file)
    report_dir, model_path, seed_path = validate_output_paths(report_dir, model_path)
    review_date = resolve_review_date(review_date)
    prior_reserved_evaluation_completed = completed_reserved_evaluation_recorded()
    data = pd.read_csv(train_file)
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Development identities must be unique and non-missing.")
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    # Step 1: held-out scores for every development applicant.
    scores, fold_ids = held_out_predictions(X, y, folds)
    # Step 2: the cutoff. 5% of 3,574 non-defaulters, rounded down, allows 178 false flags.
    non_defaults = int(y.eq(0).sum())
    budget = non_defaults * 5 // 100
    cutoff = float(cutoff_for_budget(scores, y.to_numpy(), budget))
    flags = scores >= cutoff
    selected = counts(y, flags)
    if selected["fp"] > budget:
        raise RuntimeError("The cutoff exceeded the false-flag allowance.")
    # Group results and the two gaps I report (with Newcombe ranges) for the fairness section.
    groups = group_table(data, flags)
    by_group = groups.set_index(["audit_attribute", "group"])
    def gap(attribute, first, second):
        """This gives me the first group's false-positive rate minus the second's, with its Newcombe range."""
        a, b = by_group.loc[(attribute, first)], by_group.loc[(attribute, second)]
        return list(newcombe_gap(a.fp, a.non_defaults, b.fp, b.non_defaults))
    # Step 3: fit on all development records and refuse to save a model that fails the interpretability test.
    final = fit_final(X, y)
    constraint = check_constraint(final)
    if not constraint["passed"]:
        raise RuntimeError("The fitted model does not meet the stated interpretability test.")
    report_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, model_path)
    # Step 4: fingerprint the saved file so the app can tell if the model and cutoff ever get out of step.
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    # Refits with other seeds let the app show only the reasons every version agrees on.
    seed_models = {seed: fit_final(X, y, random_state=seed) for seed in STABILITY_SEEDS}
    if not all(check_constraint(model)["passed"] for model in seed_models.values()):
        raise RuntimeError("A seed refit does not meet the stated interpretability test.")
    joblib.dump(seed_models, seed_path)
    seed_sha = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    # I save the held-out predictions with the audit columns, so later fairness work fits no model of its own.
    predictions = data[[ID_COL, *PROTECTED, TARGET]].copy()
    predictions["fold"], predictions["probability"], predictions["flagged"] = fold_ids, scores, flags.astype(int)
    predictions.to_csv(report_dir / "final_model_oof_predictions.csv", index=False, float_format="%.17g")
    groups.to_csv(report_dir / "final_model_groups.csv", index=False, float_format="%.17g")
    # The earlier logistic candidate, for the like-for-like comparison in the report.
    logistic = json.loads(LOGISTIC_POLICY.read_text())["candidate"] if LOGISTIC_POLICY.is_file() else {}
    policy = dict(schema_version=1, review_date=review_date,
                  status="subsequent_development_model" if prior_reserved_evaluation_completed else "selected_development_model",
                  prior_reserved_evaluation_completed=prior_reserved_evaluation_completed,
                  model="ebm_affordability_monotone", model_file=str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path),
                  model_sha256=model_sha, seed_models_sha256=seed_sha, stability_seeds=list(STABILITY_SEEDS), cutoff=cutoff, false_positive_rate_cap=ALLOWANCE, false_flag_budget=budget,
                  selection_data="pooled held-out predictions from five stratified folds (seed 42)", test_set_used=False,
                  held_out=selected, training_rows=len(data), default_count=int(y.sum()), non_default_count=non_defaults)
    (report_dir / "final_model_policy.json").write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n")
    # The money at stake in each kind of error, from the requested loan amounts.
    training = data.assign(_flag=flags)
    meta = dict(
        review_date=review_date, cutoff=cutoff, false_flag_budget=budget, selected=selected,
        selected_at_50=counts(y, scores >= 0.5), logistic_candidate={k: logistic.get(k) for k in ["tp", "fp", "fn"]},
        experiment_max_difference=_experiment_check(data[ID_COL], scores) if folds == 5 else None,
        constrained_vs_unconstrained=_comparison_evidence(), constraint=constraint,
        money=dict(false_flag_loans=float(training.loc[training._flag & y.eq(0), "loan_amount_gbp"].sum()),
                   missed_default_loans=float(training.loc[~training._flag & y.eq(1), "loan_amount_gbp"].sum())),
        gaps=dict(sex=gap("sex", "Female", "Male"), housing=gap("housing_status", "Renting", "Mortgage")),
        ebm_parameters=EBM_PARAMETERS, increasing=list(INCREASING), decreasing=list(DECREASING), ratio=AFFORDABILITY,
        input_columns=INPUT_COLUMNS, protected_excluded=PROTECTED, final_test_used=False, folds=folds,
        prior_reserved_evaluation_completed=prior_reserved_evaluation_completed,
        model_file=policy["model_file"], model_sha256=model_sha,
        training_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((ROOT / "src" / name).read_bytes()).hexdigest()
                       for name in ["model/final_model.py", "model/train_final_model.py", "core/preprocessing.py", "core/config.py"]},
        versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn", "interpret-core"]})
    (report_dir / "final_model_metadata.json").write_text(json.dumps(meta, indent=2, sort_keys=True, default=float) + "\n")
    _write_report(report_dir / "final_model.md", meta, groups, training)
    return dict(policy=policy, meta=meta, groups=groups, predictions=predictions, model=final)


def main(argv=None):
    """When I run this file from the terminal, I run the training and print the cutoff and its held-out errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH,
                        help="Fresh model output path; a seed-model file is also written alongside it.")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR,
                        help="Fresh or empty directory for this version's report and policy.")
    parser.add_argument("--review-date", default=None,
                        help="Review date as YYYY-MM-DD; defaults to today in Europe/London.")
    args = parser.parse_args(argv)
    result = run(args.train_file, report_dir=args.report_dir, model_path=args.model_path, review_date=args.review_date)
    held = result["policy"]["held_out"]
    print(f"Cutoff {result['policy']['cutoff']:.6f}: {held['tp']} defaults caught, {held['fp']} false flags, {held['fn']} missed")


if __name__ == "__main__":
    main()
