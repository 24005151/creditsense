"""Three checks against the COM300 assessment guidance, on saved development scores only.

Run from the project root: python -m experiments.guidance_checks.run

1. Is the EBM's lead over logistic regression larger than fold-to-fold variation? (guidance step 4: prefer the simpler model if not)
2. What would the five audit attributes add if they were allowed into the model? (steps 2 and 7: include or exclude, argued)
3. Does a missing value tell you anything? (step 2: savings balance and years at current address)

Nothing is refitted, the reserved split is not read and the frozen cut-off is not changed. I adopt nothing from these checks.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision_rules.run import CUTOFF, FINAL_OOF, FOLLOWUP_OOF, TRAIN, merge_scores, sha
from experiments.operating_points.run import caught_within, false_flag_cap, frontier
from experiments.signal_checks.run import (TARGET, average_precision, fit_logit_with_offset, load_all_development,
                                           rank_gauss, score_metrics)

RESULTS = Path(__file__).parent / "results"
REFERENCE = "ebm_current"  # the frozen EBM's out-of-fold scores in the follow-up file
COMPARISONS = {"logistic_current": "logistic regression (current features)",
               "hist_monotone_cashflow": "gradient boosting, monotone, with cash-flow features",
               "forest_cashflow": "random forest, with cash-flow features",
               "mlp_seed_ensemble": "neural network, three-seed ensemble, with cash-flow features"}
ATTRIBUTES = {"age": ["age_years"], "sex": ["sex"], "marital status": ["marital_status"],
              "residency status": ["residency_status"], "housing status": ["housing_status"],
              "all five": ["age_years", "sex", "marital_status", "residency_status", "housing_status"]}
MISSING_FIELDS = ("savings_balance_gbp", "years_at_current_address")


def fold_scores(oof, candidate):
    """Average precision of one candidate in each outer fold."""
    rows = oof[oof.candidate == candidate]
    if rows.empty:
        raise ValueError(f"No saved scores for {candidate}.")
    return np.array([average_precision(g[TARGET].to_numpy(float), g.probability.to_numpy()) for _, g in rows.groupby("fold")])


def paired_fold_differences(oof, reference, others):
    """Reference minus each other candidate, fold by fold on the same folds."""
    base = fold_scores(oof, reference)
    rows = []
    for other in others:
        difference = base - fold_scores(oof, other)
        rows.append({"other": other, "mean_difference": float(difference.mean()), "sd_of_differences": float(difference.std(ddof=1)),
                     "folds_ahead": int((difference > 0).sum()), "folds": len(difference),
                     "fold_differences": " ".join(f"{value:+.4f}" for value in difference)})
    return pd.DataFrame(rows)


def attribute_block(data, columns):
    """Numeric design matrix for audit attributes: age as normal scores, categories as dummies with the first level dropped."""
    parts = []
    for column in columns:
        if column == "age_years":
            parts.append(rank_gauss(data[column]).reshape(-1, 1))
        else:
            parts.append(pd.get_dummies(data[column], drop_first=True).astype(float).to_numpy())
    return np.column_stack(parts)


def attribute_check(data, probability, folds):
    """A small logistic correction on the model's own out-of-fold log-odds, fitted on four folds and scored on the fifth."""
    label = data[TARGET].to_numpy(float)
    offset = np.log(probability / (1 - probability))
    non_defaults = int((label == 0).sum())
    cap_5, cap_1 = false_flag_cap(5.0, non_defaults), false_flag_cap(1.0, non_defaults)
    base = score_metrics(label, probability)

    def row(name, score, higher):
        metrics = score_metrics(label, score)
        return {"added_on_top_of_the_score": name, **metrics,
                "average_precision_change": metrics["average_precision"] - base["average_precision"],
                "roc_auc_change": metrics["roc_auc"] - base["roc_auc"], "brier_change": metrics["brier"] - base["brier"],
                "log_loss_change": metrics["log_loss"] - base["log_loss"], "folds_with_higher_ap": higher,
                "caught_at_5pct": caught_within(frontier(score, label), cap_5)[0],
                "caught_at_1pct": caught_within(frontier(score, label), cap_1)[0]}

    rows = [row("nothing (the model as it is)", probability, 0)]
    for name, columns in ATTRIBUTES.items():
        features = attribute_block(data, columns)
        adjusted, higher = np.zeros(len(label)), 0
        for fold in np.unique(folds):
            train, test = folds != fold, folds == fold
            coefficients = fit_logit_with_offset(features[train], label[train], offset[train])
            adjusted[test] = 1 / (1 + np.exp(-(offset[test] + features[test] @ coefficients)))
            higher += average_precision(label[test], adjusted[test]) > average_precision(label[test], probability[test])
        rows.append(row(name, adjusted, int(higher)))
    return pd.DataFrame(rows)


def missingness_check(data, probability):
    """Do applicants with a missing value default differently, and does the model already predict their rate?"""
    label = data[TARGET].to_numpy(float)
    overall = label.mean()
    rows = []
    for field in MISSING_FIELDS:
        missing = data[field].isna().to_numpy()
        n_missing, n_present = int(missing.sum()), int((~missing).sum())
        if n_missing == 0:
            continue
        rate_missing, rate_present = label[missing].mean(), label[~missing].mean()
        z = (rate_missing - rate_present) / math.sqrt(overall * (1 - overall) * (1 / n_missing + 1 / n_present))
        predicted = probability[missing]
        rows.append({"field": field, "missing": n_missing, "share_missing": n_missing / len(label),
                     "default_rate_missing": float(rate_missing), "default_rate_present": float(rate_present),
                     "z_difference": float(z), "p_value": math.erfc(abs(z) / math.sqrt(2)),
                     "predicted_rate_missing": float(predicted.mean()),
                     "calibration_z": float((label[missing].sum() - predicted.sum()) / math.sqrt((predicted * (1 - predicted)).sum()))})
    return pd.DataFrame(rows)


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def write_report(reference_scores, paired, attributes, missing, savings_holders):
    lines = ["# Three checks against the assessment guidance", "", "Review date: 2026-11-27", "",
             "Saved development out-of-fold scores only. Nothing was refitted, the reserved split was not read and the frozen cut-off was not changed. "
             "I adopt nothing from these checks.", "",
             "## Is the EBM's lead over logistic regression larger than fold-to-fold variation?", "",
             "Guidance step 4 says to prefer the simpler model if the gap between models is within fold-to-fold variation. The EBM's average precision is "
             f"{reference_scores.mean():.4f} with a spread of {reference_scores.std(ddof=1):.4f} (sample SD) across the five folds. Each comparison below is "
             "paired: both models are scored on the same fold, and the difference is EBM minus the other model.", "",
             "| Other model | Mean difference | SD of the differences | Folds the EBM is ahead | Difference in each fold |",
             "| --- | ---: | ---: | ---: | --- |"]
    lines += [f"| {COMPARISONS[r.other]} | {r.mean_difference:+.4f} | {r.sd_of_differences:.4f} | {r.folds_ahead} of {r.folds} | {r.fold_differences} |"
              for r in paired.itertuples()]
    logistic = paired[paired.other == "logistic_current"].iloc[0]
    black_boxes = paired[paired.other != "logistic_current"]
    ensemble = paired[paired.other == "mlp_seed_ensemble"].iloc[0]
    lines += ["", f"The EBM is ahead of logistic regression by {logistic.mean_difference:.4f} average precision and in {logistic.folds_ahead} of {logistic.folds} folds, so its lead "
              "is not within fold-to-fold variation and the rule to prefer the simpler model does not apply to this pair. "
              f"The unconstrained models are ahead of the EBM by {(-black_boxes.mean_difference).min():.4f} to {(-black_boxes.mean_difference).max():.4f} average precision, "
              "which is the measured ranking cost of the interpretability constraint. "
              f"The neural-network ensemble, the largest of these, beats the EBM in {ensemble.folds - ensemble.folds_ahead} of {ensemble.folds} folds, "
              f"but by less than the {reference_scores.std(ddof=1):.4f} spread between folds.", "",
              "## What do the five audit attributes add on top of the EBM's score?", "",
              "A small logistic correction on the model's own out-of-fold log-odds, fitted on four folds and scored on the fifth. It estimates what the attributes "
              "would add if they were allowed in; it is not a refit of the EBM with these inputs. Pooled over all 4,800 out-of-fold scores.", "",
              "| Added on top of the score | Average precision | Change | Folds higher | ROC AUC change | Brier change | Log loss change | Caught at 5% | Caught at 1% |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.added_on_top_of_the_score} | {r.average_precision:.4f} | {r.average_precision_change:+.4f} | {r.folds_with_higher_ap}/5 | {r.roc_auc_change:+.4f} | "
              f"{r.brier_change:+.5f} | {r.log_loss_change:+.4f} | {r.caught_at_5pct} | {r.caught_at_1pct} |" for r in attributes.itertuples()]
    everything = attributes[attributes.added_on_top_of_the_score == "all five"].iloc[0]
    base_caught = attributes.iloc[0].caught_at_5pct
    spread = int(attributes.caught_at_5pct.sub(base_caught).abs().max())
    lines += ["", f"Adding all five attributes changes average precision by {everything.average_precision_change:+.4f} and ROC AUC by {everything.roc_auc_change:+.4f}, "
              f"and no single attribute changes average precision by more than {attributes.iloc[1:].average_precision_change.abs().max():.4f}. "
              f"The count caught at 5% moves by up to {spread} defaults here without any matching change in average precision or AUC, so I do not read it as a gain. "
              "Leaving the attributes out costs no measurable accuracy on this evidence.", "",
              "## Does a missing value tell you anything?", "",
              "| Field | Missing | Default rate when missing | Default rate when present | z | p | Model's predicted rate for the missing group | Calibration z |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.field} | {r.missing} ({pct(r.share_missing)}) | {pct(r.default_rate_missing)} | {pct(r.default_rate_present)} | {r.z_difference:+.2f} | "
              f"{r.p_value:.2f} | {pct(r.predicted_rate_missing)} | {r.calibration_z:+.2f} |" for r in missing.itertuples()]
    savings = missing[missing.field == "savings_balance_gbp"].iloc[0]
    lines += ["", f"Applicants with a missing value default at about the same rate as everyone else (p of {missing.p_value.min():.2f} or more for both fields), and the model's "
              "predicted rate for each missing group is close to what happened, so the missingness itself carries no signal the model is missing. "
              f"All {savings_holders} of the {int(savings.missing)} missing savings balances belong to applicants who have a savings account, "
              "so a missing balance is a gap in the record and not the absence of an account.", "",
              "## Limits", "",
              "These are development-data checks. The attribute check is an estimate from a correction on the model's score, not a refit, and the paired folds overlap in their "
              "training rows, so the spreads describe variation between folds and are not confidence intervals."]
    return "\n".join(lines) + "\n"


def main(results_dir=RESULTS):
    results_dir = Path(results_dir)
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"{results_dir} already holds results; I do not overwrite them.")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "protocol.json").write_text(json.dumps({
        "checks": ["EBM against logistic regression and three unconstrained models, paired by fold",
                   "five audit attributes added on top of the EBM score, fitted on four folds and scored on the fifth",
                   "default rate and model calibration for applicants with a missing savings balance or address tenure"],
        "reference_candidate": REFERENCE, "comparisons": list(COMPARISONS), "attribute_variants": ATTRIBUTES, "missing_fields": list(MISSING_FIELDS),
        "frozen_cutoff": CUTOFF, "files": {"train": sha(TRAIN), "final_oof": sha(FINAL_OOF), "followup_oof": sha(FOLLOWUP_OOF)},
        "reserved_split_read": False, "predictor_refitted": False, "adopted": "nothing",
        "first_run": "These checks were first run interactively on 27 November 2026 in answer to a question about the assessment guidance, then saved as "
                     "this script. The script stops unless it reproduces those numbers (see the checks in main)."}, indent=2))

    data = merge_scores(load_all_development(), pd.read_csv(FINAL_OOF, usecols=["application_id", "probability", "fold"]), "Final scores")
    probability, labels = data.probability.to_numpy(), data[TARGET].to_numpy()
    flags = probability >= CUTOFF
    if (int((flags & (labels == 1)).sum()), int((flags & (labels == 0)).sum())) != (511, 178):
        raise ValueError("The frozen cut-off does not reproduce 511 caught and 178 false flags.")
    oof = pd.read_csv(FOLLOWUP_OOF, usecols=["application_id", TARGET, "fold", "candidate", "probability"])

    reference_scores = fold_scores(oof, REFERENCE)
    paired = paired_fold_differences(oof, REFERENCE, list(COMPARISONS))
    attributes = attribute_check(data, probability, data.fold.to_numpy())
    missing = missingness_check(data, probability)
    savings_holders = int((data.savings_balance_gbp.isna() & (data.has_savings_account == "Yes")).sum())

    logistic = paired[paired.other == "logistic_current"].iloc[0]
    everything = attributes[attributes.added_on_top_of_the_score == "all five"].iloc[0]
    if (round(float(reference_scores.mean()), 4), round(float(logistic.mean_difference), 4), int(logistic.folds_ahead)) != (0.6820, 0.0273, 5):
        raise ValueError("The paired comparison does not reproduce the interactive run.")
    if round(float(attributes.iloc[0].average_precision), 4) != 0.6788 or round(float(everything.average_precision_change), 4) != -0.0012:
        raise ValueError("The attribute check does not reproduce the interactive run.")
    if list(missing.missing) != [211, 142] or missing.p_value.min() < 0.05 or missing.calibration_z.abs().max() >= 2:
        raise ValueError("The missingness check does not reproduce the interactive run.")

    for name, table in {"paired_fold_differences": paired, "attribute_check": attributes, "missingness_check": missing}.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    (results_dir / "report.md").write_text(write_report(reference_scores, paired, attributes, missing, savings_holders))
    print((results_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
