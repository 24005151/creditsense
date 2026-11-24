"""I prepare a provisional lower-false-flag policy from saved development scores."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, MODELS_DIR, PROCESSED_DIR, RANDOM_STATE, ROOT, TARGET
from src.studies.review_validation import cutoff_for_budget


PREDICTIONS_FILE = ROOT / "reports" / "04_class_weighting" / "class_weight_oof_predictions.csv"
MODEL_FILE = MODELS_DIR / "logistic_baseline.joblib"
REFERENCE_CUTOFF = 0.5
FALSE_POSITIVE_RATE_CAP = 0.05
N_SPLITS = 5


def file_sha256(path):
    """This gives me the SHA-256 fingerprint of a file, recorded so the policy can be traced to its inputs."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_predictions(data, development):
    """I match saved predictions to development identities, labels and fold membership."""
    required = {ID_COL, TARGET, "sex", "fold", "unweighted_probability"}
    if not required.issubset(data.columns):
        raise ValueError("Saved predictions lack required identity, audit or score columns.")
    if not {ID_COL, TARGET, "sex"}.issubset(development.columns):
        raise ValueError("The development data lack required identity, label or audit columns.")
    if data[ID_COL].isna().any() or development[ID_COL].isna().any():
        raise ValueError("Application identities must not be missing.")
    if not data[ID_COL].is_unique or not development[ID_COL].is_unique:
        raise ValueError("Each development applicant must have exactly one saved score.")
    if set(data[ID_COL]) != set(development[ID_COL]):
        raise ValueError("Saved prediction identities do not match the development split.")
    aligned = data.set_index(ID_COL).loc[development[ID_COL]].reset_index()
    labels = development[TARGET].to_numpy()
    if not np.isin(labels, [0, 1]).all() or set(labels) != {0, 1}:
        raise ValueError("Development labels must contain both binary classes.")
    if not np.array_equal(aligned[TARGET].to_numpy(), labels):
        raise ValueError("Saved prediction labels do not match the development split.")
    expected_sex = development["sex"].fillna("Missing").to_numpy()
    if not np.array_equal(aligned["sex"].fillna("Missing").to_numpy(), expected_sex):
        raise ValueError("Saved audit groups do not match the development split.")
    expected_folds = np.zeros(len(development), dtype=int)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for fold, (_, validation_rows) in enumerate(splitter.split(development, labels), start=1):
        expected_folds[validation_rows] = fold
    if not np.array_equal(aligned["fold"].to_numpy(), expected_folds):
        raise ValueError("Saved fold membership differs from the established stratified folds.")
    try:
        scores = aligned["unweighted_probability"].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Saved probabilities must be finite numbers between zero and one.") from exc
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Saved probabilities must be finite numbers between zero and one.")
    return aligned


def error_counts(data, cutoff):
    """This gives me confusion-matrix counts and rates for the unweighted logistic scores at one cutoff."""
    labels = data[TARGET].to_numpy()
    flagged = data["unweighted_probability"].to_numpy() >= cutoff
    tp = int(((labels == 1) & flagged).sum())
    fp = int(((labels == 0) & flagged).sum())
    fn = int(((labels == 1) & ~flagged).sum())
    tn = int(((labels == 0) & ~flagged).sum())
    return {
        "applicants": len(data), "defaults": tp + fn, "non_defaults": tn + fp,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
    }


def policy_metrics(data, cutoff):
    """This gives me errors at one cutoff, overall and by sex, with the Female minus Male gaps."""
    result = {"cutoff": float(cutoff), **error_counts(data, cutoff)}
    result["groups"] = {
        str(sex): error_counts(group, cutoff)
        for sex, group in data.assign(sex=data.sex.fillna("Missing")).groupby("sex", sort=True)
    }
    if {"Female", "Male"}.issubset(result["groups"]):
        female, male = result["groups"]["Female"], result["groups"]["Male"]
        for rate, name in [("false_positive_rate", "female_minus_male_fpr_gap"),
                           ("false_negative_rate", "female_minus_male_fnr_gap")]:
            result[name] = female[rate] - male[rate] if female[rate] is not None and male[rate] is not None else None
    return result


def build_policy(data, review_date):
    """I choose a development cutoff; its measured cap is not a future guarantee."""
    labels = data[TARGET].to_numpy()
    scores = data["unweighted_probability"].to_numpy()
    non_defaults = int((labels == 0).sum())
    # Five per cent is a prototype discussion target, not a regulatory requirement.
    budget = non_defaults * 5 // 100
    cutoff = cutoff_for_budget(scores, labels, budget)
    if not np.isfinite(cutoff) or not 0 < cutoff < 1:
        raise ValueError("These development scores cannot provide a deployable candidate cutoff.")
    reference = policy_metrics(data, REFERENCE_CUTOFF)
    candidate = policy_metrics(data, cutoff)
    if candidate["fp"] > budget:
        raise ValueError("The candidate exceeds the development false-flag budget.")
    return {
        "schema_version": 1,
        "review_date": review_date,
        "status": "provisional_development_candidate",
        "model": "unweighted_logistic_regression",
        "cutoff": cutoff,
        "reference_cutoff": REFERENCE_CUTOFF,
        "false_positive_rate_cap": FALSE_POSITIVE_RATE_CAP,
        "false_flag_budget": budget,
        "training_rows": len(data),
        "default_count": int((labels == 1).sum()),
        "non_default_count": non_defaults,
        "cv_folds": N_SPLITS,
        "random_state": RANDOM_STATE,
        "selection_data": "pooled held-out development-fold predictions",
        "test_set_used": False,
        "reference": reference,
        "candidate": candidate,
        "changes": {key: candidate[key] - reference[key] for key in ["tp", "fp", "fn", "tn", "recall", "false_positive_rate"]},
        "limitations": [
            "The cutoff was selected and described on the same development scores; this is not an independent final evaluation.",
            "The five per cent cap is a prototype policy target, not a guaranteed future error rate or a regulatory standard.",
            "Raising the cutoff changes decisions without improving the fitted model or its predicted probabilities.",
            "Lower overall false-positive rates do not establish a smaller gap between groups.",
        ],
    }


def write_report(path, policy):
    """I write the false-flag review from the reference and candidate policies."""
    ref, candidate, change = policy["reference"], policy["candidate"], policy["changes"]
    lines = [
        "# Review of false flags", "", f"Review date: {policy['review_date']}", "",
        f"I compared the existing 50% reference cutoff with a stricter candidate using {policy['training_rows']:,} "
        "saved development predictions. Each score comes from one of the established five stratified "
        "folds, fitted without the applicant being scored. I have not used the reserved final test split.", "",
        "## Why I started with a 0.5 cutoff", "",
        "Explanation added on 20 November 2026.", "",
        "I started with 0.5 as a reference so I could compare the models using the same initial rule. "
        "In my code, an estimated default risk of 50% or more triggers a flag. For example, "
        "51% is flagged and 49% is below the cutoff. This percentage is the predicted risk for "
        "that application, not the model's accuracy. A 0.5 cutoff is the usual starting rule "
        "for binary classification. "
        "[Scikit-learn threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html)", "",
        "I had not calculated the costs of the two types of error when I chose that starting point. "
        "I therefore kept it provisional. A false flag could lead to declining an application "
        "labelled non-defaulting, while a missed default leaves an observed default unflagged. "
        "Those errors have different consequences, so the default rule alone does not justify "
        "a final lending cutoff. I then used the held-out development predictions to compare "
        "the error counts at alternative cutoffs.", "",
        "## Candidate decision policy", "",
        "I used a 5% cap on false flags among observed non-defaults as a prototype discussion target. "
        "It is not a requirement from the brief or a regulatory standard. I rounded the count down and "
        "chose the lowest observed score cutoff above the first excluded non-default score, keeping "
        "tied scores together. The same cutoff applies to every applicant.", "",
        f"The candidate cutoff is **{policy['cutoff']:.10f} ({policy['cutoff']:.6%})**. "
        f"The count budget is {policy['false_flag_budget']} out of {policy['non_default_count']:,} non-defaults. "
        "The 5% error-rate target is different from the approximately 55.75% individual risk cutoff.", "",
        "| Development result | Reference: 50% cutoff | Candidate: 55.75% cutoff |",
        "| --- | ---: | ---: |",
    ]
    for key, label in [("tn", "Correctly unflagged non-defaults (TN)"), ("fp", "False flags (FP)"),
                       ("fn", "Missed defaults (FN)"), ("tp", "Detected defaults (TP)")]:
        lines.append(f"| {label} | {ref[key]} | {candidate[key]} |")
    for key, label in [("precision", "Precision"), ("recall", "Default recall"),
                       ("false_positive_rate", "False-positive rate"), ("false_negative_rate", "Missed-default rate")]:
        lines.append(f"| {label} | {ref[key]:.2%} | {candidate[key]:.2%} |")
    lines += ["", f"The candidate makes {-change['fp']} fewer false flags ({-change['fp'] / ref['fp']:.1%} fewer) "
              f"but misses {change['fn']} additional defaults. Recall falls from {ref['recall']:.2%} to {candidate['recall']:.2%}. "
              "The model, its ranking and its estimated probabilities are unchanged. This is an error trade-off, "
              "rather than an improvement in the fitted model.", "",
              "## Errors by sex", "",
              "| Cutoff | Group | False flags / non-defaults | FPR | Missed defaults / defaults | FNR |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, result in [("50%", ref), ("55.75%", candidate)]:
        for sex, group in result["groups"].items():
            fpr = f"{group['false_positive_rate']:.2%}" if group["false_positive_rate"] is not None else "—"
            fnr = f"{group['false_negative_rate']:.2%}" if group["false_negative_rate"] is not None else "—"
            lines.append(f"| {name} | {sex} | {group['fp']} / {group['non_defaults']} | {fpr} | "
                         f"{group['fn']} / {group['defaults']} | {fnr} |")
    lines += ["", f"The Female minus Male FPR gap changes from {ref['female_minus_male_fpr_gap'] * 100:.2f} "
              f"to {candidate['female_minus_male_fpr_gap'] * 100:.2f} percentage points. Both groups' FPRs fall, "
              "but their absolute gap increases slightly. I therefore cannot claim that the candidate improves "
              "this fairness measure. The existing [cutoff and fairness report](../05_calibration_cutoffs/calibration_and_cutoffs.md) "
              "contains uncertainty intervals and their limitations.", "",
              "## Status and justification", "",
              "I am using the candidate as the local app's provisional default, with the 50% reference "
              "available for comparison. The acceptable error balance remains a topic for the formal "
              "feedback session on Monday 23 November. It responds to the request "
              "to reduce false flags while making the extra missed defaults visible. The false-flag cap was selected and evaluated on the same development "
              "scores, so its measured result is not an unbiased final estimate or a guaranteed rate for new applicants. "
              "The live app uses a model refitted on all development rows; its scores can differ from the held-out fold scores.", "",
              "I still need to decide whether 68 fewer false flags is worth 88 additional missed defaults. "
              "The 5% allowance is a discussion target I have tried, rather than a limit supplied "
              "by my tutor or one derived from a lending-cost calculation. At the feedback session, "
              "I will discuss which errors matter most, what allowance is acceptable, and whether "
              "a flag should lead to human review or a decline. I will consider the group error "
              "rates as well, because the higher candidate does not reduce the measured FPR gap. "
              "I will fix the model and cutoff before evaluating the reserved test set.", "",
              "I have kept the model choice separate from the cutoff choice. The earlier "
              "[model comparison](../02_model_comparison/model_comparison.md) and [class-weighting comparison](../04_class_weighting/class_weighting.md) "
              "remain development evidence. SHAP explains the score and does not itself change the false-flag rate. "
              "I still need to justify the acceptable error balance and review route before final evaluation.", "",
              "## Reproduce", "", "```bash", "python -m src.studies.review_false_flags --review-date 2026-11-19", "```", "",
              "The generator verifies saved identities, labels, audit groups and fold membership against "
              "the development split. It records SHA-256 hashes of the predictions, development file and saved "
              "model in [the candidate policy](false_flag_policy.json). "
              "[Overall and group counts](false_flag_review.csv)", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_outputs(output_dir, predictions_file, development_file, model_file, review_date):
    """I check the saved predictions, build the cutoff policy, and save it with its fingerprints and report."""
    predictions_file, development_file, model_file = map(Path, [predictions_file, development_file, model_file])
    data = validate_predictions(pd.read_csv(predictions_file), pd.read_csv(development_file))
    policy = build_policy(data, review_date)
    policy.update({
        "source_predictions": "reports/04_class_weighting/" + predictions_file.name,
        "source_predictions_sha256": file_sha256(predictions_file),
        "training_file": "data/processed/" + development_file.name,
        "training_file_sha256": file_sha256(development_file),
        "model_file": "models/" + model_file.name,
        "model_sha256": file_sha256(model_file),
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "false_flag_policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for name in ["reference", "candidate"]:
        result = policy[name]
        rows.append({"policy": name, "cutoff": result["cutoff"], "scope": "overall", "sex": "",
                     **{key: value for key, value in result.items() if key not in {"cutoff", "groups"}}})
        for sex, group in result["groups"].items():
            rows.append({"policy": name, "cutoff": result["cutoff"], "scope": "sex", "sex": sex, **group})
    pd.DataFrame(rows).to_csv(output_dir / "false_flag_review.csv", index=False, float_format="%.12g")
    write_report(output_dir / "false_flag_review.md", policy)
    return policy


def main():
    """When I run this file from the terminal, I build the lower-false-flag candidate and save the policy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "06_false_flags")
    parser.add_argument("--review-date", default=date.today().isoformat())
    args = parser.parse_args()
    date.fromisoformat(args.review_date)
    policy = write_outputs(args.output_dir, PREDICTIONS_FILE, PROCESSED_DIR / "train.csv", MODEL_FILE, args.review_date)
    print(f"Provisional cutoff: {policy['cutoff']:.10f}; development false flags "
          f"{policy['reference']['fp']} -> {policy['candidate']['fp']}; missed defaults "
          f"{policy['reference']['fn']} -> {policy['candidate']['fn']}.")


if __name__ == "__main__":
    main()
