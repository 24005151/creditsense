"""I compare saved development scores without fitting or changing the live policy."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from src.core.config import ID_COL, MODELS_DIR, PROCESSED_DIR, PROTECTED, ROOT, TARGET
from src.studies.review_false_flags import validate_predictions
from src.studies.review_validation import cutoff_for_budget


REPORTS = ROOT / "reports" / "07_cutoff_options"
FINAL_TEST_PATH = PROCESSED_DIR / "test.csv"
PROTOCOL_PATH = REPORTS / "false_flag_study_protocol.json"
FIXED_CUTOFFS = (0.5, 0.557535462, 0.6, 0.65, 0.7, 0.8)
SOURCE_NAMES = {
    "development": PROCESSED_DIR / "train.csv",
    "class_weight_predictions": ROOT / "reports" / "04_class_weighting" / "class_weight_oof_predictions.csv",
    "model_predictions": ROOT / "reports" / "02_model_comparison" / "comparison_oof_predictions.csv",
    "ratio_predictions": ROOT / "reports" / "03_income_ratios" / "ratio_oof_predictions.csv",
    "policy": ROOT / "reports" / "06_false_flags" / "false_flag_policy.json",
    "saved_model": MODELS_DIR / "logistic_baseline.joblib",
}
METRIC_COLUMNS = (
    "applicants", "defaults", "non_defaults", "tp", "fp", "fn", "tn",
    "precision", "recall", "false_positive_rate", "false_negative_rate",
)
OUTPUT_FILES = (
    "threshold_options.md", "threshold_options.csv", "threshold_model_budgets.csv",
    "threshold_groups.csv", "threshold_review_route.csv", "figures/threshold_tradeoff.png",
)


def guard_input_path(path, forbidden_paths=()):
    """I reject the reserved test path before any file read, including aliases."""
    candidate = Path(path)
    resolved = candidate.resolve()
    forbidden = [FINAL_TEST_PATH, *map(Path, forbidden_paths)]
    if candidate.name.casefold() == "test.csv" or resolved.name.casefold() == "test.csv":
        raise ValueError("The reserved test CSV must not be read by this study.")
    if str(resolved).casefold() in {str(item.resolve()).casefold() for item in forbidden}:
        raise ValueError("The configured reserved test path must not be read by this study.")
    return resolved


def read_input_csv(path, forbidden_paths=()):
    """I read a CSV after checking it is an allowed input, keeping full number precision."""
    return pd.read_csv(guard_input_path(path, forbidden_paths), float_precision="round_trip")


def file_hash(path):
    """This gives me the SHA-256 fingerprint of an allowed input file."""
    return sha256(guard_input_path(path).read_bytes()).hexdigest()


def validate_saved_scores(predictions, development, score_columns):
    """I match every score, fold and audit value to the development identities."""
    if not set(PROTECTED).issubset(predictions.columns) or not set(PROTECTED).issubset(development.columns):
        raise ValueError("All five saved audit attributes are required.")
    if not score_columns or not set(score_columns).issubset(predictions.columns):
        raise ValueError("Required saved probability columns are missing.")
    # The established validator checks unique identities, labels, sex and all five folds.
    for column in score_columns:
        view = predictions[[ID_COL, TARGET, "sex", "fold", column]].rename(
            columns={column: "unweighted_probability"},
        )
        validate_predictions(view, development)
    aligned = predictions.set_index(ID_COL).loc[development[ID_COL]].reset_index()
    for attribute in PROTECTED:
        observed = aligned[attribute].reset_index(drop=True)
        expected = development[attribute].reset_index(drop=True)
        if not observed.isna().equals(expected.isna()):
            raise ValueError(f"Saved audit values differ for {attribute}.")
        present = expected.notna()
        if attribute == "age_years":
            try:
                equal = np.array_equal(observed[present].to_numpy(dtype=float), expected[present].to_numpy(dtype=float))
            except (TypeError, ValueError):
                equal = False
        else:
            equal = np.array_equal(observed[present].astype(str).to_numpy(), expected[present].astype(str).to_numpy())
        if not equal:
            raise ValueError(f"Saved audit values differ for {attribute}.")
    return aligned


def metric_counts(labels, scores, cutoff):
    """This gives me confusion-matrix counts and rates at one cutoff, after checking labels and scores are valid."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Labels and scores must be aligned one-dimensional arrays.")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Binary labels and finite probabilities between zero and one are required.")
    if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError("The analysis cutoff must be between zero and one.")
    flagged = scores >= cutoff
    tp, fp = int(((labels == 1) & flagged).sum()), int(((labels == 0) & flagged).sum())
    fn, tn = int(((labels == 1) & ~flagged).sum()), int(((labels == 0) & ~flagged).sum())
    return dict(
        applicants=len(labels), defaults=tp + fn, non_defaults=fp + tn,
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        false_positive_rate=fp / (fp + tn) if fp + tn else None,
        false_negative_rate=fn / (fn + tp) if fn + tp else None,
    )


def audit_groups(data, attribute):
    """This gives me the group each applicant belongs to for one audit attribute; age goes into fixed bands."""
    if attribute == "age_years":
        # Fixed descriptive age bands, independent of model scores and outcomes.
        values = pd.cut(data[attribute], [-np.inf, 25, 35, 45, 55, 65, np.inf], right=False,
                        labels=["Under 25", "25–34", "35–44", "45–54", "55–64", "65 and over"])
        return values.astype(object).where(values.notna(), "Missing")
    return data[attribute].astype(object).where(data[attribute].notna(), "Missing")


def fixed_cutoff_results(data, cutoffs=FIXED_CUTOFFS):
    """This gives me errors at each fixed cutoff, overall and for every audit group."""
    rows, groups = [], []
    for cutoff in cutoffs:
        result = dict(cutoff=float(cutoff), **metric_counts(data[TARGET], data.unweighted_probability, cutoff))
        for attribute in PROTECTED:
            values = audit_groups(data, attribute)
            for group_name in sorted(values.unique(), key=str):
                group = data.loc[values.eq(group_name)]
                groups.append(dict(cutoff=float(cutoff), audit_attribute=attribute, group=str(group_name),
                                   **metric_counts(group[TARGET], group.unweighted_probability, cutoff)))
        sex = {row["group"]: row for row in groups if row["cutoff"] == cutoff and row["audit_attribute"] == "sex"}
        for metric, name in [("false_positive_rate", "female_minus_male_fpr_gap"),
                             ("false_negative_rate", "female_minus_male_fnr_gap")]:
            female, male = sex.get("Female", {}).get(metric), sex.get("Male", {}).get(metric)
            result[name] = female - male if female is not None and male is not None else None
        rows.append(result)
    return pd.DataFrame(rows), pd.DataFrame(groups)


def matched_budget_results(development, models, max_false_flags):
    """This gives me each model's errors at the cutoff that gives it the same false-flag allowance."""
    rows = []
    labels = development[TARGET].to_numpy()
    if not isinstance(max_false_flags, int) or not 0 <= max_false_flags <= int((labels == 0).sum()):
        raise ValueError("The false-flag budget must be a valid whole count.")
    for name, scores in models.items():
        scores = np.asarray(scores, dtype=float)
        metric_counts(labels, scores, 0.5)
        cutoff = cutoff_for_budget(scores, labels, max_false_flags)
        if not np.isfinite(cutoff):
            # A no-flag rule remains analysable even when every top score is tied.
            result = metric_counts(labels, np.zeros(len(scores)), 1)
            cutoff = None
        else:
            result = metric_counts(labels, scores, cutoff)
        if result["fp"] > max_false_flags:
            raise ValueError("The selected cutoff exceeds the common development budget.")
        rows.append(dict(model=name, cutoff=cutoff, false_flag_budget=max_false_flags, **result))
    return pd.DataFrame(rows)


def review_route_results(data, candidate_cutoff):
    """This gives me workload and outcomes in each score band above the candidate cutoff, for a review route."""
    boundaries = [0, candidate_cutoff, 0.6, 0.65, np.inf]
    labels = ["Below the current 55.75% candidate", "55.75% to below 60%", "60% to below 65%", "65% and above"]
    scores = data.unweighted_probability
    rows = []
    for index, label in enumerate(labels):
        group = data.loc[scores.ge(boundaries[index]) & scores.lt(boundaries[index + 1])]
        defaults = int(group[TARGET].sum())
        rows.append(dict(
            score_band=label, lower_inclusive=boundaries[index],
            upper_exclusive=boundaries[index + 1] if np.isfinite(boundaries[index + 1]) else None,
            applicants=len(group), observed_defaults=defaults, observed_non_defaults=len(group) - defaults,
            share_of_development=len(group) / len(data),
            proposal="Existing below-cutoff band; no approval conclusion" if index == 0 else
                     "Proposed human review before any adverse decision",
            measured_reviewer_outcomes=False,
        ))
    if sum(row["applicants"] for row in rows) != len(data):
        raise ValueError("The illustrative review bands do not reconcile with development identities.")
    return pd.DataFrame(rows)


def verify_current_policy(policy, source_paths, data):
    """I check the saved logistic policy still matches the files it was built from."""
    if policy.get("status") != "provisional_development_candidate" or policy.get("test_set_used") is not False:
        raise ValueError("The current policy must remain a documented development candidate.")
    for key, path in [("source_predictions_sha256", source_paths["class_weight_predictions"]),
                      ("training_file_sha256", source_paths["development"]),
                      ("model_sha256", source_paths["saved_model"])]:
        if policy.get(key) != file_hash(path):
            raise ValueError(f"The current policy provenance does not match {key}.")
    if policy.get("cutoff") != FIXED_CUTOFFS[1] or policy.get("reference_cutoff") != FIXED_CUTOFFS[0]:
        raise ValueError("The current policy differs from the fixed study protocol.")
    for name in ["reference", "candidate"]:
        recorded = policy[name]
        calculated = metric_counts(data[TARGET], data.unweighted_probability, recorded["cutoff"])
        for key, value in calculated.items():
            if value is None:
                matches = recorded.get(key) is None
            else:
                matches = np.isclose(recorded.get(key, np.nan), value, rtol=0, atol=1e-12)
            if not matches:
                raise ValueError(f"The current policy {name} count or rate differs for {key}.")
        for sex, group in data.groupby("sex", dropna=False):
            measured = metric_counts(group[TARGET], group.unweighted_probability, recorded["cutoff"])
            if sex not in recorded.get("groups", {}) or any(
                not np.isclose(recorded["groups"][sex].get(key, np.nan), value, rtol=0, atol=1e-12)
                for key, value in measured.items() if value is not None
            ):
                raise ValueError("The current policy's saved sex-group counts differ.")


def _percent(value):
    """This gives me a rate as a percentage, or a dash when there is no value."""
    return f"{value:.2%}" if value is not None and pd.notna(value) else "—"


def write_report(path, fixed, matched, route, study_date):
    """I write the cutoff options report."""
    ref, current = fixed.iloc[0], fixed.iloc[1]
    lines = [
        "# Cutoff options and a proposed review route", "", f"Study date: {study_date}", "",
        "I compared the saved five-fold development predictions to assess alternatives to the current cutoff. "
        "I have not fitted a model in this study or read the reserved test set. The live app still uses the "
        "same provisional 55.75% candidate and the 50% comparison reference.", "",
        "## What happens when I raise the cutoff", "",
        "A model probability at or above the cutoff triggers a flag. Raising the cutoff can only remove "
        "flags on the same saved scores. It can therefore reduce false flags, but it also removes some "
        "correct default flags. It changes the decision rule, not the model's ranking or estimated risk. "
        "SHAP explains the score and does not alter either the probability or the flag.", "",
        "I specified the following cutoffs before this analysis. These are development illustrations, "
        "not a recommendation that the highest cutoff is best.", "",
        "| Cutoff | False flags | Detected defaults | Missed defaults | Correctly unflagged | Precision | Recall | FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in fixed.itertuples(index=False):
        lines.append(f"| {row.cutoff:.6%} | {row.fp} | {row.tp} | {row.fn} | {row.tn} | "
                     f"{_percent(row.precision)} | {_percent(row.recall)} | {_percent(row.false_positive_rate)} |")
    lines += [
        "", f"At the current candidate, I have {int(ref.fp - current.fp)} fewer false flags than at 50%, "
        f"but {int(current.fn - ref.fn)} additional missed defaults. The false-positive rate uses the "
        f"{int(current.non_defaults):,} observed non-defaults as its denominator. Recall uses the "
        f"{int(current.defaults):,} observed defaults. A rule that never flags anybody would remove all false "
        "flags while missing every default, so false flags alone cannot be the optimisation target.", "",
        "![Development cutoff trade-off, not final-test results](figures/threshold_tradeoff.png)", "",
        "## Comparing models at the same false-flag allowance", "",
        f"I applied the same cap of {int(matched.false_flag_budget.iloc[0])} false flags, five per cent of observed "
        "non-defaults rounded down, to each set of saved scores. I used the lowest observed score above the "
        "first excluded non-default score. Tied scores stay together, so some models cannot use the full "
        "allowance. This compares default detection at a common allowance rather than at a common 0.5 cutoff. "
        "These cutoffs are chosen and described on the same development predictions.", "",
        "| Model | Development cutoff | False flags | Detected defaults | Missed defaults | Recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in matched.itertuples(index=False):
        cutoff = f"{row.cutoff:.10f}" if pd.notna(row.cutoff) else "No-flag rule"
        lines.append(f"| {row.model} | {cutoff} | {row.fp} | {row.tp} | {row.fn} | {_percent(row.recall)} |")
    lines += [
        "", "The comparison does not change the live model. Random forest and conventional gradient boosting "
        "remain performance benchmarks under my intrinsic-interpretability constraint. Balanced weighting "
        "and removing the ratios are alternatives already investigated, not automatic improvements. "
        "The new nested development experiment examines logistic regularisation and two justified log-ratio terms "
        "separately; these saved-score results do not include its newly fitted models.", "",
        "## Group errors", "",
        "I recorded descriptive results for all five audit attributes in [the group table](threshold_groups.csv): "
        "age, sex, marital status, residency status and housing status. The fixed age bands are under 25, "
        "25–34, 35–44, 45–54, 55–64 and 65 and over. Missing values would have a separate group. "
        "These tables use one common cutoff for everybody and do not establish legal compliance or causal fairness. "
        "Some groups are small, and I have not added confidence intervals or adjusted for multiple comparisons.", "",
        "| Cutoff | Female minus Male FPR gap, percentage points | Female minus Male missed-default gap, percentage points |",
        "| --- | ---: | ---: |",
    ]
    for row in fixed.itertuples(index=False):
        fpr = f"{row.female_minus_male_fpr_gap * 100:+.2f}" if pd.notna(row.female_minus_male_fpr_gap) else "—"
        fnr = f"{row.female_minus_male_fnr_gap * 100:+.2f}" if pd.notna(row.female_minus_male_fnr_gap) else "—"
        lines.append(f"| {row.cutoff:.6%} | {fpr} | {fnr} |")
    lines += [
        "", "Lower overall false flags do not guarantee a smaller group gap. At the current candidate, "
        f"the Female minus Male FPR gap is {current.female_minus_male_fpr_gap * 100:.2f} percentage points, "
        f"compared with {ref.female_minus_male_fpr_gap * 100:.2f} at the reference.", "",
        "## A review route I could discuss with my tutor", "",
        "I could propose human review before an adverse decision, with the score and SHAP reasons available "
        "to help inspect the application and correct inaccurate inputs. I would record the reviewer's reason "
        "and give the applicant a way to challenge the information or decision. Review responsibilities, "
        "contact details and the practical route still need agreement. I have not implemented this route, "
        "measured reviewer decisions or assumed that review would remove false flags. The following bands "
        "illustrate workload only. They are not approved or declined outcomes, and the 60% and 65% boundaries "
        "were fixed illustrations rather than tuned policy cutoffs.", "",
        "| Score band | Applications | Observed defaults | Observed non-defaults | Development share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in route.itertuples(index=False):
        lines.append(f"| {row.score_band} | {row.applicants} | {row.observed_defaults} | "
                     f"{row.observed_non_defaults} | {_percent(row.share_of_development)} |")
    narrow = route.iloc[1:3]
    lines += [
        "", f"Reviewing every application above the current candidate would cover {int(current.tp + current.fp)} "
        f"of these development applications ({(current.tp + current.fp) / current.applicants:.2%}). "
        f"The narrower candidate-to-65% band contains {int(narrow.applicants.sum())} applications, "
        f"including {int(narrow.observed_non_defaults.sum())} observed non-defaults and "
        f"{int(narrow.observed_defaults.sum())} observed defaults. These labels are known for this retrospective "
        "analysis; a reviewer would not know the future outcome of a live applicant. A higher score would "
        "not remove the need to justify the route before any decision.", "",
        "## What I still need to justify", "",
        "I need an acceptable balance between false flags and missed defaults, the consequences of each error "
        "and the capacity and rules for any human review. The 5% allowance is a prototype discussion target, "
        "not a tutor-specified requirement, a lending-cost calculation or a guarantee for future applicants. "
        "I will compare any new model at a common allowance, inspect calibration and group errors, then "
        "fix the model and cutoff before using the reserved final test split. The saved app model was refitted "
        "on all development rows, so its scores can differ from the fold-held-out scores used here. "
        "Repeated development exploration and cutoff selection limit claims from these same records. "
        "The existing [calibration and cutoff review](../05_calibration_cutoffs/calibration_and_cutoffs.md) retains its uncertainty discussion.", "",
        "For formal feedback, I will ask how many additional missed defaults are acceptable for fewer false flags; "
        "how I should balance the overall false-positive rate against group gaps; whether a flag should lead "
        "to human review or a decline; and whether my intrinsic-interpretability constraint should remain in "
        "place when comparing the logistic candidate with the boosting benchmark. I will use those answers "
        "to justify the final policy rather than choose the largest cutoff because it gives the fewest false flags. "
        "[Scikit-learn threshold guidance](https://scikit-learn.org/1.7/modules/classification_threshold.html)", "",
        "## Reproduce", "", "```bash", "MPLBACKEND=Agg python -m src.studies.review_threshold_options", "```", "",
        "[Fixed cutoff counts](threshold_options.csv) · [Matched model budgets](threshold_model_budgets.csv) · "
        "[Review workload](threshold_review_route.csv) · [Provenance and protocol](threshold_options_metadata.json)", "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def plot_tradeoff(path, fixed):
    """I plot false flags and caught defaults against the cutoff."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    for ax, key, title, colour in [(axes[0], "fp", "False flags among observed non-defaults", "#a64b32"),
                                   (axes[1], "tp", "Observed defaults detected", "#176491")]:
        ax.plot(fixed.cutoff * 100, fixed[key], "o-", color=colour)
        ax.axvline(FIXED_CUTOFFS[1] * 100, color="#737b86", linestyle="--", linewidth=1,
                   label="Current 55.75% candidate")
        for row in fixed.itertuples(index=False):
            ax.annotate(str(getattr(row, key)), (row.cutoff * 100, getattr(row, key)),
                        xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8)
        ax.set(xlabel="Risk cutoff (%)", ylabel="Applications", title=title)
        ax.set_ylim(bottom=0, top=float(fixed[key].max()) * 1.16)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Saved development predictions: cutoff trade-off\nExploratory results, not final-test estimates")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def run_study(output_dir=REPORTS, protocol_path=PROTOCOL_PATH, source_paths=None):
    """I run every comparison from saved predictions, after checking each input, and save the results."""
    paths = dict(SOURCE_NAMES if source_paths is None else source_paths)
    # I resolve and guard every input before reading any of them.
    paths = {name: guard_input_path(path) for name, path in paths.items()}
    protocol_path = guard_input_path(protocol_path)
    protocol_hash = file_hash(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if tuple(protocol.get("fixed_cutoffs", ())) != FIXED_CUTOFFS or protocol.get("matched_model_false_positive_rate_cap") != 0.05:
        raise ValueError("The saved-score protocol differs from the specified cutoffs or allowance.")
    if protocol.get("test_set_used") is not False or protocol.get("live_app_changed") is not False:
        raise ValueError("This study must leave the test set and live app unchanged.")
    initial_hashes = {name: file_hash(path) for name, path in paths.items()}
    development = read_input_csv(paths["development"])
    weighted = validate_saved_scores(read_input_csv(paths["class_weight_predictions"]), development,
                                     ["unweighted_probability", "balanced_probability"])
    families = validate_saved_scores(read_input_csv(paths["model_predictions"]), development,
                                     [f"{name}_probability" for name in ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"]])
    ratios = validate_saved_scores(read_input_csv(paths["ratio_predictions"]), development,
                                   ["with_ratios_probability", "without_ratios_probability"])
    for scores in [families.logistic_regression_probability, ratios.with_ratios_probability]:
        if not np.allclose(scores, weighted.unweighted_probability, rtol=0, atol=1e-12):
            raise ValueError("The saved unweighted logistic scores disagree across experiments.")
    policy = json.loads(paths["policy"].read_text(encoding="utf-8"))
    verify_current_policy(policy, paths, weighted)
    fixed, groups = fixed_cutoff_results(weighted)
    budget = int((weighted[TARGET] == 0).sum()) * 5 // 100
    models = {
        "Logistic regression, original ratios": weighted.unweighted_probability,
        "Depth-3 decision tree": families.decision_tree_probability,
        "Random forest benchmark": families.random_forest_probability,
        "Gradient boosting benchmark": families.hist_gradient_boosting_probability,
        "Balanced logistic regression": weighted.balanced_probability,
        "Logistic regression without ratios": ratios.without_ratios_probability,
    }
    matched = matched_budget_results(development, models, budget)
    route = review_route_results(weighted, policy["cutoff"])
    output_dir = Path(output_dir)
    output_paths = [(output_dir / name).resolve() for name in [*OUTPUT_FILES, "threshold_options_metadata.json"]]
    if set(output_paths).intersection([*paths.values(), protocol_path]):
        raise ValueError("Study outputs must not overwrite an input or the current policy.")
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    for name, frame in [("threshold_options.csv", fixed), ("threshold_groups.csv", groups),
                        ("threshold_model_budgets.csv", matched), ("threshold_review_route.csv", route)]:
        frame.to_csv(output_dir / name, index=False, float_format="%.12g")
    plot_tradeoff(output_dir / "figures/threshold_tradeoff.png", fixed)
    write_report(output_dir / "threshold_options.md", fixed, matched, route, protocol["date"])
    if {name: file_hash(path) for name, path in paths.items()} != initial_hashes:
        raise ValueError("A study source changed during the analysis.")
    if file_hash(protocol_path) != protocol_hash:
        raise ValueError("The study protocol changed during the analysis.")
    metadata = dict(
        schema_version=1, study_date=protocol["date"], status="exploratory_development_study",
        test_set_used=False, fitted_models=False, live_app_changed=False, policy_changed=False,
        development_rows=len(development), default_count=int(development[TARGET].sum()),
        fixed_cutoffs=list(FIXED_CUTOFFS), matched_false_flag_budget=budget,
        score_rule="probability >= cutoff; tied scores remain together",
        audit_attributes=list(PROTECTED),
        age_bands="[-inf,25), [25,35), [35,45), [45,55), [55,65), [65,inf); Missing separately",
        group_results="descriptive; no uncertainty intervals or multiple-comparison adjustment in this study",
        review_route="illustrative workload only; no measured reviewer outcomes or live decision changes",
        source_sha256=initial_hashes,
        source_files={name: str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for name, path in paths.items()},
        protocol_file=str(protocol_path.relative_to(ROOT)) if protocol_path.is_relative_to(ROOT) else str(protocol_path),
        protocol_sha256=protocol_hash, protocol=protocol,
        code_sha256={name: file_hash(ROOT / name) for name in [
            "src/studies/review_threshold_options.py", "src/studies/review_false_flags.py", "src/studies/review_validation.py", "src/core/config.py",
        ]},
        versions={"python": platform.python_version(), **{name: version(name) for name in [
            "numpy", "pandas", "scikit-learn", "matplotlib",
        ]}},
        limitations=[
            "Fixed-cutoff and matched-budget counts reuse development predictions explored earlier.",
            "Matched cutoffs are selected and described on the same development scores.",
            "Five per cent remains an unapproved prototype target, not a future error guarantee.",
            "The all-development app refit can score an applicant differently from its held-out fold model.",
            "Human review benefits cannot be measured without reviewer outcomes.",
        ],
        outputs_sha256={name: sha256((output_dir / name).read_bytes()).hexdigest() for name in OUTPUT_FILES},
    )
    (output_dir / "threshold_options_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return fixed, matched, groups, route, metadata


def main():
    """When I run this file from the terminal, I run the study and summarise what was saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORTS)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    args = parser.parse_args()
    fixed, matched, _, route, _ = run_study(args.output_dir, args.protocol)
    print(f"Saved {len(fixed)} fixed cutoffs, {len(matched)} matched model budgets and {len(route)} review workload bands.")
    print("The live app, saved model, cutoff policy and reserved test set were unchanged.")


if __name__ == "__main__":
    main()
