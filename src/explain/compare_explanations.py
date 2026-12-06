"""I compare SHAP and LIME on documented inputs without final-test evaluation."""

import argparse
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.model.app_policy import load_app_policy
from src.core.config import ROOT
from src.model.predict_applicant import FICTIONAL_APPLICANTS, _group_name, load_pipeline
from src.explain.explain_shap import REFERENCE_PATH as SHAP_REFERENCE_PATH
from src.explain.explain_shap import explain_application as explain_shap
from src.explain.explain_shap import load_reference as load_shap_reference


DEFAULT_SEEDS = (42, 43, 44, 45, 46)
ZERO_TOLERANCE = 1e-8
COMPARE_COLUMNS = ["reason", "shap_log_odds", "lime_probability_contribution", "same_direction"]


def group_contributions(values, value_column):
    """I sum the same transformed features into the app's documented reason groups."""
    required = {"feature", value_column}
    if not required.issubset(values.columns) or not values["feature"].is_unique:
        raise ValueError("Each transformed feature needs one explanation value.")
    if not np.isfinite(values[value_column].to_numpy(dtype=float)).all():
        raise ValueError("Explanation values must be finite.")
    grouped = values.assign(reason=values.feature.map(_group_name))
    return grouped.groupby("reason", sort=True)[value_column].sum()


def positive_top_groups(values, top_k=3, zero_tolerance=ZERO_TOLERANCE):
    """This gives me positive groups, breaking equal-value ties by reason name."""
    if top_k < 1 or zero_tolerance < 0:
        raise ValueError("The top-group count and zero tolerance must be valid.")
    ranked = sorted(
        ((str(name), float(value)) for name, value in values.items() if value > zero_tolerance),
        key=lambda item: (-item[1], item[0]),
    )
    return [name for name, _ in ranked[:top_k]]


def top_group_agreement(first, second, top_k=3, zero_tolerance=ZERO_TOLERANCE):
    """I compare positive reason sets without equating the methods' value magnitudes."""
    first_top = positive_top_groups(first, top_k, zero_tolerance)
    second_top = positive_top_groups(second, top_k, zero_tolerance)
    shared, union = set(first_top) & set(second_top), set(first_top) | set(second_top)
    return {
        "first_top": first_top, "second_top": second_top,
        "shared_positive_groups": len(shared), "positive_group_union": len(union),
        "positive_top_jaccard": len(shared) / len(union) if union else None,
    }


def sign_agreement(first, second, zero_tolerance=ZERO_TOLERANCE):
    """I count signs across matching groups, excluding groups negligible in both."""
    if not first.index.is_unique or not second.index.is_unique or set(first.index) != set(second.index):
        raise ValueError("Sign comparison needs the same unique reason groups.")
    second = second.reindex(first.index)
    first_sign = np.where(first.abs() <= zero_tolerance, 0, np.sign(first)).astype(int)
    second_sign = np.where(second.abs() <= zero_tolerance, 0, np.sign(second)).astype(int)
    selected = (first_sign != 0) | (second_sign != 0)
    count = int(selected.sum())
    matching = int(((first_sign == second_sign) & selected).sum())
    return {
        "sign_groups_compared": count, "sign_groups_agree": matching,
        "group_sign_agreement": matching / count if count else None,
    }


def group_lime(values):
    """I group the retained LIME comparison terms without dropping any features."""
    return group_contributions(values, "lime_contribution").rename("lime_contribution").reset_index()


def compare_groups(shap_reasons, lime_groups):
    """This gives me a display table and agreement counts, preserving each method's units."""
    first = shap_reasons.set_index("reason")["shap_value"]
    second = lime_groups.set_index("reason")["lime_contribution"]
    signs = sign_agreement(first, second)
    ranked = top_group_agreement(first, second)
    second = second.reindex(first.index)
    first_sign = np.where(first.abs() <= ZERO_TOLERANCE, 0, np.sign(first)).astype(int)
    second_sign = np.where(second.abs() <= ZERO_TOLERANCE, 0, np.sign(second)).astype(int)
    table = pd.DataFrame({
        "reason": first.index,
        "shap_log_odds": first.to_numpy(),
        "lime_probability_contribution": second.to_numpy(),
        "same_direction": [bool(a == b) if a != 0 or b != 0 else None for a, b in zip(first_sign, second_sign)],
    }, columns=COMPARE_COLUMNS)
    return table, {
        "positive_top3_overlap": ranked["shared_positive_groups"],
        "shap_top3": ranked["first_top"], "lime_top3": ranked["second_top"],
        "positive_top3_jaccard": ranked["positive_top_jaccard"],
        "same_direction_count": signs["sign_groups_agree"],
        "compared_group_count": signs["sign_groups_compared"],
    }


def load_comparison_inputs():
    """I use two fictional examples and the already documented development record."""
    cases = {
        name: {"record": deepcopy(record), "role": "fictional illustration"}
        for name, record in FICTIONAL_APPLICANTS.items()
    }
    failure_path = ROOT / "reports" / "11_failure_case" / "failure_case_inputs.csv"
    failure = pd.read_csv(failure_path)
    if len(failure) != 1:
        raise ValueError("The documented development illustration must contain one record.")
    cases["Development illustration APP-004069"] = {
        "record": failure.iloc[0].to_dict(),
        "role": "development record included in the saved app model fit; not an independent test",
    }
    return cases


def _format_rate(value):
    """This gives me a rate as a percentage, or a dash when there is no value."""
    return "—" if value is None or pd.isna(value) else f"{value:.1%}"


def write_report(output_path, runs, stability, metadata):
    """I write the SHAP and LIME comparison report from the saved runs and stability results."""
    lines = [
        "# SHAP and LIME comparison", "", "Comparison recorded 19 November 2026; app selection updated 20 November 2026.", "",
        "I compared both explanation methods on the same saved logistic model and the same "
        "47 transformed inputs. I used the two fictional app examples and APP-004069, the "
        "already documented development illustration. These three deliberately chosen cases "
        "are not a representative evaluation sample. The app model's fit includes APP-004069; "
        "its score here is not the held-out fold score or an independent performance result. "
        "The reserved final test set was not read.", "",
        "## What each method explains", "",
        "| Method | Output explained | Values and starting point | Fit at this application |",
        "| --- | --- | --- | --- |",
        "| SHAP LinearExplainer | Default log-odds | Reference-centred values plus expected log-odds | Exact reconstruction for this linear model |",
        "| LIME tabular classification | Default probability | Weighted local surrogate terms plus its fitted intercept | Approximation measured against the actual model probability |", "",
        "I compare signs and the overlap of positive reason groups. I do not directly compare "
        "the numerical magnitudes of SHAP log-odds values with LIME probability-unit terms. "
        "Their different output scales and baselines mean that agreement is descriptive; "
        "SHAP is not a ground-truth ranking against which LIME is being scored. "
        "[SHAP documentation](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html) · "
        "[LIME tabular documentation](https://lime-ml.readthedocs.io/en/latest/lime.html#module-lime.lime_tabular)", "",
        "LIME's numeric terms multiply a fitted local weight by the application's scaled "
        "numeric coordinate. For each binary or one-hot column, its interpretable coordinate "
        "indicates whether a perturbed value matches this application's value. That coordinate "
        "is one at the explained application, including when its original indicator is zero. "
        "Grouping these match effects can therefore give a different ranking from the "
        "mean-centred SHAP grouping. It does not mean that an absent category was entered "
        "as present in the actual application.", "",
        "## Settings", "",
        f"LIME uses {metadata['num_samples']:,} perturbed samples per explanation, all 47 "
        "features, no continuous-feature discretisation and the same development reference "
        f"statistics for every run. I repeated it with seeds {', '.join(map(str, metadata['seeds']))}. "
        "The live view fixes seed 42 for repeatable results. A fixed seed does not establish "
        "stability across different sampled neighbourhoods.", "",
        "I group the transformed terms using the same 19 reason groups in both methods. "
        "The top-three comparison uses only positive group sums. For each method's own units, "
        f"an absolute value at or below {metadata['zero_tolerance']:g} is treated as zero. "
        "Sign agreement excludes groups negligible in both methods; a negligible group in "
        "only one method counts as disagreement. Ties are broken by reason name. "
        "Top-three Jaccard is the size of the shared set divided by the union; it is undefined "
        "when both sets are empty.", "",
        "## Same-application fit and agreement", "",
        "| Case | Model risk | LIME risk range across seeds | LIME absolute error range, pp | Training-neighbourhood R² range | Shared positive top-three groups | Group sign agreement range |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, group in runs.groupby("example", sort=False):
        lines.append(
            f"| {name} | {group.model_probability.iloc[0]:.4%} | "
            f"{group.lime_local_probability.min():.4%}–{group.lime_local_probability.max():.4%} | "
            f"{group.lime_absolute_error_pp.min():.3f}–{group.lime_absolute_error_pp.max():.3f} | "
            f"{group.lime_weighted_training_r2.min():.4f}–{group.lime_weighted_training_r2.max():.4f} | "
            f"{group.shared_positive_groups.min()}–{group.shared_positive_groups.max()} / 3 | "
            f"{_format_rate(group.group_sign_agreement.min())}–{_format_rate(group.group_sign_agreement.max())} |"
        )
    lines += [
        "", f"The maximum SHAP reconstruction error across these cases is "
        f"{runs.shap_absolute_error_pp.max():.3g} percentage points. LIME's local probability "
        "is the surrogate's approximation, not another credit-risk prediction or a replacement "
        "for the saved model's probability. I report its absolute difference from that model "
        "in percentage points. LIME's R² is the weighted fit on the neighbourhood used to train "
        "its surrogate. It is not held-out model accuracy, validation recall, or an independent "
        "measure of explanation fidelity on new perturbations.", "",
        f"At the app's provisional {metadata['candidate_cutoff']:.2%} cutoff, the saved model "
        "flags the fictional flagged example. "
        f"LIME's approximate probability would give a different flag in "
        f"{int(runs.loc[runs.example.eq('Flagged example'), 'lime_approximation_changes_flag'].sum())} "
        f"of its {len(metadata['seeds'])} seed runs if it were substituted for the real model score. "
        "The app therefore keeps its actual model probability and decision. The LIME estimate "
        "is displayed only as an explanation-quality check.", "",
        "## Fidelity on fresh mathematical neighbors", "",
        f"For each fitted LIME surrogate, I generated {metadata['neighborhood_check_samples']:,} "
        "fresh neighbours with a separate random seed and compared the surrogate probability "
        "against the saved logistic model on those vectors. The checks use the same sampling "
        "distribution and kernel as the fitted neighbourhood but new random draws. They are "
        "independent of fitting the local surrogate, conditional on this procedure; they are "
        "not new real applicants or independent credit-risk outcome validation.", "",
        "| Case | Fresh-neighbourhood weighted MAE range, pp | Fresh-neighbourhood weighted R² range |",
        "| --- | ---: | ---: |",
    ]
    for name, group in runs.groupby("example", sort=False):
        lines.append(
            f"| {name} | {group.lime_fresh_weighted_mae_pp.min():.3f}–{group.lime_fresh_weighted_mae_pp.max():.3f} | "
            f"{group.lime_fresh_weighted_r2.min():.4f}–{group.lime_fresh_weighted_r2.max():.4f} |"
        )
    lines += [
        "", "A high neighbourhood R² can coexist with a material error at the application itself. "
        "I therefore report both measures. These checks quantify approximation of the saved "
        "model on generated vectors, not whether the model is correct about default outcomes.", "",
        "## Repeatability and seed sensitivity", "",
        "| Case | Pairwise top-three Jaccard across LIME seeds | Distinct positive top-three sets |",
        "| --- | ---: | ---: |",
    ]
    for name, group in runs.groupby("example", sort=False):
        pairs = stability.loc[stability.example.eq(name)]
        distinct = len({tuple(sorted(json.loads(value))) for value in group.lime_positive_top_three})
        lines.append(
            f"| {name} | {_format_rate(pairs.positive_top_jaccard.min())}–"
            f"{_format_rate(pairs.positive_top_jaccard.max())} | {distinct} |"
        )
    lines += [
        "", "The saved group-dispersion table records each LIME group's mean, sample standard "
        "deviation, minimum and maximum across seeds. These five seeds assess sensitivity "
        "to this sampling procedure only. They do not cover a different kernel width, "
        "neighborhood design, reference population, feature representation or fitted model.", "",
        "## Interpretation and choice", "",
        "**20 November selection:** I selected SHAP for the live app and removed LIME from "
        "its scoring route and display. I retained this offline comparison, its code, reference "
        "and saved results as evidence for the choice. "
        "[Selection rationale](explanation_selection.md)", "",
        "I use SHAP as the source of the applicant notice because its values exactly "
        "reconstruct this logistic model's log-odds relative to an explicit reference. "
        "LIME provides a separate local probability approximation in this offline comparison, "
        "with its fit error and neighbourhood R² recorded. Exact reconstruction alone does not establish "
        "that a reference or reason grouping is the best explanation for an applicant.", "",
        "Both approaches explain transformed features. Their independent perturbation assumptions "
        "can break dependencies between income and its ratios and can produce impossible "
        "combinations of one-hot categories. LIME's neighbourhood therefore consists of mathematical "
        "model-input vectors, not necessarily valid loan applications. This comparison does not "
        "claim that the grouped terms are separately calculated Shapley values for the original "
        "20 inputs, causal effects, actions an applicant should take, or evidence of fair treatment.", "",
        "Neither explainer changes the model score, cutoff or false-flag rate. The existing "
        "[false-flag review](../06_false_flags/false_flag_review.md) keeps the 68 fewer false flags and 88 additional "
        "missed defaults under the higher candidate cutoff separate from explanation quality.", "",
        "## Reproduce", "", "```bash", "python -m src.explain.explain_lime", "python -m src.explain.compare_explanations", "```", "",
        "The first command prepares development-only LIME reference statistics. The second "
        "uses the saved model, saved explanation references and the three documented inputs. "
        "It writes this report and the following reproducible evidence:", "",
        "- `explanation_comparison_runs.csv`: individual seed results and group agreement.",
        "- `explanation_comparison_groups.csv`: every group's values for both methods, with units retained.",
        "- `explanation_comparison_stability.csv`: all within-case seed-pair top-three comparisons.",
        "- `explanation_comparison_dispersion.csv`: LIME group variation across seeds.",
        "- `explanation_comparison_metadata.json`: model/reference hashes, settings and source provenance.", "",
    ]
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def compare_explanations(output_dir, seeds=DEFAULT_SEEDS, num_samples=5000):
    """I run a descriptive comparison without final-test data or a credit-model refit."""
    from src.explain.explain_lime import REFERENCE_PATH as LIME_REFERENCE_PATH
    from src.explain.explain_lime import explain_application as explain_lime
    from src.explain.explain_lime import load_reference as load_lime_reference

    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Stability comparison needs at least two distinct seeds.")
    pipeline = load_pipeline()
    policy = load_app_policy()
    shap_reference = load_shap_reference(pipeline)
    lime_reference = load_lime_reference(pipeline)
    if (shap_reference["feature_names"] != lime_reference["feature_names"]
            or shap_reference["background_file_sha256"] != lime_reference["background_file_sha256"]
            or shap_reference["background_rows"] != lime_reference["background_rows"]):
        raise ValueError("Both methods must use the same development population and feature order.")
    cases = load_comparison_inputs()
    run_rows, group_rows, stability_rows = [], [], []
    for name, case in cases.items():
        frame = pd.DataFrame([case["record"]])
        shap_result = explain_shap(pipeline, frame, shap_reference)
        shap_groups = group_contributions(shap_result["values"], "shap_value")
        probability = shap_result["probability"]
        shap_reconstruction = float(expit(shap_result["base_value"] + shap_result["values"].shap_value.sum()))
        lime_by_seed = {}
        for seed in seeds:
            result = explain_lime(pipeline, frame, lime_reference, seed=seed, num_samples=num_samples,
                                  evaluate_neighborhood=True)
            if not np.isclose(probability, result["true_probability"], rtol=0, atol=1e-12):
                raise ValueError("Both explanations must refer to the same saved model probability.")
            lime_groups = group_contributions(result["values"], "lime_contribution")
            lime_by_seed[seed] = lime_groups
            agreement = top_group_agreement(shap_groups, lime_groups)
            run_rows.append({
                "example": name, "role": case["role"], "seed": seed, "num_samples": num_samples,
                "model_probability": probability, "shap_reconstructed_probability": shap_reconstruction,
                "shap_absolute_error_pp": abs(probability - shap_reconstruction) * 100,
                "lime_local_probability": result["local_probability"],
                "lime_absolute_error_pp": abs(probability - result["local_probability"]) * 100,
                "lime_weighted_training_r2": result["weighted_training_r2"],
                "lime_fresh_weighted_mae_pp": result["neighborhood_weighted_mae"] * 100,
                "lime_fresh_weighted_r2": result["neighborhood_weighted_r2"],
                "lime_fresh_check_seed": result["neighborhood_check_seed"],
                "lime_fresh_check_samples": result["neighborhood_check_samples"],
                "candidate_cutoff": policy["cutoff"],
                "actual_model_flag": bool(probability >= policy["cutoff"]),
                "lime_approximate_flag": bool(result["local_probability"] >= policy["cutoff"]),
                "lime_approximation_changes_flag": bool(
                    (probability >= policy["cutoff"]) != (result["local_probability"] >= policy["cutoff"])
                ),
                "shap_positive_top_three": json.dumps(agreement.pop("first_top")),
                "lime_positive_top_three": json.dumps(agreement.pop("second_top")),
                **agreement, **sign_agreement(shap_groups, lime_groups),
            })
            for reason in shap_groups.index:
                group_rows.append({
                    "example": name, "seed": seed, "reason": reason,
                    "shap_log_odds": float(shap_groups[reason]),
                    "lime_probability_contribution": float(lime_groups[reason]),
                })
        for first, second in combinations(seeds, 2):
            agreement = top_group_agreement(lime_by_seed[first], lime_by_seed[second])
            stability_rows.append({
                "example": name, "first_seed": first, "second_seed": second,
                **{key: value for key, value in agreement.items() if key not in {"first_top", "second_top"}},
            })
    runs, groups, stability = map(pd.DataFrame, (run_rows, group_rows, stability_rows))
    dispersion = groups.groupby(["example", "reason"], sort=False).lime_probability_contribution.agg(
        ["mean", "std", "min", "max"],
    ).reset_index()
    metadata = {
        "review_date": "2026-11-19", "comparison_scope": "three documented illustrations; not a representative evaluation",
        "live_explanation_selection": {"date": "2026-11-20", "method": "SHAP", "lime_role": "offline comparison"},
        "model_file": "models/logistic_baseline.joblib", "model_sha256": shap_reference["model_sha256"],
        "shap_reference_sha256": sha256(Path(SHAP_REFERENCE_PATH).read_bytes()).hexdigest(),
        "lime_reference_sha256": sha256(Path(LIME_REFERENCE_PATH).read_bytes()).hexdigest(),
        "failure_inputs_sha256": sha256((ROOT / "reports" / "11_failure_case" / "failure_case_inputs.csv").read_bytes()).hexdigest(),
        "seeds": list(seeds), "num_samples": num_samples, "zero_tolerance": ZERO_TOLERANCE,
        "candidate_cutoff": policy["cutoff"],
        "transformed_features": len(shap_reference["feature_names"]), "reason_groups": len(shap_groups),
        "shap_units": "log_odds", "lime_units": "probability",
        "lime_fit_metric": "weighted training-neighborhood R2; not held-out fidelity",
        "lime_settings": {key: value for key, value in result["settings"].items() if key != "seed"},
        "neighborhood_check_samples": int(result["neighborhood_check_samples"]),
        "fresh_fidelity_scope": "new mathematical neighbors, same sampler and kernel; not real-applicant or outcome validation",
        "test_set_used": False, "credit_model_refitted": False,
        "package_versions": {name: version(name) for name in ["lime", "shap", "scikit-learn", "numpy", "pandas"]},
        "source_sha256": {
            name: sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest()
            for name in ["explain/compare_explanations.py", "explain/explain_lime.py", "explain/explain_shap.py", "model/predict_applicant.py"]
        },
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in [("runs", runs), ("groups", groups), ("stability", stability), ("dispersion", dispersion)]:
        table.to_csv(output_dir / f"explanation_comparison_{name}.csv", index=False, float_format="%.12g")
    (output_dir / "explanation_comparison_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(output_dir / "explanation_comparison.md", runs, stability, metadata)
    return runs


def main():
    """When I run this file from the terminal, I run the comparison and say how many cases and seeds were compared."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "10_explanations")
    parser.add_argument("--num-samples", type=int, default=5000)
    args = parser.parse_args()
    runs = compare_explanations(args.output_dir, num_samples=args.num_samples)
    print(f"Compared {runs.example.nunique()} documented cases across {runs.seed.nunique()} LIME seeds: {args.output_dir}")


if __name__ == "__main__":
    main()
