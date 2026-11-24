"""I check calibration and compare cutoffs using saved validation predictions.

This study was for the earlier logistic model, but three helpers here are shared by later work, including the final
model: cutoff_for_budget (how every cutoff in the project is chosen), wilson_interval (the range for a group's rate)
and newcombe_gap (the range for the gap between two groups' rates).
"""

import argparse
from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import brier_score_loss, confusion_matrix

from src.studies.compare_class_weights import VARIANTS
from src.core.config import ID_COL, ROOT, TARGET
from src.model.train_baseline import THRESHOLD, calibration_table


# I use the saved predictions from the same five folds as the weighting comparison.
PREDICTIONS_FILE = ROOT / "reports" / "04_class_weighting" / "class_weight_oof_predictions.csv"
Z_95 = NormalDist().inv_cdf(0.975)  # about 1.96, for 95% ranges


def cutoff_for_budget(scores, labels, max_false_flags):
    """I choose the lowest score cutoff that flags no more than max_false_flags non-defaulters.

    A lower cutoff flags more people, so it catches more defaults but also wrongly flags more people who repaid. I want
    the lowest cutoff that stays within the allowance. Sorting the non-defaulters' scores from highest to lowest, the
    score at position max_false_flags is the first one that must not be flagged. The cutoff is the lowest score of
    any applicant above it, so every tie at the excluded score stays unflagged and the allowance is never exceeded.
    """
    # Only applicants labelled non-defaulting can count as false flags.
    negative_scores = np.sort(scores[labels == 0])[::-1]
    if max_false_flags == len(negative_scores):
        return 0.0
    # I exclude the first score beyond the budget, including all ties at that score.
    excluded_score = negative_scores[max_false_flags]
    # The lowest score above that boundary gives the most flags within the cap.
    eligible_scores = scores[scores > excluded_score]
    return float(eligible_scores.min()) if eligible_scores.size else float("inf")


def cutoff_results(data):
    """This gives me errors for both logistic variants at three false-flag allowances, overall and by sex."""
    labels = data[TARGET].to_numpy()
    non_defaults = int((labels == 0).sum())
    # I use the false flags from the unweighted model at the starting cutoff as the reference.
    reference = int(
        (data["unweighted_probability"].ge(THRESHOLD) & data[TARGET].eq(0)).sum()
    )
    # I round the percentage budgets down so they never exceed the stated rate.
    budgets = {"5% cap": non_defaults * 5 // 100, "Reference cap": reference,
               "10% cap": non_defaults * 10 // 100}
    # I choose cutoffs on the full sample, then apply them to each audit group.
    groups = [("overall", "", data)]
    groups.extend(
        ("sex", sex if pd.notna(sex) else "Missing", group)
        for sex, group in data.groupby("sex", dropna=False, sort=True)
    )
    rows = []
    for scenario, budget in budgets.items():
        for variant in VARIANTS:
            score_column = f"{variant}_probability"
            if scenario == "Reference cap" and variant == "unweighted":
                cutoff = THRESHOLD
            else:
                cutoff = cutoff_for_budget(data[score_column].to_numpy(), labels, budget)
            for scope, sex, group in groups:
                tn, fp, fn, tp = confusion_matrix(
                    group[TARGET], group[score_column].ge(cutoff), labels=[0, 1]
                ).ravel()
                # False-positive and missed-default rates have different denominators.
                rows.append({
                    "scenario": scenario, "variant": variant, "cutoff": cutoff,
                    "overall_false_flag_cap": budget, "scope": scope, "sex": sex,
                    "applicants": len(group), "non_defaults": tn + fp, "defaults": fn + tp,
                    "false_flags": fp, "missed_defaults": fn, "detected_defaults": tp,
                    "false_positive_rate": fp / (tn + fp) if tn + fp else np.nan,
                    "false_negative_rate": fn / (fn + tp) if fn + tp else np.nan,
                    "recall": tp / (fn + tp) if fn + tp else np.nan,
                })
    return pd.DataFrame(rows)


def _plot_calibration(path, bins):
    """I draw predicted against observed default rates for each risk band."""
    fig, ax = plt.subplots(figsize=(7.2, 6.1), layout="constrained")
    # The diagonal is where mean predicted and observed rates agree.
    ax.plot([0, 1], [0, 1], "--", color="#737b86", linewidth=1.3, label="Perfect calibration")
    for variant, color, marker in [
        ("unweighted", "#176491", "o"), ("balanced", "#a14319", "s"),
    ]:
        # Empty bins have no observed rate to plot.
        points = bins.loc[bins.model.eq(variant) & bins["count"].gt(0)]
        ax.plot(points.mean_probability, points.observed_default_rate, marker=marker,
                color=color, linewidth=1.8, markersize=6, label=variant.capitalize())
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability in each bin",
           ylabel="Observed default rate", title="Calibration on held-out fold predictions")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.23)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def wilson_interval(events, total):
    """This gives me the 95% Wilson score interval for a count and its denominator.

    I use Wilson rather than the simple normal range because it stays between 0 and 1 and behaves sensibly for
    small groups and rates near zero, such as a handful of false flags among owners.
    """
    if total == 0:
        return np.nan, np.nan
    rate = events / total
    z_squared = Z_95 ** 2
    denominator = 1 + z_squared / total
    centre = (rate + z_squared / (2 * total)) / denominator
    margin = Z_95 * sqrt(rate * (1 - rate) / total + z_squared / (4 * total ** 2))
    margin /= denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def newcombe_gap(first_count, first_total, second_count, second_total):
    """This gives me the gap between two groups' rates (first minus second) with its Newcombe 95% range.

    Newcombe's method 10 builds the range for a difference from each group's Wilson range, so it inherits their
    good behaviour for small counts. A range that excludes zero suggests the gap is not just sampling noise.
    """
    if first_total == 0 or second_total == 0:
        return np.nan, np.nan, np.nan
    first = first_count / first_total
    second = second_count / second_total
    first_lower, first_upper = wilson_interval(first_count, first_total)
    second_lower, second_upper = wilson_interval(second_count, second_total)
    gap = first - second
    # I combine the Wilson distances on opposite sides of the two estimates.
    lower = gap - hypot(first - first_lower, second_upper - second)
    upper = gap + hypot(first_upper - first, second - second_lower)
    return gap, lower, upper


def _rate_interval(count, total):
    """This gives me a rate with its Wilson range, for the report."""
    if total == 0:
        return "—"
    lower, upper = wilson_interval(count, total)
    return f"{count / total:.2%} ({lower:.2%} to {upper:.2%})"


def _gap_interval(first_count, first_total, second_count, second_total):
    """This gives me a gap between two groups with its Newcombe range, in percentage points."""
    gap, lower, upper = newcombe_gap(first_count, first_total, second_count, second_total)
    if pd.isna(gap):
        return "—"
    return f"{gap * 100:+.2f} ({lower * 100:+.2f} to {upper * 100:+.2f})"


def _rate(value):
    """This gives me a rate as a percentage, or a dash when there is no value."""
    return f"{value:.2%}" if pd.notna(value) else "—"


def _write_report(path, data, bins, cutoffs):
    """I write the calibration, cutoff and fairness report."""
    observed_rate = data[TARGET].mean()
    lines = [
        "# Calibration, cutoffs and fairness",
        "",
        f"I pooled {len(data):,} held-out fold predictions from the class-weighting comparison. "
        "Each applicant has a score from a model fitted without that applicant. "
        "Both models use the same folds and keep the two income ratios.",
        "",
        "## Calibration",
        "",
        f"The observed default rate is {observed_rate:.2%}. The chart groups scores into ten "
        "equal-width bins and compares each bin's mean prediction with its observed default rate. "
        "The bin counts show how much data each point represents.",
        "",
        "![Calibration of unweighted and balanced logistic regression](figures/validation_calibration.png)",
        "",
        "| Variant | Mean predicted probability | Observed default rate | Pooled Brier score |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        scores = data[f"{variant}_probability"]
        brier = brier_score_loss(data[TARGET], scores)
        lines.append(f"| {variant.capitalize()} | {scores.mean():.2%} | {observed_rate:.2%} | {brier:.4f} |")
    lines += [
        "",
    ]
    middle = bins.loc[bins.bin_lower.eq(0.3)].set_index("model")
    lines += [
        f"In the 30–40% bin, the unweighted mean score is "
        f"{middle.loc['unweighted', 'mean_probability']:.2%} with an observed default rate of "
        f"{middle.loc['unweighted', 'observed_default_rate']:.2%}. The balanced mean is "
        f"{middle.loc['balanced', 'mean_probability']:.2%} with an observed rate of "
        f"{middle.loc['balanced', 'observed_default_rate']:.2%}.",
        "",
        "## Comparison at a common false-flag budget",
        "",
        f"The reference budget comes from unweighted logistic regression at the provisional {THRESHOLD:g} cutoff. "
        "The 5% and 10% budgets are fractions of the observed non-defaults, rounded down to whole counts. "
        "A score at or above its cutoff triggers a default flag. The fitted cutoffs use the lowest "
        "observed score above the first excluded non-default score. "
        "Scores tied at that excluded value stay together, so an actual count can fall below the cap.",
        "",
        "| Scenario | Variant | Cutoff | False-flag cap | False flags | Overall FPR | Detected defaults | Missed defaults | Recall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    overall = cutoffs.loc[cutoffs.scope.eq("overall")]
    for row in overall.itertuples(index=False):
        lines.append(
            f"| {row.scenario} | {row.variant.capitalize()} | {row.cutoff:.10f} | "
            f"{row.overall_false_flag_cap} | {row.false_flags} | {_rate(row.false_positive_rate)} | "
            f"{row.detected_defaults} | {row.missed_defaults} | {_rate(row.recall)} |"
        )
    lines += [
        "",
        "## Group errors at the candidate cutoffs",
        "",
        "I group predictions by sex for this audit. Each false-positive rate uses "
        "the group's observed non-defaults as its denominator. Each false-negative rate uses "
        "the group's observed defaults. The cutoffs apply to all applicants within each variant. "
        "The ranges in parentheses are 95% Wilson intervals. "
        "[Wilson score method](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm)",
        "",
        "| Scenario | Variant | Sex | Applicants | False flags / non-defaults | FPR (95% interval) | Missed defaults / defaults | FNR (95% interval) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    by_sex = cutoffs.loc[cutoffs.scope.eq("sex")]
    for row in by_sex.itertuples(index=False):
        fpr = _rate_interval(row.false_flags, row.non_defaults)
        fnr = _rate_interval(row.missed_defaults, row.defaults)
        lines.append(
            f"| {row.scenario} | {row.variant.capitalize()} | {row.sex} | {row.applicants} | "
            f"{row.false_flags} / {row.non_defaults} | {fpr} | "
            f"{row.missed_defaults} / {row.defaults} | {fnr} |"
        )
    lines += [
        "",
        "## Differences between groups",
        "",
        "I calculate each gap as the Female rate minus the Male rate in percentage points. "
        "Positive values show a higher rate for Female applicants. The ranges use Newcombe's "
        "method 10 for differences between two proportions. "
        "[Newcombe (1998)](https://pubmed.ncbi.nlm.nih.gov/9595617/)",
        "",
        "| Scenario | Variant | FPR gap (95% interval), pp | FNR gap (95% interval), pp |",
        "| --- | --- | ---: | ---: |",
    ]
    for (scenario, variant), group in by_sex.groupby(["scenario", "variant"], sort=False):
        group = group.set_index("sex")
        if not {"Female", "Male"}.issubset(group.index):
            continue
        female, male = group.loc["Female"], group.loc["Male"]
        fpr_gap = _gap_interval(female.false_flags, female.non_defaults, male.false_flags, male.non_defaults)
        fnr_gap = _gap_interval(female.missed_defaults, female.defaults, male.missed_defaults, male.defaults)
        lines.append(f"| {scenario} | {variant.capitalize()} | {fpr_gap} | {fnr_gap} |")
    lines += [
        "",
        "These are approximate intervals for individual comparisons, conditional on the saved "
        "validation scores and cutoffs. The folds share training rows, and the candidate cutoffs "
        "were chosen on these predictions. The intervals describe the variation suggested by "
        "the group counts under a binomial approximation. Refit and cutoff-selection uncertainty "
        "would need a separate evaluation. I am keeping the final test split reserved until I have fixed the model and cutoff.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "MPLBACKEND=Agg python -m src.studies.review_validation",
        "```",
        "",
        "The CSVs contain the calibration bins and the exact cutoffs with overall and group counts. "
        "[Calibration bins](validation_calibration.csv) · [Cutoff and fairness results](validation_cutoffs.csv)",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def review_validation(reports_dir):
    # I keep the saved score precision because a cutoff can equal an observed score.
    """I load the saved held-out predictions, check them, and build the calibration and cutoff results."""
    data = pd.read_csv(PREDICTIONS_FILE, float_precision="round_trip")
    if data[ID_COL].isna().any() or not data[ID_COL].is_unique:
        raise ValueError("Validation predictions need a unique ID per applicant.")
    if not data[TARGET].isin([0, 1]).all() or data[TARGET].nunique() != 2:
        raise ValueError("Validation predictions need both binary labels.")
    rows = []
    # I check the score range before assigning rows to the shared calibration bins.
    for variant in VARIANTS:
        scores = data[f"{variant}_probability"]
        if not scores.between(0, 1).all():
            raise ValueError(f"{variant} scores must be between zero and one.")
        rows.extend(calibration_table(data[TARGET], scores, variant))

    bins = pd.DataFrame(rows)
    cutoffs = cutoff_results(data)
    reports_dir = Path(reports_dir)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    # I save the chart with its bin counts and the cutoff results.
    bins.to_csv(reports_dir / "validation_calibration.csv", index=False, float_format="%.10f")
    cutoffs.to_csv(reports_dir / "validation_cutoffs.csv", index=False, float_format="%.10f")
    _plot_calibration(figures_dir / "validation_calibration.png", bins)
    _write_report(reports_dir / "calibration_and_cutoffs.md", data, bins, cutoffs)


def main():
    """When I run this file from the terminal, I run the review and say where the report was saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports" / "05_calibration_cutoffs")
    args = parser.parse_args()
    review_validation(args.reports_dir)
    print(f"Results saved to {args.reports_dir / 'calibration_and_cutoffs.md'}")


if __name__ == "__main__":
    main()
