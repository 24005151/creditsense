"""Operating points for the selected EBM: where the false flags sit, cut-off options, a rule and cut-off budget, and the model ceiling.

Run from the project root: python -m experiments.operating_points.run

Saved DEVELOPMENT out-of-fold scores only. Nothing is fitted or rescored, the reserved split is not read and the frozen
cut-off is not changed. Cut-offs found here are chosen and scored on the same records, so they are development findings,
not independent estimates.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision_rules.rules import TARGET, counts, development_range, rule_flags
from experiments.decision_rules.run import (CUTOFF, FINAL_OOF, FOLLOWUP_OOF, TRAIN, load_development, merge_scores, sha)

RESULTS = Path(__file__).parent / "results"
ALLOWANCES = (5.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.0)  # percent of development non-defaults allowed as false flags
RULE_THRESHOLDS = (3.0, 2.0, 1.5, 1.25, 1.15, 1.0)  # decline when declared costs reach this multiple of gross monthly income
CEILING_ALLOWANCE = 1.0  # the false-flag budget for the ceiling question
CEILING_CAUGHT = 501  # "over 500" defaults caught


def cost_ratio(data):
    """Declared monthly expenses plus monthly principal, as a multiple of gross monthly income."""
    return ((data.monthly_expenses_gbp + data.loan_amount_gbp / data.loan_term_months) / (data.annual_income_gbp / 12)).to_numpy()


def false_flag_cap(allowance_percent, non_defaults):
    """Most false flags a policy may make within an allowance, rounding down."""
    return int(np.floor(allowance_percent / 100 * non_defaults + 1e-9))


def cutoff_for_cap(probability, non_default, cap, extra=None):
    """Lowest cut-off whose decisions (score at or above it, or the extra rule) stay within the false-flag cap.

    Returns None when the extra rule alone already goes over the cap. Equal scores are never split.
    """
    probability = np.asarray(probability, dtype=float)
    non_default = np.asarray(non_default, dtype=bool)
    extra = np.zeros(len(probability), dtype=bool) if extra is None else np.asarray(extra, dtype=bool)
    scores = np.unique(probability)

    def false_flags(cutoff):
        return int((((probability >= cutoff) | extra) & non_default).sum())

    if false_flags(scores[-1]) > cap:
        return None
    low, high = 0, len(scores) - 1
    while low < high:  # false flags only fall as the cut-off rises, so I can halve the search range
        middle = (low + high) // 2
        if false_flags(scores[middle]) <= cap:
            high = middle
        else:
            low = middle + 1
    return float(scores[low])


def frontier(probability, label):
    """Defaults caught and false flags at each distinct score, highest first, with equal scores kept together."""
    frame = pd.DataFrame({"p": probability, "y": label}).sort_values("p", ascending=False)
    steps = frame.groupby("p", sort=False).agg(tp=("y", "sum"), n=("y", "size"))
    steps["cum_tp"] = steps.tp.cumsum()
    steps["cum_fp"] = (steps.n - steps.tp).cumsum()
    return steps


def caught_within(steps, cap):
    """Most defaults caught without going over the false-flag cap, and the false flags used."""
    inside = steps[steps.cum_fp <= cap]
    return (int(inside.cum_tp.iloc[-1]), int(inside.cum_fp.iloc[-1])) if len(inside) else (0, 0)


def false_flags_to_reach(steps, caught):
    """Fewest false flags that still catch the target number of defaults (None if it cannot be reached)."""
    reached = steps[steps.cum_tp >= caught]
    return int(reached.cum_fp.iloc[0]) if len(reached) else None


def housing_tables(data, model_declined, current_rule):
    """False flags by housing status for the model alone and with the current rule, plus the context behind them."""
    labels = data[TARGET].to_numpy()
    non_default = labels == 0
    renters = (data.housing_status == "Renting").to_numpy()
    mortgage = (data.housing_status == "Mortgage").to_numpy()
    rows, summary = [], []
    for name, flags in {"model_only": model_declined, "model_and_current_rule": model_declined | current_rule}.items():
        total = int((flags & non_default).sum())
        for group in sorted(data.housing_status.unique()):
            mask = (data.housing_status == group).to_numpy()
            false_flags, group_non_defaults = int((flags & non_default & mask).sum()), int((non_default & mask).sum())
            rows.append({"policy": name, "housing_status": group, "applicants": int(mask.sum()),
                         "non_defaults": group_non_defaults, "false_flags": false_flags,
                         "fpr": false_flags / group_non_defaults, "share_of_false_flags": false_flags / total,
                         "share_of_non_defaults": group_non_defaults / int(non_default.sum())})
        mortgage_rate = (flags & non_default & mortgage).sum() / (non_default & mortgage).sum()
        matched = (total - (flags & non_default & renters).sum() + mortgage_rate * (non_default & renters).sum()) / non_default.sum()
        summary.append({"policy": name, "false_flags": total, "fpr": total / int(non_default.sum()),
                        "fpr_if_renters_matched_mortgage_holders": float(matched)})
    ratio = cost_ratio(data)
    context = (data.assign(default=labels, fails_current_rule=current_rule)
               .groupby("housing_status").agg(applicants=("default", "size"), default_rate=("default", "mean"),
                                              share_failing_current_rule=("fails_current_rule", "mean")))
    context["median_cost_ratio_of_repaid"] = data[non_default].assign(cost_ratio=ratio[non_default]).groupby("housing_status").cost_ratio.median()
    return pd.DataFrame(rows), pd.DataFrame(summary), context.reset_index()


def group_fpr(flags, non_default, mask):
    return float((flags & non_default & mask).sum() / (non_default & mask).sum())


def cutoff_options(data, probability):
    """What each false-flag allowance would need from the cut-off, and what it costs in defaults caught."""
    labels = data[TARGET].to_numpy()
    non_default, default = labels == 0, labels == 1
    amount = data.loan_amount_gbp.to_numpy()
    renters, mortgage = (data.housing_status == "Renting").to_numpy(), (data.housing_status == "Mortgage").to_numpy()
    female, male = (data.sex == "Female").to_numpy(), (data.sex == "Male").to_numpy()
    rows = []
    for allowance in ALLOWANCES:
        cap = false_flag_cap(allowance, int(non_default.sum()))
        cutoff = cutoff_for_cap(probability, non_default, cap)
        flags = probability >= cutoff
        result = counts(labels, flags)
        rows.append({"allowance_percent": allowance, "false_flag_cap": cap, "cutoff": cutoff, "caught": result["tp"],
                     "recall": result["recall"], "false_flags": result["fp"], "fpr": result["fpr"],
                     "precision": result["precision"], "missed_defaults": result["fn"],
                     "renters_fpr": group_fpr(flags, non_default, renters), "mortgage_fpr": group_fpr(flags, non_default, mortgage),
                     "female_minus_male_fpr": group_fpr(flags, non_default, female) - group_fpr(flags, non_default, male),
                     "loan_value_of_false_flags": float(amount[flags & non_default].sum()),
                     "loan_value_of_missed_defaults": float(amount[default & ~flags].sum())})
    return pd.DataFrame(rows)


def budget_split(data, probability, bounds):
    """Add a rule on top of the model and re-set the cut-off so the whole policy stays inside the 5% allowance."""
    labels = data[TARGET].to_numpy()
    non_default, default = labels == 0, labels == 1
    cap = false_flag_cap(5.0, int(non_default.sum()))
    ratio = cost_ratio(data)
    renters, mortgage = (data.housing_status == "Renting").to_numpy(), (data.housing_status == "Mortgage").to_numpy()
    rules = {"none (model only)": np.zeros(len(data), dtype=bool)}
    rules.update({f"declared costs at least {t} x income": ratio >= t for t in RULE_THRESHOLDS})
    rules["monthly principal alone at least income"] = rule_flags(data, bounds)["repayment_only"]
    rows = []
    for name, rule in rules.items():
        cutoff = cutoff_for_cap(probability, non_default, cap, extra=rule)
        row = {"rule": name, "false_flag_cap": cap, "rule_alone_false_flags": int((rule & non_default).sum())}
        if cutoff is None:
            rows.append({**row, "feasible": False})
            continue
        flags = (probability >= cutoff) | rule
        rows.append({**row, "feasible": True, "cutoff": cutoff, "caught": int((flags & default).sum()),
                     "false_flags": int((flags & non_default).sum()),
                     "renters_fpr": group_fpr(flags, non_default, renters), "mortgage_fpr": group_fpr(flags, non_default, mortgage),
                     "approved_with_cost_ratio_at_least_1": int((~flags & (ratio >= 1.0)).sum())})
    return pd.DataFrame(rows)


def model_ceiling(final_scores, final_labels, followup):
    """For every saved model variant: defaults caught within 1% false flags, and false flags needed for over 500 caught."""
    cap = false_flag_cap(CEILING_ALLOWANCE, int((final_labels == 0).sum()))
    sources = {"final_ebm_frozen": (final_scores, final_labels)}
    for name, part in followup[followup.candidate != "majority_approve_all"].groupby("candidate", sort=False):
        sources[name] = (part.probability.to_numpy(), part[TARGET].to_numpy())
    rows = []
    for name, (scores, labels) in sources.items():
        steps = frontier(scores, labels)
        caught, used = caught_within(steps, cap)
        needed = false_flags_to_reach(steps, CEILING_CAUGHT)
        non_defaults = int((labels == 0).sum())
        rows.append({"model": name, "false_flag_cap": cap, "caught_within_cap": caught, "false_flags_used": used,
                     "recall_within_cap": caught / int((labels == 1).sum()), "false_flags_needed_for_501_caught": needed,
                     "fpr_needed_for_501_caught": None if needed is None else needed / non_defaults})
    return pd.DataFrame(rows).sort_values("caught_within_cap", ascending=False).reset_index(drop=True)


def pct(value, digits=2):
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}%"


def money(value):
    return f"£{value / 1e6:.2f}m"


def write_report(by_group, summary, context, options, budget, ceiling):
    lines = ["# Operating points for the selected EBM", "", "Review date: 2026-11-27", "",
             "Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed and the "
             "reserved split was not read. Cut-offs here are chosen and scored on the same records, so every figure is a development "
             "finding, not an independent estimate. Loan values are the amounts requested, not losses.", "",
             "## Where the false flags sit by housing status", "",
             "| Policy | Housing status | Non-defaults | False flags | FPR | Share of false flags | Share of non-defaults |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.policy} | {r.housing_status} | {r.non_defaults} | {r.false_flags} | {pct(r.fpr)} | {pct(r.share_of_false_flags, 1)} | {pct(r.share_of_non_defaults, 1)} |"
              for r in by_group.itertuples()]
    lines += ["", "| Policy | False flags | FPR | FPR if renters had the mortgage holders' rate |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {r.policy} | {r.false_flags} | {pct(r.fpr)} | {pct(r.fpr_if_renters_matched_mortgage_holders)} |" for r in summary.itertuples()]
    lines += ["", "| Housing status | Applicants | Default rate | Fail the current cashflow rule | Median cost ratio of those who repaid |",
              "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.housing_status} | {r.applicants} | {pct(r.default_rate, 1)} | {pct(r.share_failing_current_rule, 1)} | {r.median_cost_ratio_of_repaid:.3f} |"
              for r in context.itertuples()]
    lines += ["", "## Cut-off options for the model alone", "",
              "| Allowance | Cut-off | Defaults caught | Recall | False flags | FPR | Precision | Renters FPR | Mortgage FPR | Female minus male (points) | Loan value of false flags | Loan value of missed defaults |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.allowance_percent:g}% | {r.cutoff:.4f} | {r.caught} | {pct(r.recall)} | {r.false_flags} | {pct(r.fpr)} | {pct(r.precision)} | "
              f"{pct(r.renters_fpr)} | {pct(r.mortgage_fpr)} | {100 * r.female_minus_male_fpr:.2f} | {money(r.loan_value_of_false_flags)} | {money(r.loan_value_of_missed_defaults)} |"
              for r in options.itertuples()]
    lines += ["", "## A rule and the cut-off sharing the 5% allowance", "",
              "The cut-off is re-set for each rule so the whole policy makes no more false flags than 5% of the development non-defaults allows. "
              "A rule that alone makes more false flags than that cannot fit.", "",
              "| Rule | False flags the rule makes alone | Cut-off | Defaults caught | False flags | Renters FPR | Mortgage FPR | Approved with cost ratio of 1.0 or more |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in budget.itertuples():
        if r.feasible:
            lines.append(f"| {r.rule} | {r.rule_alone_false_flags} | {r.cutoff:.4f} | {int(r.caught)} | {int(r.false_flags)} | {pct(r.renters_fpr)} | {pct(r.mortgage_fpr)} | {int(r.approved_with_cost_ratio_at_least_1)} |")
        else:
            lines.append(f"| {r.rule} | {r.rule_alone_false_flags} | does not fit | | | | | |")
    lines += ["", "## How far any saved model gets with 1% false flags", "",
              f"1% of the development non-defaults allows {int(ceiling.false_flag_cap.iloc[0])} false flags. Catching over 500 defaults is {CEILING_CAUGHT} or more.", "",
              "| Model | Defaults caught within 1% | Recall | False flags needed for 501 caught | FPR needed |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.model} | {r.caught_within_cap} | {pct(r.recall_within_cap, 1)} | {'n/a' if pd.isna(r.false_flags_needed_for_501_caught) else int(r.false_flags_needed_for_501_caught)} | {pct(r.fpr_needed_for_501_caught)} |"
              for r in ceiling.itertuples()]
    lines += ["", "Scores for the other variants are pooled out-of-fold probabilities from the earlier follow-up study, and ties are never split. "
              "No monetary cost model was supplied, so these tables show trade-offs and do not choose an allowance."]
    return "\n".join(lines) + "\n"


def main(results_dir=RESULTS):
    results_dir = Path(results_dir)
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"{results_dir} already holds results; I do not overwrite them.")
    results_dir.mkdir(parents=True, exist_ok=True)
    train = load_development()
    (results_dir / "protocol.json").write_text(json.dumps({
        "allowances_percent": ALLOWANCES, "rule_thresholds": RULE_THRESHOLDS, "ceiling_allowance_percent": CEILING_ALLOWANCE,
        "ceiling_caught": CEILING_CAUGHT, "frozen_cutoff": CUTOFF,
        "files": {"train": sha(TRAIN), "final_oof": sha(FINAL_OOF), "followup_oof": sha(FOLLOWUP_OOF)},
        "reserved_split_read": False, "predictor_refitted": False}, indent=2))

    final = merge_scores(train, pd.read_csv(FINAL_OOF, usecols=["application_id", "probability", "flagged"]), "Final scores")
    probability = final.probability.to_numpy()
    model_declined = probability >= CUTOFF
    if not np.array_equal(model_declined, final.flagged.to_numpy().astype(bool)):
        raise ValueError("The frozen cut-off does not reproduce the saved model decisions.")
    bounds = development_range(final)
    current = rule_flags(final, bounds)["current"]

    by_group, summary, context = housing_tables(final, model_declined, current)
    options = cutoff_options(final, probability)
    budget = budget_split(final, probability, bounds)
    followup = pd.read_csv(FOLLOWUP_OOF, usecols=["candidate", "probability", TARGET])
    ceiling = model_ceiling(probability, final[TARGET].to_numpy(), followup)

    five = options[options.allowance_percent == 5.0].iloc[0]
    if (five.caught, five.false_flags) != (511, 178) or abs(five.cutoff - CUTOFF) > 1e-9:
        raise ValueError("The 5% row does not reproduce the frozen model's 511 caught and 178 false flags.")
    if int(ceiling[ceiling.model == "final_ebm_frozen"].caught_within_cap.iloc[0]) != 225:
        raise ValueError("The frozen model does not reproduce 225 caught within 1% false flags.")

    for name, table in {"housing_false_flags": by_group, "housing_summary": summary, "housing_context": context,
                        "cutoff_options": options, "budget_split": budget, "model_ceiling": ceiling}.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    (results_dir / "report.md").write_text(write_report(by_group, summary, context, options, budget, ceiling))
    print((results_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
