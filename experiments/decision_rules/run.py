"""Compare alternative cashflow rules on saved DEVELOPMENT out-of-fold scores.

Run from the project root: python -m experiments.decision_rules.run

No model is fitted or rescored and the reserved split is not read. The frozen model's cut-off is not changed.
The result cannot be an independent estimate for any rule, because the rules are judged on the records that
were used to develop the model.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision_rules.rules import (NEEDED, RULES, TARGET, counts, development_range, group_table,
                                              ratio_bands, rule_flags, rule_table)

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "processed" / "train.csv"
FINAL_OOF = ROOT / "reports" / "14_final_model" / "final_model_oof_predictions.csv"
FOLLOWUP_OOF = ROOT / "experiments" / "income_loan_followup" / "results" / "oof_predictions.csv"
RESULTS = Path(__file__).parent / "results"
CUTOFF = 0.5499752098111433  # the frozen cut-off for the selected EBM
EXPECTED_CURRENT = {"tp": 810, "fp": 704}  # the Entry 46 audit of the current rule with the frozen model

# Judged before computing: what each table is for and what would count as evidence.
CRITERIA = [
    "A rule must still decline an application whose monthly principal alone reaches gross monthly income.",
    "Primary comparison: the frozen EBM at its frozen cut-off, with each rule added on top of the model's own decisions.",
    "Report false flags, defaults caught, the default rate among the applications each rule adds, and the default rate among those approved.",
    "Report false-positive rates for sex and housing status. Do not choose a rule only because its false-flag count is lowest.",
    "A rule is a policy choice: a lower false-flag count does not show that the applications it releases are affordable.",
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_development(path=TRAIN):
    """Read only the development split; refuse anything that is not train.csv."""
    if Path(path).name != "train.csv":
        raise ValueError("Only the development split (train.csv) may be read; the reserved split is not used.")
    columns = NEEDED + ["sex", "housing_status"]
    return pd.read_csv(path, usecols=lambda c: c in columns)


def merge_scores(train, scores, name):
    """Attach saved scores to the development records, one row each."""
    if scores.application_id.duplicated().any() or set(scores.application_id) != set(train.application_id):
        raise ValueError(f"{name} must hold each development application exactly once.")
    return train.merge(scores, on="application_id", validate="one_to_one", suffixes=("", "_saved"))


def main(results_dir=RESULTS):
    results_dir = Path(results_dir)
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"{results_dir} already holds results; I do not overwrite them.")
    results_dir.mkdir(parents=True, exist_ok=True)

    train = load_development()
    bounds = development_range(train)
    (results_dir / "protocol.json").write_text(json.dumps({
        "rules": RULES, "criteria": CRITERIA, "development_range": bounds, "frozen_cutoff": CUTOFF,
        "files": {"train": sha(TRAIN), "final_oof": sha(FINAL_OOF), "followup_oof": sha(FOLLOWUP_OOF)},
        "reserved_split_read": False, "predictor_refitted": False}, indent=2))

    final = merge_scores(train, pd.read_csv(FINAL_OOF, usecols=["application_id", "probability", "flagged"]), "Final scores")
    model_declined = final.probability.to_numpy() >= CUTOFF
    if not np.array_equal(model_declined, final.flagged.to_numpy().astype(bool)):
        raise ValueError("The frozen cut-off does not reproduce the saved model decisions.")
    flags = rule_flags(final, bounds)

    primary = rule_table(final, model_declined, flags)
    current = primary[primary.rule == "current"].iloc[0]
    if (current.tp, current.fp) != (EXPECTED_CURRENT["tp"], EXPECTED_CURRENT["fp"]):
        raise ValueError("The current rule does not reproduce the 810 / 704 audit result.")
    none = primary[primary.rule == "none"].iloc[0]
    if (none.tp, none.fp) != (511, 178):
        raise ValueError("The model-only result does not reproduce 511 / 178.")
    groups = group_table(final, model_declined, flags)
    bands = ratio_bands(final, model_declined)

    # The same rules on the other model families, each at its own 5% model-only cut-off from the earlier study.
    follow = pd.read_csv(FOLLOWUP_OOF, usecols=["application_id", "candidate", "gate_decline", "model_5pct_model_flag"])
    follow = follow[follow.candidate != "majority_approve_all"]
    others = []
    for candidate, part in follow.groupby("candidate", sort=False):
        frame = merge_scores(train, part[["application_id", "gate_decline", "model_5pct_model_flag"]], candidate)
        candidate_flags = rule_flags(frame, bounds)
        if not np.array_equal(candidate_flags["current"], frame.gate_decline.to_numpy().astype(bool)):
            raise ValueError(f"The current rule does not match the saved gate for {candidate}.")
        table = rule_table(frame, frame.model_5pct_model_flag.to_numpy().astype(bool), candidate_flags)
        others.append(table.assign(model=candidate))
    others = pd.concat(others, ignore_index=True)

    primary.to_csv(results_dir / "primary_rules.csv", index=False)
    groups.to_csv(results_dir / "group_rules.csv", index=False)
    bands.to_csv(results_dir / "ratio_bands.csv", index=False)
    others.to_csv(results_dir / "other_models.csv", index=False)
    (results_dir / "report.md").write_text(write_report(primary, groups, bands, others, bounds))
    print((results_dir / "report.md").read_text())


def pct(x, digits=2):
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


def write_report(primary, groups, bands, others, bounds):
    lines = ["# Cashflow rule alternatives", "", "Review date: 2026-11-27", "",
             "Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed "
             "and the reserved split was not read. The rules are judged on the records used to develop the model, so these "
             "are development findings, not an independent test.", "",
             f"Development range used by the range guard: income {bounds['income_min']:,.0f} to {bounds['income_max']:,.0f}; "
             f"largest loan {bounds['loan_max']:,.0f}.", "", "## Rules", ""]
    lines += [f"* **{name}**: {text}" for name, text in RULES.items()]
    lines += ["", "## Selected EBM at its frozen cut-off", "",
              "| Rule | Defaults caught | False flags | FPR (95% interval) | Recall | Extra declines (defaults / non-defaults) | Default rate of extra declines | Default rate of approved | Approved though failing the current rule |",
              "| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |"]
    for r in primary.itertuples():
        lines.append(f"| {r.rule} | {r.tp} | {r.fp} | {pct(r.fpr)} ({pct(r.fpr_lower)} to {pct(r.fpr_upper)}) | {pct(r.recall)} | "
                     f"{r.extra_declines} ({r.extra_defaults} / {r.extra_non_defaults}) | {pct(r.extra_default_rate)} | "
                     f"{pct(r.approved_default_rate)} | {r.approved_failing_current} |")
    lines += ["", "## False-positive rate by group", "",
              "| Rule | Female | Male | Female minus male (points) | Renting | Mortgage | Renting minus mortgage (points) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in primary.rule:
        g = groups[groups.rule == name].set_index(["attribute", "group"]).fpr
        lines.append(f"| {name} | {pct(g[('sex','Female')])} | {pct(g[('sex','Male')])} | "
                     f"{100*(g[('sex','Female')]-g[('sex','Male')]):.2f} | {pct(g[('housing_status','Renting')])} | "
                     f"{pct(g[('housing_status','Mortgage')])} | {100*(g[('housing_status','Renting')]-g[('housing_status','Mortgage')]):.2f} |")
    lines += ["", "## Default rate by cashflow ratio", "",
              "The ratio is declared monthly expenses plus monthly principal divided by gross monthly income. The current rule declines at 1.0 and above.", "",
              "| Ratio band | Applicants | Default rate | Approved by the model | Default rate of those |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.ratio_band} | {r.applicants} | {pct(r.default_rate)} | {r.model_approved} | {pct(r.model_approved_default_rate)} |"
              for r in bands.itertuples()]
    lines += ["", "## Other model families under each rule", "",
              "Each model uses the cut-off the earlier follow-up chose for a 5% model-only false-flag allowance within each fold. "
              "Rows show false flags (defaults caught).", "",
              "| Model | " + " | ".join(primary.rule) + " |", "| --- | " + " | ".join("---:" for _ in primary.rule) + " |"]
    for model, part in others.groupby("model", sort=False):
        cells = {r.rule: f"{r.fp} ({r.tp})" for r in part.itertuples()}
        lines.append(f"| {model} | " + " | ".join(cells[name] for name in primary.rule) + " |")
    inert = [r.rule for r in primary.itertuples() if r.rule not in ("none", "current") and r.extra_declines == 0]
    cur = primary[primary.rule == "current"].iloc[0]
    none = primary[primary.rule == "none"].iloc[0]
    lines += ["", "## Reading the tables", ""]
    if inert:
        lines.append(f"* {', '.join(inert)} add no declines on these records: no development application is outside the development "
                     f"range or has monthly principal alone at or above gross monthly income. On development data they equal the model "
                     f"alone ({none.fp} false flags, {none.tp} defaults caught), and what they do to requests outside the range cannot be measured here.")
    lines.append(f"* The current rule adds {cur.extra_declines} declines ({cur.extra_defaults} defaults, {cur.extra_non_defaults} non-defaults), "
                 f"a default rate of {pct(cur.extra_default_rate)}. Applications approved with no rule default at {pct(none.approved_default_rate)}, "
                 f"and at {pct(cur.approved_default_rate)} once the rule is added.")
    lines.append(f"* The default rate climbs steeply at the rule's boundary (see the ratio table), so the extra declines are a higher-risk "
                 f"group than the applications approved, even though {cur.extra_non_defaults} of the {cur.extra_declines} are labelled non-default.")
    lines += ["", "## What this does not show", "",
              "A label of no default within 24 months does not show that a loan was affordable, so a false flag against that label is "
              "not the same as an unfair affordability decision. The rule is also not fitted: none of these rules was chosen by "
              "searching for the best false-flag count. The comparison reports what each policy statement costs and lets through."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
