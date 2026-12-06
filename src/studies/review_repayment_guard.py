"""I audit the narrow repayment guard against the 27 November rule on saved DEVELOPMENT scores only (Entry 57).

The predictor is not fitted or rescored and the reserved split is not opened. I compare three policies
on the same 4,800 out-of-fold scores: the frozen model alone, the model plus the broad 27 November
cash-flow rule, and the model plus the narrow guard the app now uses. This is a before-and-after check
of a mitigation, not an independent estimate for the new policy.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, ROOT, TARGET
from src.model.application_policy import DEVELOPMENT_RANGE, application_decision, cash_flow_lower_bound
from src.model.final_model import MODEL_PATH, load_final_policy
from src.studies.review_application_policy import OOF_PATH, counts
from src.studies.review_threshold_options import audit_groups
from src.studies.tune_logistic_policy import validate_training_path

REPORT_DIR = ROOT / "reports" / "26_repayment_guard"
POLICIES = {"model_only": "Frozen model only",
            "broad_rule_27_nov": "Model plus the broad 27 November cash-flow rule (replaced)",
            "repayment_guard": "Model plus the narrow repayment guard (current app)"}
# The case that started the repayment work: £13,000 yearly income asking for £1 million, at every supported term.
STRESS_CASES = [dict(annual_income_gbp=13000, monthly_expenses_gbp=500, loan_amount_gbp=1_000_000, loan_term_months=term)
                for term in (12, 24, 36, 48, 60, 72)]


def development_range(data):
    """I measure the development range from the data, to check the guard's stored bounds against it."""
    return {"income_min": float(data.annual_income_gbp.min()), "income_max": float(data.annual_income_gbp.max()),
            "loan_max": float(data.loan_amount_gbp.max())}


def policy_flags(data, cutoff):
    """I work out who each policy declines, using every row's saved out-of-fold score."""
    rows = data.to_dict("records")
    model = data.probability.to_numpy() >= cutoff
    broad = model | np.asarray([not cash_flow_lower_bound(row)["passes_lower_bound"] for row in rows], dtype=bool)
    guard = np.asarray([application_decision(row, row["probability"], cutoff)["application_status"] == "Declined"
                        for row in rows], dtype=bool)
    return {"model_only": model, "broad_rule_27_nov": broad, "repayment_guard": guard}


def calculate(data, cutoff):
    """I count errors for each policy overall, by every audit group, and by sex and housing together."""
    flags = policy_flags(data, cutoff)
    for name in ("broad_rule_27_nov", "repayment_guard"):
        assert np.all(flags[name] | ~flags["model_only"]), "A rule must never reverse a model decline."
    summary = {name: {**counts(data, declined), "extra_declines": int((declined & ~flags["model_only"]).sum())}
               for name, declined in flags.items()}
    groups = []
    for attribute in PROTECTED:
        values = audit_groups(data, attribute).astype(str)
        for group in sorted(values.unique()):
            mask = values.eq(group).to_numpy()
            for name, declined in flags.items():
                groups.append(dict(attribute=attribute, group=group, policy=name, **counts(data.loc[mask], declined[mask])))
    intersections = []
    for sex, housing in sorted(set(zip(data.sex, data.housing_status))):
        mask = (data.sex.eq(sex) & data.housing_status.eq(housing)).to_numpy()
        intersections.append(dict(sex=sex, housing_status=housing, **counts(data.loc[mask], flags["repayment_guard"][mask])))
    return summary, pd.DataFrame(groups), pd.DataFrame(intersections)


def gap(groups, policy, attribute, first, second):
    """I give the false-positive-rate gap between two groups, in percentage points."""
    rows = groups[(groups.policy == policy) & (groups.attribute == attribute)].set_index("group")
    return 100 * (rows.at[first, "false_positive_rate"] - rows.at[second, "false_positive_rate"])


def stress_results(cutoff):
    """I check that the guard still declines the £1 million request on £13,000 income when the model would approve."""
    results = []
    for case in STRESS_CASES:
        decision = application_decision(case, 0.1, cutoff)
        results.append(dict(**case, application_status=decision["application_status"],
                            decision_reasons=decision["decision_reasons"]))
    return results


def main(train_path=PROCESSED_DIR / "train.csv"):
    """I audit the three policies on saved development scores and save the results, without fitting or reading the reserved split."""
    validate_training_path(train_path)
    train = pd.read_csv(train_path)
    saved = pd.read_csv(OOF_PATH)
    if train[ID_COL].duplicated().any() or saved[ID_COL].duplicated().any() or set(train[ID_COL]) != set(saved[ID_COL]):
        raise ValueError("Saved development predictions must match the training IDs one-to-one.")
    data = train.merge(saved[[ID_COL, "probability", TARGET]].rename(columns={TARGET: "saved_label"}),
                       on=ID_COL, validate="one_to_one")
    if not data[TARGET].equals(data.saved_label) or not data.probability.between(0, 1).all():
        raise ValueError("Saved development labels or probabilities do not match.")
    if development_range(data) != DEVELOPMENT_RANGE:
        raise ValueError("The guard's stored range does not match the development data.")
    cutoff = float(load_final_policy()["cutoff"])
    summary, groups, intersections = calculate(data, cutoff)
    stress = stress_results(cutoff)
    gaps = {name: {"renting_minus_mortgage": gap(groups, name, "housing_status", "Renting", "Mortgage"),
                   "female_minus_male": gap(groups, name, "sex", "Female", "Male")} for name in POLICIES}
    record = dict(date="2026-12-06", scope="subsequent_development_saved_oof_scores_not_independent_validation",
                  test_set_used=False, predictor_refitted=False, predictions_recomputed=False, cutoff=cutoff,
                  development_range=DEVELOPMENT_RANGE, policies=summary, gaps_percentage_points=gaps, stress_cases=stress,
                  model_sha256=sha256(MODEL_PATH.read_bytes()).hexdigest(),
                  development_sha256=sha256(Path(train_path).read_bytes()).hexdigest(),
                  oof_sha256=sha256(OOF_PATH.read_bytes()).hexdigest(),
                  application_policy_sha256=sha256((ROOT / "src/model/application_policy.py").read_bytes()).hexdigest(),
                  groups=json.loads(groups.to_json(orient="records")),
                  intersections=json.loads(intersections.to_json(orient="records")))
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "repayment_guard.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    groups.to_csv(REPORT_DIR / "repayment_guard_groups.csv", index=False)
    intersections.to_csv(REPORT_DIR / "repayment_guard_intersections.csv", index=False)
    (REPORT_DIR / "repayment_guard.md").write_text(report(summary, groups, gaps, stress) + "\n")
    print(json.dumps({name: {key: summary[name][key] for key in ("tp", "fp", "false_positive_rate", "extra_declines")}
                      for name in POLICIES}, indent=2))


def report(summary, groups, gaps, stress):
    """I write the before-and-after table, the group rates and what this check cannot show."""
    lines = ["# Narrow repayment guard: before and after", "",
             "6 December 2026. I compared three application policies on the same saved out-of-fold scores for the 4,800 "
             "development applications. Nothing was fitted or rescored and the reserved split was not opened. "
             "[Decision log Entry 57](../../DECISIONS.md) · [Rule protocol from Entry 48](../../experiments/decision_rules/results/report.md)", "",
             "| Policy | Defaults caught | False flags | Missed defaults | Correct approvals | False-flag rate (95% interval) | Recall | Declines added by the rule |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, label in POLICIES.items():
        row = summary[name]
        lines.append(f"| {label} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | "
                     f"{row['false_positive_rate']:.2%} ({row['fpr_lower']:.2%} to {row['fpr_upper']:.2%}) | "
                     f"{row['recall']:.2%} | {row['extra_declines']} |")
    lines += ["", "## False-flag rate by group", "",
              "Each rate is false flags over that group's recorded non-defaults.", "",
              "| Group | Model only | Broad rule (27 Nov) | Narrow guard (now) |", "| --- | ---: | ---: | ---: |"]
    for attribute, group in [("housing_status", "Renting"), ("housing_status", "Mortgage"), ("housing_status", "Owner"),
                             ("housing_status", "Living with family"),
                             ("sex", "Female"), ("sex", "Male")]:
        cells = []
        for name in POLICIES:
            row = groups[(groups.policy == name) & (groups.attribute == attribute) & (groups.group == group)].iloc[0]
            cells.append(f"{row['fp']} / {row['non_defaults']} ({row['false_positive_rate']:.2%})")
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
    lines += ["", "| Gap in percentage points | Model only | Broad rule (27 Nov) | Narrow guard (now) |", "| --- | ---: | ---: | ---: |",
              "| Renting minus mortgage | " + " | ".join(f"{gaps[name]['renting_minus_mortgage']:+.2f}" for name in POLICIES) + " |",
              "| Female minus male | " + " | ".join(f"{gaps[name]['female_minus_male']:+.2f}" for name in POLICIES) + " |",
              "", "## The case the rule was added for", "",
              "With the model approving (probability 0.10), £13,000 yearly income asking for £1,000,000 is declined at every term:", ""]
    for case in stress:
        lines.append(f"- {case['loan_term_months']} months: {case['application_status']} "
                     f"({', '.join(case['decision_reasons'])})")
    lines += ["", "## What this check cannot show", "",
              "On the development data the guard adds no declines, so the app's decisions there equal the model's. "
              "That is by construction: the range comes from these same applications, and none of them has principal alone "
              "at or above gross monthly income. I cannot measure how the guard behaves on requests outside the range, "
              "because there are none to test it on. The reserved results (130 defaults caught, 49 false flags) remain the "
              "model-only result; I did not open the reserved split to check whether any of its applications fall outside "
              "the range. Passing the guard does not establish affordability: it ignores tax, interest, fees and declared "
              "expenses. The renting minus mortgage gap that remains comes from the model and the data (Entry 48), not from the guard."]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
