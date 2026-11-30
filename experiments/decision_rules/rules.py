"""Candidate cashflow rules and the counts used to compare them (numpy and pandas only).

The rules are alternatives to the separate cashflow check in Entry 46. They are judged on saved
DEVELOPMENT predictions, so nothing here fits a model or reads the reserved split.
"""
from fractions import Fraction
from math import sqrt

import numpy as np
import pandas as pd

# I list every rule before any result is computed. Each one is a policy statement, not something fitted to labels.
RULES = {
    "none": "No separate rule: the model decides alone.",
    "current": "Decline when declared monthly expenses plus monthly principal reach gross monthly income (Entry 46).",
    "repayment_only": "Decline when the monthly principal alone reaches gross monthly income.",
    "range_guard": "Decline when income is outside the development range or the loan is above the largest development loan.",
    "range_and_repayment": "Decline under either the range guard or the repayment-only rule.",
}

TARGET = "default_within_24m"
NEEDED = ["application_id", "annual_income_gbp", "monthly_expenses_gbp", "loan_amount_gbp", "loan_term_months", TARGET]


def development_range(frame):
    """Smallest and largest income and the largest loan in the development records."""
    return {"income_min": float(frame.annual_income_gbp.min()), "income_max": float(frame.annual_income_gbp.max()),
            "loan_max": float(frame.loan_amount_gbp.max())}


def _exact(value):
    """Read a stored number as the exact decimal it was written as, so equality is not decided by rounding."""
    return Fraction(str(float(value)))


def rule_flags(frame, bounds):
    """Return a boolean array per rule: True where the rule alone would decline the application."""
    income = [_exact(v) for v in frame.annual_income_gbp]
    expenses = [_exact(v) for v in frame.monthly_expenses_gbp]
    amount = [_exact(v) for v in frame.loan_amount_gbp]
    term = [_exact(v) for v in frame.loan_term_months]
    principal = [a / t for a, t in zip(amount, term)]
    gross = [i / 12 for i in income]
    current = np.array([e + p >= g for e, p, g in zip(expenses, principal, gross)], dtype=bool)
    repayment = np.array([p >= g for p, g in zip(principal, gross)], dtype=bool)
    outside = ((frame.annual_income_gbp < bounds["income_min"]) | (frame.annual_income_gbp > bounds["income_max"])
               | (frame.loan_amount_gbp > bounds["loan_max"])).to_numpy()
    return {"none": np.zeros(len(frame), dtype=bool), "current": current, "repayment_only": repayment,
            "range_guard": outside, "range_and_repayment": outside | repayment}


def wilson_interval(successes, total, z=1.96):
    """Wilson 95% interval for a proportion."""
    if total == 0:
        return None, None
    p = successes / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def counts(labels, declined):
    """Confusion counts, false-positive rate and recall for one set of decline decisions."""
    labels = np.asarray(labels).astype(int)
    declined = np.asarray(declined).astype(bool)
    defaults, non_defaults = int((labels == 1).sum()), int((labels == 0).sum())
    tp, fp = int((declined & (labels == 1)).sum()), int((declined & (labels == 0)).sum())
    lower, upper = wilson_interval(fp, non_defaults)
    return {"applicants": len(labels), "declines": int(declined.sum()), "tp": tp, "fp": fp, "fn": defaults - tp,
            "tn": non_defaults - fp, "fpr": fp / non_defaults if non_defaults else None,
            "fpr_lower": lower, "fpr_upper": upper, "recall": tp / defaults if defaults else None,
            "precision": tp / declined.sum() if declined.sum() else None}


def rule_table(data, model_declined, flags):
    """One row per rule for one model: errors, what the rule adds, and who it lets through."""
    labels = data[TARGET].to_numpy()
    rows = []
    for name, rule in flags.items():
        declined = model_declined | rule
        extra = rule & ~model_declined
        released = ~declined
        row = {"rule": name, **counts(labels, declined), "extra_declines": int(extra.sum()),
               "extra_defaults": int((extra & (labels == 1)).sum()),
               "extra_non_defaults": int((extra & (labels == 0)).sum())}
        row["extra_default_rate"] = row["extra_defaults"] / row["extra_declines"] if row["extra_declines"] else None
        row["approved"] = int(released.sum())
        row["approved_default_rate"] = float(labels[released].mean()) if released.any() else None
        row["approved_failing_current"] = int((released & flags["current"]).sum())
        row["approved_failing_repayment_only"] = int((released & flags["repayment_only"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def group_table(data, model_declined, flags, attributes=("sex", "housing_status")):
    """False-positive rate by group for every rule, with the gap between the two groups I track."""
    labels = data[TARGET].to_numpy()
    rows = []
    for name, rule in flags.items():
        declined = model_declined | rule
        for attribute in attributes:
            for group in sorted(data[attribute].astype(str).unique()):
                mask = data[attribute].astype(str).eq(group).to_numpy()
                rows.append({"rule": name, "attribute": attribute, "group": group, **counts(labels[mask], declined[mask])})
    return pd.DataFrame(rows)


def ratio_bands(data, model_declined, edges=(0, 0.5, 0.7, 0.85, 1.0, 1.15, 1.5, np.inf)):
    """Default rate by cashflow ratio (monthly expenses plus principal over gross monthly income)."""
    ratio = ((data.monthly_expenses_gbp + data.loan_amount_gbp / data.loan_term_months)
             / (data.annual_income_gbp / 12)).to_numpy()
    band = pd.cut(ratio, bins=list(edges), right=False)
    labels = data[TARGET].to_numpy()
    rows = []
    for interval in band.categories:
        in_band = np.asarray(band == interval)
        passed = in_band & ~model_declined
        rows.append({"ratio_band": str(interval), "applicants": int(in_band.sum()),
                     "default_rate": float(labels[in_band].mean()) if in_band.any() else None,
                     "model_approved": int(passed.sum()),
                     "model_approved_default_rate": float(labels[passed].mean()) if passed.any() else None})
    return pd.DataFrame(rows)
