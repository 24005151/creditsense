"""Separate housing rules, and a scan for signal the selected EBM has not used.

Run from the project root: python -m experiments.signal_checks.run

Saved DEVELOPMENT out-of-fold scores only: nothing is fitted, the reserved split is not read and the frozen cut-off is not
changed. The residual scans are diagnostics. I adopt nothing from them; anything they point to needs its own declared test
on fresh folds before it could change the model.
"""
import json
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from experiments.decision_rules.run import CUTOFF, FINAL_OOF, TRAIN, merge_scores, sha
from experiments.operating_points.run import caught_within, cost_ratio, false_flag_cap, false_flags_to_reach, frontier

TARGET = "default_within_24m"
RESULTS = Path(__file__).parent / "results"
BUDGET_ALLOWANCE = 5.0  # percent of development non-defaults allowed as false flags
SINGLE_BINS, PAIR_BINS = 8, 4
PAIR_MIN_CELL = 80  # smallest cell I will test in the pair scan
SINGLE_Z, PAIR_Z, RATIO_Z = 3.5, 4.5, 3.1  # declared before running; each is a rough Bonferroni level for its scan
SCORE_BANDS = (0.0, 0.2, 0.4, 0.55, 0.7, 1.0001)
RATIO_EDGES = (0, 0.5, 0.7, 0.85, 1.0, 1.15, 1.5, np.inf)
MODEL_INPUTS = ["num_dependents", "region", "employment_status", "months_in_current_job", "annual_income_gbp",
                "monthly_expenses_gbp", "years_at_current_address", "existing_debt_gbp", "num_existing_credit_lines",
                "num_late_payments_24m", "credit_history", "has_savings_account", "savings_balance_gbp",
                "checking_account_status", "loan_amount_gbp", "loan_term_months", "loan_purpose", "has_guarantor",
                "previous_application_declined", "application_channel"]
# Ratios I thought of before looking, each built only from inputs the model already has.
RATIOS = {
    "loan_to_income": lambda d: d.loan_amount_gbp / d.annual_income_gbp,
    "cost_ratio": lambda d: pd.Series(cost_ratio(d), index=d.index),
    "monthly_surplus_gbp": lambda d: d.annual_income_gbp / 12 - d.monthly_expenses_gbp - d.loan_amount_gbp / d.loan_term_months,
    "savings_to_loan": lambda d: d.savings_balance_gbp / d.loan_amount_gbp,
    "debt_to_loan": lambda d: d.existing_debt_gbp / d.loan_amount_gbp,
    "expenses_per_dependant": lambda d: d.monthly_expenses_gbp / (1 + d.num_dependents),
    "income_per_dependant": lambda d: d.annual_income_gbp / (1 + d.num_dependents),
    "late_payments_per_credit_line": lambda d: d.num_late_payments_24m / (1 + d.num_existing_credit_lines),
}


RATIO_DEFINITIONS = {
    "loan_to_income": "loan amount divided by annual income",
    "cost_ratio": "(monthly expenses plus the new monthly repayment) divided by monthly income; 1.0 or more means costs and the repayment use all of the income",
    "monthly_surplus_gbp": "monthly income minus monthly expenses minus the new monthly repayment; negative means a monthly shortfall",
    "savings_to_loan": "savings balance divided by loan amount",
    "debt_to_loan": "existing debt divided by loan amount",
    "expenses_per_dependant": "monthly expenses divided by one plus the number of dependants",
    "income_per_dependant": "annual income divided by one plus the number of dependants",
    "late_payments_per_credit_line": "late payments in 24 months divided by one plus the number of existing credit lines",
}


def load_all_development(path=TRAIN):
    """Read every column of the development split; refuse anything that is not train.csv."""
    if Path(path).name != "train.csv":
        raise ValueError("Only the development split (train.csv) may be read; the reserved split is not used.")
    return pd.read_csv(path)


def bin_values(series, bins):
    """Quantile bins for a numeric column, levels for text or few-valued columns, and a 'missing' group."""
    out = pd.Series("missing", index=series.index, dtype=object)
    present = series.notna()
    if series.dtype == object or series.nunique() <= 6:
        out[present] = series[present].astype(str)
    else:
        out[present] = pd.qcut(series[present], q=bins, duplicates="drop").astype(str)
    return out


def residual_table(labels, probability, keys):
    """Observed against predicted default rate per group, with a z score for the excess defaults."""
    frame = pd.DataFrame({"key": np.asarray(keys), "y": np.asarray(labels, float), "p": np.asarray(probability, float)})
    frame["variance"] = frame.p * (1 - frame.p)
    table = frame.groupby("key").agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"),
                                     excess=("y", "sum"), expected=("p", "sum"), variance=("variance", "sum"))
    table["z"] = (table.excess - table.expected) / np.sqrt(table.variance)
    return table.drop(columns=["excess", "expected", "variance"]).reset_index()


def housing_calibration(data, probability):
    band = pd.cut(pd.Series(probability, index=data.index), bins=SCORE_BANDS, right=False).astype(str)
    return residual_table(data[TARGET], probability, data.housing_status.astype(str) + " | " + band)


def group_curve(probability, label):
    """Cut-offs with the defaults caught and false flags each would give within one group (first row flags nobody)."""
    steps = frontier(probability, label)
    return (np.concatenate([[np.inf], steps.index.to_numpy(dtype=float)]),
            np.concatenate([[0], steps.cum_tp.to_numpy()]), np.concatenate([[0], steps.cum_fp.to_numpy()]))


def best_two_group_cutoffs(curve_a, curve_b, cap):
    """Most defaults caught when each group has its own cut-off and together they stay within the false-flag cap."""
    cut_a, tp_a, fp_a = curve_a
    cut_b, tp_b, fp_b = curve_b
    best = None
    for i in range(len(cut_a)):
        remaining = cap - fp_a[i]
        if remaining < 0:
            break
        j = int(np.searchsorted(fp_b, remaining, side="right")) - 1
        caught = int(tp_a[i] + tp_b[j])
        if best is None or caught > best[0]:
            best = (caught, float(cut_a[i]), float(cut_b[j]))
    return best


def equal_rate_cutoffs(curve_a, curve_b, non_defaults_a, non_defaults_b, cap):
    """Cut-offs that give both groups the same false-positive rate, as high as the cap allows."""
    cut_a, _, fp_a = curve_a
    cut_b, _, fp_b = curve_b
    chosen = None
    for rate in np.arange(0.0005, 0.50, 0.0001):
        i = int(np.searchsorted(fp_a, np.floor(rate * non_defaults_a + 1e-9), side="right")) - 1
        j = int(np.searchsorted(fp_b, np.floor(rate * non_defaults_b + 1e-9), side="right")) - 1
        if fp_a[i] + fp_b[j] > cap:
            break
        chosen = (float(cut_a[i]), float(cut_b[j]))
    return chosen


def policy_row(name, data, flags, renters):
    labels = data[TARGET].to_numpy()
    non_default, default = labels == 0, labels == 1
    return {"option": name, "caught": int((flags & default).sum()), "false_flags": int((flags & non_default).sum()),
            "fpr": float((flags & non_default).sum() / non_default.sum()),
            "renters_fpr": float((flags & non_default & renters).sum() / (non_default & renters).sum()),
            "others_fpr": float((flags & non_default & ~renters).sum() / (non_default & ~renters).sum()),
            "renters_flagged": int((flags & renters).sum()), "others_flagged": int((flags & ~renters).sum()),
            "renter_defaults_approved": int((default & renters & ~flags).sum()),
            "other_defaults_approved": int((default & ~renters & ~flags).sum())}


def group_cutoff_table(data, probability):
    """One cut-off for everyone against separate cut-offs for renters and everyone else."""
    labels = data[TARGET].to_numpy()
    renters = (data.housing_status == "Renting").to_numpy()
    cap = false_flag_cap(BUDGET_ALLOWANCE, int((labels == 0).sum()))
    curve_r = group_curve(probability[renters], labels[renters])
    curve_o = group_curve(probability[~renters], labels[~renters])
    rows = [{**policy_row("one cut-off (frozen)", data, probability >= CUTOFF, renters),
             "renters_cutoff": CUTOFF, "others_cutoff": CUTOFF}]
    best = best_two_group_cutoffs(curve_r, curve_o, cap)
    equal = equal_rate_cutoffs(curve_r, curve_o, int((labels[renters] == 0).sum()), int((labels[~renters] == 0).sum()), cap)
    for name, cutoffs in (("separate cut-offs, most defaults caught", best[1:]),
                          ("separate cut-offs, equal false-positive rate", equal)):
        c_renters, c_others = cutoffs
        flags = np.where(renters, probability >= c_renters, probability >= c_others)
        rows.append({**policy_row(name, data, flags, renters), "renters_cutoff": c_renters, "others_cutoff": c_others})
    return pd.DataFrame(rows)


def model_alone_at_matched_flags(probability, label, false_flags, caught):
    """What the model alone does with the same budget: defaults caught at the same number of false flags,
    and the false flags it needs to catch the same number of defaults."""
    steps = frontier(probability, label)
    return caught_within(steps, false_flags)[0], false_flags_to_reach(steps, caught)


def group_rule_table(data, probability):
    """The cashflow rule with a different threshold for renters and everyone else (frozen model cut-off throughout)."""
    renters = (data.housing_status == "Renting").to_numpy()
    ratio = cost_ratio(data)
    rows = []
    for threshold_renters, threshold_others in ((1.0, 1.0), (1.5, 1.0), (None, 1.0), (None, None)):
        rule = np.zeros(len(data), dtype=bool)
        if threshold_renters is not None:
            rule |= renters & (ratio >= threshold_renters)
        if threshold_others is not None:
            rule |= ~renters & (ratio >= threshold_others)
        name = f"rule at {threshold_renters or 'none'} for renters, {threshold_others or 'none'} for others"
        row = policy_row(name, data, (probability >= CUTOFF) | rule, renters)
        row["model_alone_caught_same_false_flags"], row["model_alone_false_flags_same_caught"] = model_alone_at_matched_flags(
            probability, data[TARGET].to_numpy(), row["false_flags"], row["caught"])
        rows.append(row)
    return pd.DataFrame(rows)


def single_feature_scan(data, probability):
    rows = []
    for column in MODEL_INPUTS:
        table = residual_table(data[TARGET], probability, bin_values(data[column], SINGLE_BINS))
        rows.append(table.assign(feature=column))
    return pd.concat(rows, ignore_index=True)[["feature", "key", "n", "observed", "predicted", "z"]]


def pair_scan(data, probability):
    features = {**{c: data[c] for c in MODEL_INPUTS}, **{name: make(data).replace([np.inf, -np.inf], np.nan) for name, make in RATIOS.items()}}
    binned = {name: bin_values(values, PAIR_BINS) for name, values in features.items()}
    rows = []
    for a, b in combinations(binned, 2):
        table = residual_table(data[TARGET], probability, binned[a] + " | " + binned[b])
        table = table[table.n >= PAIR_MIN_CELL]
        rows.append(table.assign(feature_a=a, feature_b=b))
    return pd.concat(rows, ignore_index=True)[["feature_a", "feature_b", "key", "n", "observed", "predicted", "z"]]


def ratio_check(data, probability):
    """Does a ratio built from existing inputs still correlate with what the model got wrong?"""
    residual = pd.Series(data[TARGET].to_numpy() - probability, index=data.index)
    rows = []
    for name, make in RATIOS.items():
        values = make(data).replace([np.inf, -np.inf], np.nan)
        usable = values.notna()
        rho = values[usable].rank().corr(residual[usable].rank())  # Spearman: Pearson correlation of the ranks
        rows.append({"ratio": name, "n": int(usable.sum()), "spearman_with_residual": float(rho),
                     "z": float(rho * np.sqrt(usable.sum() - 1))})
    return pd.DataFrame(rows)


def cost_ratio_calibration(data, probability):
    band = pd.cut(pd.Series(cost_ratio(data), index=data.index), bins=list(RATIO_EDGES), right=False).astype(str)
    return residual_table(data[TARGET], probability, band)


def rank_gauss(values):
    """Replace a column by its normal scores (ranks mapped through the normal distribution); missing values become 0."""
    column = pd.Series(values).replace([np.inf, -np.inf], np.nan)
    ranks, present = column.rank(), int(column.notna().sum())
    return ranks.map(lambda r: NormalDist().inv_cdf(r / (present + 1)) if pd.notna(r) else 0.0).to_numpy()


def fit_logit_with_offset(features, label, offset, ridge=1.0, iterations=30):
    """Logistic coefficients for the features on top of a fixed offset (the model's own log-odds), by Newton steps."""
    coefficients = np.zeros(features.shape[1])
    for _ in range(iterations):
        probability = 1 / (1 + np.exp(-(offset + features @ coefficients)))
        gradient = features.T @ (label - probability) - ridge * coefficients
        hessian = -(features.T * (probability * (1 - probability))) @ features - ridge * np.eye(features.shape[1])
        step = np.linalg.solve(hessian, gradient)
        coefficients = coefficients - step
        if np.abs(step).max() < 1e-8:
            break
    return coefficients


def average_precision(label, score):
    label = np.asarray(label, float)
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    hits = label[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def roc_auc(label, score):
    label = np.asarray(label)
    ranks = pd.Series(score).rank().to_numpy()
    positives, negatives = int((label == 1).sum()), int((label == 0).sum())
    return float((ranks[label == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def score_metrics(label, score):
    score = np.clip(np.asarray(score, float), 1e-9, 1 - 1e-9)
    label = np.asarray(label, float)
    return {"average_precision": average_precision(label, score), "roc_auc": roc_auc(label, score),
            "brier": float(np.mean((score - label) ** 2)),
            "log_loss": float(-np.mean(label * np.log(score) + (1 - label) * np.log(1 - score)))}


STACK_VARIANTS = {
    "cost ratio only": ["cost_ratio"],
    "cost ratio and monthly surplus": ["cost_ratio", "monthly_surplus_gbp"],
    "the four other flagged ratios": ["debt_to_loan", "income_per_dependant", "expenses_per_dependant", "late_payments_per_credit_line"],
    "all eight ratios": list(RATIOS),
    "housing status (protected, counterfactual only)": ["housing"],
    "housing status and all eight ratios": ["housing", *RATIOS],
}


def stacked_check(data, probability, folds):
    """What would the missing signal be worth? A small logistic correction on the model's own out-of-fold log-odds, fitted on
    four folds and scored on the fifth. This estimates the value of the signal; it is not a new model and nothing is adopted."""
    label = data[TARGET].to_numpy(float)
    offset = np.log(probability / (1 - probability))
    columns = {name: rank_gauss(make(data)) for name, make in RATIOS.items()}
    housing = pd.get_dummies(data.housing_status).drop(columns=["Living with family"]).astype(float).to_numpy()
    cap_5 = false_flag_cap(5.0, int((label == 0).sum()))
    cap_1 = false_flag_cap(1.0, int((label == 0).sum()))
    base = score_metrics(label, probability)
    base_caught = {cap: caught_within(frontier(probability, label), cap)[0] for cap in (cap_5, cap_1)}
    rows = [{"variant": "the model as it is", **base, "average_precision_change": 0.0, "folds_with_higher_ap": 0,
             "caught_at_5pct": base_caught[cap_5], "caught_at_1pct": base_caught[cap_1]}]
    for name, parts in STACK_VARIANTS.items():
        features = np.column_stack([housing if part == "housing" else columns[part] for part in parts])
        adjusted, higher = np.zeros(len(label)), 0
        for fold in np.unique(folds):
            train, test = folds != fold, folds == fold
            coefficients = fit_logit_with_offset(features[train], label[train], offset[train])
            adjusted[test] = 1 / (1 + np.exp(-(offset[test] + features[test] @ coefficients)))
            higher += average_precision(label[test], adjusted[test]) > average_precision(label[test], probability[test])
        metrics = score_metrics(label, adjusted)
        rows.append({"variant": name, **metrics, "average_precision_change": metrics["average_precision"] - base["average_precision"],
                     "folds_with_higher_ap": int(higher),
                     "caught_at_5pct": caught_within(frontier(adjusted, label), cap_5)[0],
                     "caught_at_1pct": caught_within(frontier(adjusted, label), cap_1)[0]})
    return pd.DataFrame(rows)


def consistency_checks(data, probability):
    """Impossible or odd records, with the default rate and model flags among the records each check picks out."""
    age = data.age_years
    masks = {
        "duplicate application ids": data.application_id.duplicated(),
        "job tenure longer than working life from age 16": data.months_in_current_job > (age - 16) * 12,
        "years at address greater than age": data.years_at_current_address > age,
        "no savings account but a positive balance": (data.has_savings_account == "No") & (data.savings_balance_gbp > 0),
        "declared expenses above gross monthly income": data.monthly_expenses_gbp > data.annual_income_gbp / 12,
        "loan above five times annual income": data.loan_amount_gbp > 5 * data.annual_income_gbp,
        "non-positive income, expenses or loan": (data.annual_income_gbp <= 0) | (data.monthly_expenses_gbp <= 0) | (data.loan_amount_gbp <= 0),
        "missing years at address": data.years_at_current_address.isna(),
        "missing savings balance": data.savings_balance_gbp.isna(),
    }
    labels = data[TARGET].to_numpy()
    flagged = np.asarray(probability) >= CUTOFF
    rows = []
    for name, mask in masks.items():
        mask = np.asarray(mask, dtype=bool)
        picked = int(mask.sum())
        rows.append({"check": name, "records": picked,
                     "default_rate": float(labels[mask].mean()) if picked else np.nan,
                     "default_rate_others": float(labels[~mask].mean()) if picked < len(labels) else np.nan,
                     "flagged_by_model": int((flagged & mask).sum())})
    return pd.DataFrame(rows)


def pct(value, digits=2):
    return "n/a" if value is None or pd.isna(value) else f"{100 * value:.{digits}f}%"


def write_report(calibration, cutoffs, rules, single, pairs, ratios, bands, stacked, consistency):
    lines = ["# Separate housing rules and a scan for missed signal", "", "Review date: 2026-11-27", "",
             "Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed and the "
             "reserved split was not read. Cut-offs found here are chosen and scored on the same records, so they are development findings. "
             "The scans are diagnostics: I adopt nothing from them, and anything they point to needs its own declared test on fresh folds.", "",
             "## Separate cut-offs for renters and everyone else", "",
             "The false-flag cap is 5% of the development non-defaults. Housing status is one of the five attributes the data dictionary marks as protected, "
             "so a cut-off that depends on it would use a marked attribute directly in the decision.", "",
             "| Option | Renters cut-off | Others cut-off | Defaults caught | False flags | Renters FPR | Others FPR | Renter defaults approved | Other defaults approved |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.option} | {r.renters_cutoff:.4f} | {r.others_cutoff:.4f} | {r.caught} | {r.false_flags} | {pct(r.renters_fpr)} | {pct(r.others_fpr)} | "
              f"{r.renter_defaults_approved} | {r.other_defaults_approved} |" for r in cutoffs.itertuples()]
    lines += ["", "## Cashflow rule threshold by housing group (frozen model cut-off)", "",
              "The last two columns give what the model alone would do with the same budget: the defaults it catches at the same number of false flags, "
              "and the false flags it needs to catch the same number of defaults.", "",
              "| Option | Defaults caught | False flags | FPR | Renters FPR | Others FPR | Model alone, same false flags: defaults caught | "
              "Model alone, same defaults caught: false flags |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.option} | {r.caught} | {r.false_flags} | {pct(r.fpr)} | {pct(r.renters_fpr)} | {pct(r.others_fpr)} | "
              f"{r.model_alone_caught_same_false_flags} | {r.model_alone_false_flags_same_caught} |" for r in rules.itertuples()]
    both = rules[rules.option.str.startswith("rule at 1.0 for renters, 1.0")].iloc[0]
    lines += ["", f"At the same {both.false_flags} false flags, lowering the model's own cut-off catches {both.model_alone_caught_same_false_flags} defaults against "
              f"{both.caught} for the model with the rule, and the model alone reaches {both.caught} defaults with {both.model_alone_false_flags_same_caught} false flags "
              f"instead of {both.false_flags}. The rule is an affordability policy and not an accuracy gain. The model-alone cut-off is chosen on the same records "
              "it is scored on, so treat the gap as development evidence."]
    neither = rules[rules.option == "rule at none for renters, none for others"].iloc[0]
    lines += ["", f"In the last row the model alone reaches its {neither.caught} defaults with {neither.false_flags - neither.model_alone_false_flags_same_caught} fewer false flags "
              "than the frozen cut-off uses, because that many non-defaults score between the last default it catches and the frozen cut-off."]
    lines += ["", "## Is the model calibrated within each housing group?", "",
              "Observed against predicted default rate by housing status and score band; z is the excess defaults divided by their standard deviation.", "",
              "| Group and score band | Applicants | Observed | Predicted | z |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.key} | {r.n} | {pct(r.observed, 1)} | {pct(r.predicted, 1)} | {r.z:+.2f} |" for r in calibration.itertuples()]
    flagged_single = single[single.z.abs() >= SINGLE_Z]
    lines += ["", "## Residual scan, one input at a time", "",
              f"{len(single)} groups across {single.feature.nunique()} inputs. Groups with |z| of {SINGLE_Z} or more: {len(flagged_single)}. "
              f"By chance alone I would expect about {len(single) * 4.7e-4:.1f}.", "",
              "| Input | Group | Applicants | Observed | Predicted | z |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    top = single.reindex(single.z.abs().sort_values(ascending=False).index).head(8)
    lines += [f"| {r.feature} | {r.key} | {r.n} | {pct(r.observed, 1)} | {pct(r.predicted, 1)} | {r.z:+.2f} |" for r in top.itertuples()]
    flagged_pairs = pairs[pairs.z.abs() >= PAIR_Z]
    lines += ["", "## Residual scan, pairs of inputs and ratios", "",
              f"{len(pairs)} cells of at least {PAIR_MIN_CELL} applicants across {len(pairs[['feature_a', 'feature_b']].drop_duplicates())} pairs. "
              f"Cells with |z| of {PAIR_Z} or more: {len(flagged_pairs)}. By chance alone I would expect about {len(pairs) * 6.8e-6:.2f}.", "",
              "| Pair | Cell | Applicants | Observed | Predicted | z |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    top = pairs.reindex(pairs.z.abs().sort_values(ascending=False).index).head(10)
    lines += [f"| {r.feature_a} x {r.feature_b} | {r.key} | {r.n} | {pct(r.observed, 1)} | {pct(r.predicted, 1)} | {r.z:+.2f} |" for r in top.itertuples()]
    lines += ["", "## Ratios built from existing inputs: correlation with the model's errors", "",
              f"A ratio the model had fully used would show no correlation with its out-of-fold errors. I flag |z| of {RATIO_Z} or more. "
              "The error is the observed outcome (1 for a default, 0 otherwise) minus the model's predicted probability, so a positive correlation means the "
              "model under-predicts defaults as the ratio rises and a negative one means it over-predicts.", "",
              *[f"- {name}: {text}" for name, text in RATIO_DEFINITIONS.items()], "",
              "| Ratio | Applicants | Spearman with residual | z |", "| --- | ---: | ---: | ---: |"]
    lines += [f"| {r.ratio} | {r.n} | {r.spearman_with_residual:+.4f} | {r.z:+.2f} |" for r in ratios.itertuples()]
    lines += ["", "## Is the step at a cost ratio of 1.0 already in the model?", "",
              "| Cost ratio band | Applicants | Observed | Predicted | z |", "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.key} | {r.n} | {pct(r.observed, 1)} | {pct(r.predicted, 1)} | {r.z:+.2f} |" for r in bands.itertuples()]
    lines += ["", "## What the missing signal would be worth", "",
              "A small logistic correction on the model's own out-of-fold log-odds, fitted on four folds and scored on the fifth. It estimates the "
              "value of a signal; it is not a new model and nothing is adopted. Pooled average precision over all 4,800 out-of-fold scores. "
              "Caught at 5% and 1% are the defaults caught within those false-flag caps.", "",
              "| Added to the model | Average precision | Change | Folds higher | ROC AUC | Brier | Log loss | Caught at 5% | Caught at 1% |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.variant} | {r.average_precision:.4f} | {r.average_precision_change:+.4f} | {r.folds_with_higher_ap}/5 | {r.roc_auc:.4f} | "
              f"{r.brier:.5f} | {r.log_loss:.4f} | {r.caught_at_5pct} | {r.caught_at_1pct} |" for r in stacked.itertuples()]
    housing_row = stacked[stacked.variant.str.startswith("housing status (")].iloc[0]
    base_row = stacked.iloc[0]
    lines += ["", "How to read this table. The eight ratios were fixed before the scans ran, so 'all eight ratios' is not a selection from the scan results. "
              "'Cost ratio and monthly surplus' and 'the four other flagged ratios' were picked because of how those ratios did in the ratio check, so their rows "
              "are not clean tests, and the whole stacked check was added after the first scan results (protocol.json records this). "
              f"The counts caught at 5% and 1% move by chance: adding housing status changes average precision by {housing_row.average_precision_change:+.4f} "
              f"yet moves the count caught at 5% from {base_row.caught_at_5pct} to {housing_row.caught_at_5pct}, so a change of that size in those two columns "
              "is not evidence of improvement."]
    lines += ["", "## Data consistency checks", "",
              "| Check | Records | Default rate | Default rate of everyone else | Flagged by the model at the frozen cut-off |",
              "| --- | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r.check} | {r.records} | {pct(r.default_rate, 1)} | {pct(r.default_rate_others, 1)} | {r.flagged_by_model} |"
              for r in consistency.itertuples()]
    stretched = consistency[consistency.check == "declared expenses above gross monthly income"].iloc[0]
    lines += ["", f"{stretched.records} records declare expenses above gross monthly income. {pct(stretched.default_rate, 1)} of them defaulted against "
              f"{pct(stretched.default_rate_others, 1)} of everyone else, and the model flags {stretched.flagged_by_model} of them at the frozen cut-off. "
              "A default rate that far above the rest means these records carry information, so I treat them as genuine affordability stress and not as data errors."]
    return "\n".join(lines) + "\n"


def main(results_dir=RESULTS):
    results_dir = Path(results_dir)
    if results_dir.exists() and any(results_dir.iterdir()):
        raise FileExistsError(f"{results_dir} already holds results; I do not overwrite them.")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "protocol.json").write_text(json.dumps({
        "budget_allowance_percent": BUDGET_ALLOWANCE, "single_bins": SINGLE_BINS, "pair_bins": PAIR_BINS, "pair_min_cell": PAIR_MIN_CELL,
        "z_levels": {"single": SINGLE_Z, "pair": PAIR_Z, "ratio": RATIO_Z}, "score_bands": SCORE_BANDS, "inputs_scanned": MODEL_INPUTS,
        "ratios_scanned": list(RATIOS), "frozen_cutoff": CUTOFF, "files": {"train": sha(TRAIN), "final_oof": sha(FINAL_OOF)},
        "reserved_split_read": False, "predictor_refitted": False, "adopted_from_scans": "nothing",
        "added_after_first_scan_results": [
            "stacked_check, all variants ('cost ratio and monthly surplus' and 'the four other flagged ratios' were chosen after the ratio check)",
            "model-alone comparison at the same false flags, in group_rule_thresholds.csv",
            "default rate and model flags on the consistency checks"]}, indent=2))
    train = load_all_development()
    scores = pd.read_csv(FINAL_OOF, usecols=["application_id", "probability", "fold"])
    data = merge_scores(train, scores, "Final scores")
    probability = data.probability.to_numpy()
    labels = data[TARGET].to_numpy()
    flags = probability >= CUTOFF
    if (int((flags & (labels == 1)).sum()), int((flags & (labels == 0)).sum())) != (511, 178):
        raise ValueError("The frozen cut-off does not reproduce 511 caught and 178 false flags.")

    calibration = housing_calibration(data, probability)
    cutoffs = group_cutoff_table(data, probability)
    rules = group_rule_table(data, probability)
    single = single_feature_scan(data, probability)
    pairs = pair_scan(data, probability)
    ratios = ratio_check(data, probability)
    bands = cost_ratio_calibration(data, probability)
    stacked = stacked_check(data, probability, data.fold.to_numpy())
    consistency = consistency_checks(data, probability)
    current = rules[rules.option.str.startswith("rule at 1.0 for renters, 1.0")].iloc[0]
    if (current.caught, current.false_flags) != (810, 704):
        raise ValueError("The current rule does not reproduce 810 caught and 704 false flags.")

    for name, table in {"housing_calibration": calibration, "group_cutoffs": cutoffs, "group_rule_thresholds": rules,
                        "single_feature_scan": single, "pair_scan_all_cells": pairs, "ratio_check": ratios,
                        "cost_ratio_calibration": bands, "stacked_check": stacked, "consistency_checks": consistency}.items():
        table.to_csv(results_dir / f"{name}.csv", index=False)
    (results_dir / "report.md").write_text(write_report(calibration, cutoffs, rules, single, pairs, ratios, bands, stacked, consistency))
    print((results_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
