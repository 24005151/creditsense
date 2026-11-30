"""I check which inputs act as proxies for the audit attributes, and test responses to the group gaps.

The plan in reports/16_proxy_fairness/proxy_fairness_protocol.json was fixed before any mitigation refit.
Only development records are read. Run from the project root with
OMP_NUM_THREADS=1 python -m src.studies.review_proxy_fairness
"""

import argparse
from datetime import date
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, RANDOM_STATE, ROOT, TARGET
from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, NUMERIC_COLUMNS, select_model_inputs
from src.model.assess_final import grouped_contributions
from src.model.final_model import (
    AffordabilityFeatures, build_final_pipeline, check_constraint, fit_final, load_final_model, load_final_policy,
)
from src.model.train_final_model import REPORT_DIR as FINAL_DIR, counts, group_table, held_out_predictions
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import cutoff_for_budget, newcombe_gap
from src.studies.tune_logistic_policy import validate_training_path


REPORT_DIR = ROOT / "reports" / "16_proxy_fairness"
PROTOCOL_FILE = REPORT_DIR / "proxy_fairness_protocol.json"
FINAL_OOF = FINAL_DIR / "final_model_oof_predictions.csv"
BINS, PSEUDO_RECORDS = 10, 10
STRONG, MODERATE = 0.70, 0.60
ALLOWANCE = 0.05
COMPARISONS = (("housing_status", "Renting", "Mortgage"), ("sex", "Female", "Male"))
CANDIDATES = ("num_dependents", "months_in_current_job", "years_at_current_address", "employment_status", "region",
              "loan_purpose", "application_channel", "has_guarantor")
BAND_WIDTH = 0.10
REVIEW_SEGMENTS = ("Unemployed", "Zero-hours")
MIN_GAP_REDUCTION, MAX_LOST_DEFAULTS = 0.01, 5


def read_protocol():
    """I load the saved plan and stop if the code no longer matches it."""
    protocol = json.loads(PROTOCOL_FILE.read_text())
    removal = protocol["mitigations"]["remove_proxy_input"]
    if (tuple(protocol["audit_attributes"]) != tuple(PROTECTED)
            or tuple(removal["candidates"]) != CANDIDATES
            or [tuple(c) for c in protocol["score_gap_decomposition"]["comparisons"]] != list(COMPARISONS)
            or protocol["folds"]["random_state"] != RANDOM_STATE or protocol["test_set_used"]):
        raise ValueError("The implementation does not match the saved proxy and fairness plan.")
    return protocol


def label(auc):
    """I turn an AUC into the strength label fixed in the plan."""
    return "strong" if auc >= STRONG else "moderate" if auc >= MODERATE else "weak"


def group_auc(groups, probabilities, names):
    """This gives me the AUC: female against male for two groups, otherwise the average one-against-rest AUC."""
    groups = np.asarray(groups)
    if len(names) == 2:
        return float(roc_auc_score(groups == names[0], probabilities[:, 0]))
    return float(roc_auc_score(groups, probabilities, multi_class="ovr", average="macro", labels=names))


def single_input_auc(values, groups, folds=5):
    """This measures how well one input on its own identifies the group, using binned group shares learned on fitting
    rows only."""
    values = pd.Series(values).reset_index(drop=True)
    groups = pd.Series(groups).astype(str).reset_index(drop=True)
    names = sorted(groups.unique())
    numeric = pd.api.types.is_numeric_dtype(values)
    shares = np.zeros((len(values), len(names)))
    for fit, check in StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE).split(values, groups):
        if numeric:
            # Ten quantile bins from the fitting rows; a missing value is its own bin.
            edges = np.unique(np.nanquantile(values.iloc[fit].astype(float), np.linspace(0, 1, BINS + 1)[1:-1]))
            bins = pd.Series(np.digitize(values.fillna(0).astype(float), edges).astype(str)).where(values.notna(), "missing")
        else:
            bins = values.astype(object).where(values.notna(), "missing").astype(str)
        overall = groups.iloc[fit].value_counts(normalize=True).reindex(names, fill_value=0.0)
        table = pd.crosstab(bins.iloc[fit], groups.iloc[fit]).reindex(columns=names, fill_value=0)
        # I shrink each bin's shares towards the overall shares with a few pseudo-records, so tiny bins do not dominate.
        smoothed = (table + PSEUDO_RECORDS * overall).div(table.sum(axis=1) + PSEUDO_RECORDS, axis=0)
        shares[check] = smoothed.reindex(bins.iloc[check].to_numpy()).fillna(overall).to_numpy()
    return group_auc(groups, shares, names)


def combined_auc(X, groups, folds=5):
    """This measures how well all the model's inputs together identify the group, with preparation refitted in each
    fold."""
    groups = pd.Series(groups).astype(str).reset_index(drop=True)
    names = sorted(groups.unique())
    preparation = build_final_pipeline(RANDOM_STATE).named_steps["preprocessing"]
    splits = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE)
    models = {"logistic": make_pipeline(clone(preparation), StandardScaler(), LogisticRegression(max_iter=5000)),
              "boosting": make_pipeline(clone(preparation), HistGradientBoostingClassifier(random_state=RANDOM_STATE))}
    return {name: group_auc(groups, cross_val_predict(model, X.reset_index(drop=True), groups, cv=splits,
                                                      method="predict_proba"), names)
            for name, model in models.items()}


def proxy_tables(data, X, oof_scores):
    """This gives me single-input, combined and risk-score associations for every audit attribute."""
    inputs = AffordabilityFeatures().fit(X).transform(X)
    single, combined, score_rows = [], [], []
    for attribute in PROTECTED:
        groups = audit_groups(data, attribute).astype(str)
        for column in inputs.columns:
            auc = single_input_auc(inputs[column], groups)
            single.append(dict(audit_attribute=attribute, input=column, auc=auc, strength=label(auc)))
        both = combined_auc(X, groups)
        combined.append(dict(audit_attribute=attribute, groups=int(groups.nunique()), logistic_auc=both["logistic"],
                             boosting_auc=both["boosting"], strength=label(max(both.values()))))
        for name in sorted(groups.unique()):
            members = groups.eq(name).to_numpy()
            score_rows.append(dict(audit_attribute=attribute, group=name, size=int(members.sum()),
                                   risk_score_auc=float(roc_auc_score(members, oof_scores))))
    single = pd.DataFrame(single).sort_values(["audit_attribute", "auc"], ascending=[True, False], ignore_index=True)
    return single, pd.DataFrame(combined), pd.DataFrame(score_rows)


def score_gap(model, X, groups, first, second):
    """I split the gap in mean log-odds between two groups into each reason group's share. The parts add up exactly."""
    contributions = grouped_contributions(model, X)
    a, b = np.asarray(groups == first), np.asarray(groups == second)
    parts = contributions[a].mean() - contributions[b].mean()
    log_odds = model.decision_function(X)
    gap = float(log_odds[a].mean() - log_odds[b].mean())
    if not np.isclose(parts.sum(), gap, atol=1e-9):
        raise RuntimeError("The reason-group differences must add up to the score gap.")
    return parts.reindex(parts.abs().sort_values(ascending=False).index), gap


def decomposition_table(model, data, X):
    """I split the score gaps for both comparisons, among non-defaulters and among all applicants."""
    rows = []
    for attribute, first, second in COMPARISONS:
        groups = data[attribute].to_numpy()
        for population, members in [("non-defaulters", data[TARGET].eq(0).to_numpy()), ("all applicants", np.ones(len(data), bool))]:
            parts, gap = score_gap(model, X.loc[members], groups[members], first, second)
            for rank, (reason, value) in enumerate(parts.items(), 1):
                rows.append(dict(comparison=f"{first} minus {second}", population=population, rank=rank, reason=reason,
                                 log_odds_difference=float(value), total_gap=gap, share_of_gap=float(value / gap)))
    return pd.DataFrame(rows)


def calibration_table(oof, cutoff):
    """This gives me mean predicted risk against observed default rate for each sex and housing group, overall and by
    band."""
    edges = [0.0, 0.25, 0.45, cutoff, cutoff + BAND_WIDTH, 1.0 + 1e-9]
    names = ["under 25%", "25% to 45%", "45% to cutoff", "cutoff to 10 points above", "more than 10 points above"]
    bands = pd.cut(oof.probability, edges, right=False, labels=names)
    rows = []
    for attribute in ["sex", "housing_status"]:
        for group in sorted(oof[attribute].unique()):
            for band in ["all", *names]:
                members = oof[attribute].eq(group) & (bands.eq(band) if band != "all" else True)
                part = oof.loc[members]
                if len(part):
                    rows.append(dict(audit_attribute=attribute, group=group, score_band=band, applicants=len(part),
                                     mean_predicted=float(part.probability.mean()),
                                     observed_default_rate=float(part[TARGET].mean()),
                                     observed_minus_predicted=float(part[TARGET].mean() - part.probability.mean())))
    return pd.DataFrame(rows)


def neutralise(X, column):
    """I give every applicant the same value for one input, so its term can contribute nothing."""
    changed = X.copy()
    if column in NUMERIC_COLUMNS:
        changed[column] = 0.0
    elif column in BINARY_COLUMNS:
        changed[column] = "No"
    else:
        changed[column] = CATEGORIES[column][0]
    return changed


def gaps(data, flags):
    """This gives me the housing and sex false-positive-rate gaps, with Newcombe ranges, for one set of decisions."""
    result = {}
    for attribute, first, second in COMPARISONS:
        non_defaults = data[TARGET].eq(0)
        a, b = non_defaults & data[attribute].eq(first), non_defaults & data[attribute].eq(second)
        gap, lower, upper = newcombe_gap(int(flags[a].sum()), int(a.sum()), int(flags[b].sum()), int(b.sum()))
        result[f"{attribute}_fpr_gap"], result[f"{attribute}_fpr_gap_lower"], result[f"{attribute}_fpr_gap_upper"] = gap, lower, upper
    return result


def evaluate(name, data, scores, flags, cutoffs):
    """This gives me errors, ranking, probability accuracy and both gaps for one response."""
    labels = data[TARGET].to_numpy()
    c = counts(labels, flags)
    return dict(variant=name, cutoff=cutoffs, tp=c["tp"], fp=c["fp"], fn=c["fn"], precision=c["precision"], recall=c["recall"],
                false_positive_rate=c["false_positive_rate"], average_precision=float(average_precision_score(labels, scores)),
                brier=float(brier_score_loss(labels, scores)), **gaps(data, flags))


def group_cutoffs(scores, labels, groups):
    """This gives me each group's own lowest cutoff that flags no more than 5% of its non-defaulters (the rejected
    illustration)."""
    flags, cutoffs = np.zeros(len(scores), bool), {}
    for name in sorted(pd.unique(groups)):
        members = np.asarray(groups == name)
        budget = int((labels[members] == 0).sum() * 5 // 100)
        cutoffs[str(name)] = cutoff_for_budget(scores[members], labels[members], budget)
        flags[members] = scores[members] >= cutoffs[str(name)]
    return flags, cutoffs


def review_workload(data, scores, cutoff):
    """This gives me declines that would go to a person: close to the cutoff, or in the two highest-error segments."""
    declined = scores >= cutoff
    close = declined & (scores < cutoff + BAND_WIDTH)
    segment = declined & data.employment_status.isin(REVIEW_SEGMENTS).to_numpy()
    reviewed = close | segment
    false_flag = declined & data[TARGET].eq(0).to_numpy()
    rows = []
    for attribute in ["all", "sex", "housing_status"]:
        values = pd.Series("All applicants", index=data.index) if attribute == "all" else data[attribute]
        for group in sorted(values.unique()):
            m = values.eq(group).to_numpy()
            rows.append(dict(audit_attribute=attribute, group=group, declines=int(declined[m].sum()),
                             close_declines=int(close[m].sum()), segment_declines=int(segment[m].sum()),
                             reviewed=int(reviewed[m].sum()), false_flags=int(false_flag[m].sum()),
                             false_flags_reviewed=int((false_flag & reviewed)[m].sum()),
                             defaults_reviewed=int((reviewed & data[TARGET].eq(1).to_numpy())[m].sum())))
    table = pd.DataFrame(rows)
    table["share_of_false_flags_reviewed"] = table.false_flags_reviewed / table.false_flags.where(table.false_flags > 0)
    return table


def run(train_file=PROCESSED_DIR / "train.csv", report_dir=REPORT_DIR, review_date="2026-11-23", oof_file=FINAL_OOF):
    """I run the proxy check and the before-and-after tests, then save every table, the report and its provenance."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)
    protocol = read_protocol()
    data = pd.read_csv(train_file)
    X, y = select_model_inputs(data), data[TARGET].astype(int)
    labels = y.to_numpy()
    policy, model = load_final_policy(), load_final_model()
    oof = pd.read_csv(oof_file)
    if list(oof[ID_COL]) != list(data[ID_COL]):
        raise ValueError("The saved held-out predictions must be in the development file's order.")
    saved_scores = oof.probability.to_numpy()
    budget = int((labels == 0).sum() * 5 // 100)

    # 1. Proxy strength, the score gaps and calibration describe the selected model; nothing is refitted here.
    single, combined, score_auc = proxy_tables(data, X, saved_scores)
    decomposition = decomposition_table(model, data, X)
    calibration = calibration_table(oof, float(policy["cutoff"]))

    # 2. The before case is refitted the same way as the after case and must reproduce the saved predictions.
    before_scores, _ = held_out_predictions(X, y)
    reproduction = float(np.abs(before_scores - saved_scores).max())
    if reproduction > 1e-9:
        raise RuntimeError("The refitted selected model does not reproduce its saved held-out predictions.")
    housing_single = single.loc[single.audit_attribute.eq("housing_status")].set_index("input").auc
    removed = max(CANDIDATES, key=lambda column: housing_single[column])
    after_X = neutralise(X, removed)
    after_scores, _ = held_out_predictions(after_X, y)
    after_constraint = check_constraint(fit_final(after_X, y))["passed"]

    before_cutoff = cutoff_for_budget(before_scores, labels, budget)
    after_cutoff = cutoff_for_budget(after_scores, labels, budget)
    before_flags, after_flags = before_scores >= before_cutoff, after_scores >= after_cutoff
    rows = [evaluate("selected model", data, before_scores, before_flags, before_cutoff),
            evaluate(f"without {removed}", data, after_scores, after_flags, after_cutoff)]
    group_flags = {}
    for attribute in ["sex", "housing_status"]:
        flags, cutoffs = group_cutoffs(before_scores, labels, data[attribute].to_numpy())
        group_flags[attribute] = flags
        rows.append(evaluate(f"separate cutoffs by {attribute}", data, before_scores, flags, json.dumps(cutoffs)))
    summary = pd.DataFrame(rows)
    groups = pd.concat([group_table(data, before_flags).assign(variant="selected model"),
                        group_table(data, after_flags).assign(variant=f"without {removed}"),
                        *[group_table(data, flags).assign(variant=f"separate cutoffs by {attribute}")
                          for attribute, flags in group_flags.items()]], ignore_index=True)
    workload = review_workload(data, before_scores, before_cutoff)

    ratios = AffordabilityFeatures().fit(X).transform(X)["expenses_to_monthly_income"]
    repaid = data[TARGET].eq(0)
    expenses_share = {group: float(ratios[repaid & data.housing_status.eq(group)].median())
                      for group in sorted(data.housing_status.unique())}
    lost_defaults = rows[0]["tp"] - rows[1]["tp"]
    gap_reduction = rows[0]["housing_status_fpr_gap"] - rows[1]["housing_status_fpr_gap"]
    adopted = bool(gap_reduction >= MIN_GAP_REDUCTION and lost_defaults <= MAX_LOST_DEFAULTS and after_constraint)

    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"proxy_single_inputs.csv": single, "proxy_combined.csv": combined, "risk_score_group_auc.csv": score_auc,
               "score_gap_decomposition.csv": decomposition, "calibration_by_group.csv": calibration,
               "mitigation_summary.csv": summary, "mitigation_groups.csv": groups, "review_workload.csv": workload}
    for name, table in outputs.items():
        table.to_csv(report_dir / name, index=False)
    metadata = dict(
        review_date=review_date, status="plan saved before any mitigation refit",
        protocol_sha256=hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
        training_sha256=hashlib.sha256(Path(train_file).read_bytes()).hexdigest(),
        model_sha256=policy["model_sha256"], cutoff=float(policy["cutoff"]), false_flag_budget=budget,
        baseline_reproduction_max_difference=reproduction, removed_input=removed,
        removed_input_housing_auc=float(housing_single[removed]), after_constraint_passed=bool(after_constraint),
        housing_gap_reduction=float(gap_reduction), lost_defaults=int(lost_defaults), removal_adopted=adopted,
        median_expenses_share_of_income_non_defaulters=expenses_share,
        adoption_test=dict(min_gap_reduction=MIN_GAP_REDUCTION, max_lost_defaults=MAX_LOST_DEFAULTS),
        packages={name: version(name) for name in ["interpret-core", "scikit-learn", "pandas", "numpy"]},
        final_model_refit=False, live_app_changed=False, test_set_used=False)
    (report_dir / "proxy_fairness_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    write_report(report_dir / "proxy_fairness.md", metadata, outputs, protocol)
    return dict(metadata=metadata, **outputs)


def n(value):
    """This gives me a count for the report, without a trailing .0."""
    return f"{int(value):,}"


def _pts(value):
    """This gives me a rate difference as signed percentage points."""
    return f"{value * 100:+.2f}"


def _gap(row, attribute):
    """This gives me a gap and its range as signed percentage points, for the report table."""
    return (f"{_pts(row[f'{attribute}_fpr_gap'])} ({_pts(row[f'{attribute}_fpr_gap_lower'])} to "
            f"{_pts(row[f'{attribute}_fpr_gap_upper'])})")


def write_report(path, meta, tables, protocol):
    """I write reports/16_proxy_fairness/proxy_fairness.md from the saved tables."""
    combined, single, score_auc = tables["proxy_combined.csv"], tables["proxy_single_inputs.csv"], tables["risk_score_group_auc.csv"]
    decomposition, calibration = tables["score_gap_decomposition.csv"], tables["calibration_by_group.csv"]
    summary, workload = tables["mitigation_summary.csv"].set_index("variant"), tables["review_workload.csv"]
    removed = meta["removed_input"]
    base, after = summary.loc["selected model"], summary.loc[f"without {removed}"]
    by_sex, by_housing = summary.loc["separate cutoffs by sex"], summary.loc["separate cutoffs by housing_status"]
    groups = tables["mitigation_groups.csv"].set_index(["variant", "audit_attribute", "group"])
    sex_cutoffs, housing_cutoffs = json.loads(by_sex.cutoff), json.loads(by_housing.cutoff)
    auc = combined.set_index("audit_attribute")
    top = {a: single.loc[single.audit_attribute.eq(a)].head(4) for a in PROTECTED}
    score = score_auc.set_index(["audit_attribute", "group"]).risk_score_auc
    parts = {(c, p): decomposition.loc[decomposition.comparison.eq(c) & decomposition.population.eq(p)]
             for c in decomposition.comparison.unique() for p in decomposition.population.unique()}
    housing, sex = parts[("Renting minus Mortgage", "non-defaulters")], parts[("Female minus Male", "non-defaulters")]
    cal = calibration.set_index(["audit_attribute", "group", "score_band"])
    close = "cutoff to 10 points above"
    w = workload.set_index(["audit_attribute", "group"])
    count_columns = ["declines", "reviewed", "false_flags", "false_flags_reviewed", "defaults_reviewed"]
    w[count_columns] = w[count_columns].astype(int)
    everyone = w.loc[("all", "All applicants")]
    shares = meta["median_expenses_share_of_income_non_defaulters"]

    def share(frame, reason):
        """This gives me the share of the gap that comes from one reason group."""
        row = frame.loc[frame.reason.eq(reason)].iloc[0]
        return row.share_of_gap

    def g(variant, attribute, group, column):
        """This gives me one value from the before-and-after results by group."""
        return groups.loc[(variant, attribute, group), column]

    names = {"age_years": "Age", "sex": "Sex", "marital_status": "Marital status", "residency_status": "Residency status",
             "housing_status": "Housing status"}
    lines = [
        "# Proxy check and fairness response", "", f"Review date: {meta['review_date']}", "",
        "My tutor asked me to base the fairness analysis on the selected model and to state its limits. The guidance also asks "
        "me to check for proxy features and, if I mitigate, to show fairness and performance before and after. I fixed the "
        "plan in [the protocol](proxy_fairness_protocol.json) before refitting anything. Before writing it I looked once, "
        "informally, at how strongly single inputs were associated with sex and with renting. Only development records are "
        "used and the reserved test split has not been read. The saved model, its cutoff and the app are unchanged.", "",
        "## How much the inputs reveal about each audit attribute", "",
        "Each figure is a held-out AUC: how well the inputs can tell which group an applicant belongs to. 0.5 means they "
        "reveal nothing and 1.0 means they reveal it exactly. The model's own preparation is refitted inside each fold.", "",
        "| Audit attribute | Groups | All inputs, logistic | All inputs, boosting | Strength | Strongest single input |",
        "| --- | ---: | ---: | ---: | --- | --- |"]
    for attribute in PROTECTED:
        row, best = auc.loc[attribute], top[attribute].iloc[0]
        lines.append(f"| {names[attribute]} | {row.groups} | {row.logistic_auc:.3f} | {row.boosting_auc:.3f} | {row.strength} | "
                     f"{best.input} ({best.auc:.3f}) |")
    lines += [
        "", f"Leaving the five attributes out of the model does not hide them. Housing status ({auc.loc['housing_status'].logistic_auc:.2f}), "
        f"age ({auc.loc['age_years'].logistic_auc:.2f}) and residency status ({auc.loc['residency_status'].logistic_auc:.2f}) can be "
        f"inferred strongly from the inputs together, marital status moderately ({auc.loc['marital_status'].logistic_auc:.2f}) and "
        f"sex only weakly ({auc.loc['sex'].logistic_auc:.2f}).", "",
        "## Which inputs carry the information", "",
        "| Audit attribute | Four strongest single inputs (AUC) |", "| --- | --- |"]
    for attribute in ["housing_status", "age_years", "residency_status", "marital_status", "sex"]:
        lines.append(f"| {names[attribute]} | " + ", ".join(f"{r.input} ({r.auc:.3f})" for r in top[attribute].itertuples()) + " |")
    lines += [
        "", "For housing, the strongest single proxy is expenses compared with income, followed by years at the current "
        "address, income and monthly expenses. For age and residency it is time in the current job. For sex, no single "
        "input is more than weakly associated; the strongest is income. Results for all 23 inputs are in "
        "[proxy_single_inputs.csv](proxy_single_inputs.csv).", "",
        f"The held-out risk score itself separates renters from other applicants with an AUC of "
        f"{score[('housing_status', 'Renting')]:.2f}, and women from men with {score[('sex', 'Female')]:.2f}. So the model's scores "
        f"differ far more by housing status than by sex.", "",
        "## Where the score gaps come from", "",
        "The model is additive, so the gap in average score between two groups splits exactly into the contribution of each "
        "reason group. I used applicants who repaid, because they are the denominator of the false-positive rate.", "",
        "| Reason group | Renting minus Mortgage (log-odds) | Share of gap | Female minus Male (log-odds) | Share of gap |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for reason in housing.head(4).reason:
        h, s = housing.loc[housing.reason.eq(reason)].iloc[0], sex.loc[sex.reason.eq(reason)].iloc[0]
        lines.append(f"| {reason} | {h.log_odds_difference:+.3f} | {h.share_of_gap:.0%} | {s.log_odds_difference:+.3f} | {s.share_of_gap:.0%} |")
    if "Repayment history" not in set(housing.head(4).reason):
        h, s = housing.loc[housing.reason.eq("Repayment history")].iloc[0], sex.loc[sex.reason.eq("Repayment history")].iloc[0]
        lines.append(f"| Repayment history | {h.log_odds_difference:+.3f} | {h.share_of_gap:.0%} | {s.log_odds_difference:+.3f} | {s.share_of_gap:.0%} |")
    lines += [f"| All reasons | {housing.total_gap.iloc[0]:+.3f} | 100% | {sex.total_gap.iloc[0]:+.3f} | 100% |", "",
              f"Among records labelled as having no default within 24 months, renters score {housing.total_gap.iloc[0]:.2f} log-odds higher than mortgage holders on "
              f"average. {share(housing, 'Expenses compared with income'):.0%} of that gap comes from expenses compared with income "
              f"and {share(housing, 'Income'):.0%} from income; the other reasons roughly cancel out. Renters with no recorded default within 24 months declared "
              f"outgoings at a median of {shares['Renting']:.0%} of their monthly income, against {shares['Mortgage']:.0%} for "
              f"mortgage holders. The dictionary describes these as self-declared monthly outgoings and does not say what they "
              f"include. For women and men the gap is much smaller, {sex.total_gap.iloc[0]:.2f} log-odds, and comes from income "
              f"({share(sex, 'Income'):.0%}), expenses compared with income ({share(sex, 'Expenses compared with income'):.0%}) and "
              f"repayment history ({share(sex, 'Repayment history'):.0%}). These are the model's figures for the saved model "
              f"fitted on all development records.", "",
              "## Is the model overstating any group's risk?", "",
              "These use held-out development predictions. Comparing group averages is a broad check; agreement of "
              "averages does not establish calibration within score bands or explain away unequal error rates.", "",
              "| Group | Applicants | Mean predicted risk | Observed default rate |", "| --- | ---: | ---: | ---: |"]
    for attribute, group in [("sex", "Female"), ("sex", "Male"), ("housing_status", "Renting"), ("housing_status", "Mortgage"),
                             ("housing_status", "Owner"), ("housing_status", "Living with family")]:
        r = cal.loc[(attribute, group, "all")]
        lines.append(f"| {group} | {int(r.applicants):,} | {r.mean_predicted:.1%} | {r.observed_default_rate:.1%} |")
    for group in ["Female", "Male"]:
        r = cal.loc[("sex", group, close)]
        lines.append(f"| {group}, cutoff to 10 points above | {int(r.applicants):,} | {r.mean_predicted:.1%} | {r.observed_default_rate:.1%} |")
    rent = cal.loc[("housing_status", "Renting", "all")]
    fem, fem_close = cal.loc[("sex", "Female", "all")], cal.loc[("sex", "Female", close)]
    lines += [
        "", f"The overall averages are close for renters ({rent.mean_predicted:.1%} predicted against "
        f"{rent.observed_default_rate:.1%} observed) and women ({fem.mean_predicted:.1%} against "
        f"{fem.observed_default_rate:.1%}). This does not establish calibration throughout either group or determine why "
        f"their false-positive rates differ. Near the cut-off, the {int(fem_close.applicants)} women in the illustrated band "
        f"have a {fem_close.observed_default_rate:.1%} observed rate against {fem_close.mean_predicted:.1%} predicted; the "
        "small count makes that comparison uncertain. The 26 November extension adds score-band results and fixed-score "
        "intervals for all five attributes. Differences in base rates, calibration and error rates need to be considered "
        "together, without treating these descriptive findings as proof of fairness.", "",
        "## Responses I tested: before and after", "",
        f"All four rows use the same five folds and the same rule: flag no more than {meta['false_flag_budget']} of the "
        "3,574 development non-defaulters. Gaps are false-positive-rate differences in percentage points, with 95% ranges. "
        f"Refitting the selected model reproduced its saved held-out predictions to within {meta['baseline_reproduction_max_difference']:.1e}.", "",
        "| Response | Defaults caught | False flags | Missed defaults | Average precision | Renting minus Mortgage | Female minus Male |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for variant, title in [("selected model", "Selected model (before)"), (f"without {removed}", f"Without {removed}"),
                           ("separate cutoffs by sex", "Separate cutoffs by sex (rejected)"),
                           ("separate cutoffs by housing_status", "Separate cutoffs by housing (rejected)")]:
        r = summary.loc[variant]
        lines.append(f"| {title} | {r.tp} | {r.fp} | {r.fn} | {r.average_precision:.4f} | {_gap(r, 'housing_status')} | {_gap(r, 'sex')} |")
    lines += [
        "", "**Removing a proxy input.** Following the plan, I removed the strongest housing proxy among inputs that describe "
        f"circumstances rather than money or credit record: {removed} (AUC {meta['removed_input_housing_auc']:.2f}). The housing "
        f"gap fell by only {meta['housing_gap_reduction'] * 100:.2f} points, from {base.housing_status_fpr_gap * 100:.2f} to "
        f"{after.housing_status_fpr_gap * 100:.2f} points. The sex gap widened from {base.sex_fpr_gap * 100:.2f} to {after.sex_fpr_gap * 100:.2f} points, and "
        f"{-meta['lost_defaults']} more defaults were caught. "
        + ("This passes my adoption test." if meta["removal_adopted"] else
           f"This fails my adoption test, which needed a fall of at least {MIN_GAP_REDUCTION * 100:.0f} point, so I keep the "
           "selected model.")
        + " The housing information reaches the model mainly through expenses and income. I cannot remove those without "
        "dropping the affordability assessment a lender must make, and the other inputs together would still reveal housing.", "",
        f"**Separate cutoffs by sex.** A cutoff of {sex_cutoffs['Female']:.1%} for women and {sex_cutoffs['Male']:.1%} for men "
        f"closes the sex gap ({base.sex_fpr_gap * 100:.2f} to {by_sex.sex_fpr_gap * 100:.2f} points) and catches {by_sex.tp - base.tp} more "
        "defaults for the same false flags. But it would decline a man at a lower score than a woman because of his sex, "
        "which is direct discrimination under the Equality Act 2010, and the cutoffs are chosen and measured on the same "
        "predictions, which flatters them. I rejected it in the plan and do not use it.", "",
        f"**Separate cutoffs by housing.** Cutoffs of {housing_cutoffs['Renting']:.1%} for renters and "
        f"{housing_cutoffs['Mortgage']:.1%} for mortgage holders close the housing gap ({base.housing_status_fpr_gap * 100:.2f} to "
        f"{by_housing.housing_status_fpr_gap * 100:.2f} points) but catch {base.tp - by_housing.tp} fewer defaults. "
        f"{g('selected model', 'housing_status', 'Renting', 'tp') - g('separate cutoffs by housing_status', 'housing_status', 'Renting', 'tp')} "
        "more renters who go on to default would be approved, and false flags among mortgage holders would rise from "
        f"{g('selected model', 'housing_status', 'Mortgage', 'fp')} to {g('separate cutoffs by housing_status', 'housing_status', 'Mortgage', 'fp')}. "
        "It moves harm from renters who would repay onto renters who would not, and onto mortgage holders. I reject it.", "",
        "## Human review of close declines", "",
        "This is a change to the process, not the model. Declines scoring within 10 points above the cutoff, and every "
        "decline of an unemployed or zero-hours applicant, would go to a person before the notice is sent.", "",
        "| Group | Declines | Sent to a person | False flags | False flags sent to a person |", "| --- | ---: | ---: | ---: | ---: |"]
    for attribute, group in [("all", "All applicants"), ("sex", "Female"), ("sex", "Male"), ("housing_status", "Renting"),
                             ("housing_status", "Mortgage"), ("housing_status", "Owner"), ("housing_status", "Living with family")]:
        r = w.loc[(attribute, group)]
        lines.append(f"| {group} | {int(r.declines)} | {int(r.reviewed)} | {int(r.false_flags)} | {int(r.false_flags_reviewed)} ({r.share_of_false_flags_reviewed:.0%}) |")
    lines += [
        "", f"{n(everyone.reviewed)} of the {n(everyone.declines)} development declines ({everyone.reviewed / everyone.declines:.0%}) would "
        f"reach a person. They include {n(everyone.false_flags_reviewed)} of the {n(everyone.false_flags)} false flags "
        f"({everyone.share_of_false_flags_reviewed:.0%}): {n(w.loc[('housing_status', 'Renting')].false_flags_reviewed)} of renters' "
        f"{n(w.loc[('housing_status', 'Renting')].false_flags)} and {n(w.loc[('sex', 'Female')].false_flags_reviewed)} of women's "
        f"{n(w.loc[('sex', 'Female')].false_flags)}. They also include {n(everyone.defaults_reviewed)} applicants who did default, so a "
        "reviewer who simply approved everyone sent to them would add missed defaults. I have no reviewer outcomes, so I "
        "do not claim error rates after review.", "",
        "## My fairness response", "",
        "- Keep one model and one cutoff for everyone. Expenses and income remain in the selected predictor; agreement "
        "of group-average predictions with outcomes does not by itself justify fairness.",
        "- Send close declines, and declines of unemployed and zero-hours applicants, to a person before the applicant is "
        "told. The reviewer sees the technical explanation and records the decision and the reason.",
        "- Ask the reviewer to confirm declared outgoings with the applicant, because that one self-declared input drives "
        "most of the housing gap.",
        "- Monitor decline rates by sex and housing status every month, and false-positive rates as outcomes arrive. Review "
        f"the model if the Female minus Male gap rises above {base.sex_fpr_gap_upper * 100:.1f} points or the Renting minus Mortgage gap "
        f"above {base.housing_status_fpr_gap_upper * 100:.1f} points, the top of their development ranges.",
        "- The applicant notice already says how to ask for a person to review the decision and how to correct wrong "
        "information.", "",
        "This proposed response would route the specified declines to review before a final notice. The application "
        "itself now gives a plain Approved or Declined result, so this review route is a proposal for a real deployment "
        "rather than part of the demonstration, and no real reviewer outcomes establish a reduction in false flags. The "
        "predictive model and its measured development gaps are unchanged.", "",
        "## Limits", "",
        "- All results are development results on synthetic data, which may carry bias from how it was generated.",
        "- An association with an audit attribute does not by itself make an input unfair; income and outgoings are needed for "
        "an affordability assessment.",
        "- Housing status is not a protected characteristic under the Equality Act 2010, but the data dictionary asks me to "
        "treat it as protected, and it may be linked with characteristics that are, such as age.",
        "- The single-input method can miss relationships that only appear in combination; the all-inputs check covers that.",
        "- The ranges hold the scores and cutoffs fixed and are not adjusted for the number of comparisons. The separate "
        "cutoffs were chosen and measured on the same predictions.", "",
        "## Saved evidence", "",
        "[Protocol](proxy_fairness_protocol.json) · [Single inputs](proxy_single_inputs.csv) · [All inputs](proxy_combined.csv) · "
        "[Risk score by group](risk_score_group_auc.csv) · [Score gaps](score_gap_decomposition.csv) · "
        "[Calibration by group](calibration_by_group.csv) · [Responses](mitigation_summary.csv) · "
        "[Responses by group](mitigation_groups.csv) · [Review workload](review_workload.csv) · "
        "[Provenance](proxy_fairness_metadata.json)", "",
        "```bash", "OMP_NUM_THREADS=1 python -m src.studies.review_proxy_fairness", "```", "", "",
        "## Clarification on 26 November", "",
        "I clarified the calibration and review wording without changing the saved numeric results or refitting a model. "
        "The new [intersection and calibration evidence](../17_fairness_extensions/fairness_extensions.md) keeps sampling "
        "uncertainty separate from fitting uncertainty. The source fingerprints in the original metadata describe the code "
        "used for that historical run.", "",
        "## Clarification on 30 November", "",
        "I moved these clarifications into this study's script, so re-running it reproduces this report, and corrected the "
        "review paragraph: since 27 November the application gives a plain Approved or Declined result and has no "
        "staff-review form (Entry 46). No numbers changed.", ""]
    path.write_text("\n".join(lines))


def main():
    """When I run this file from the terminal, I run the study and print the removal result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-date", default="2026-11-23")
    args = parser.parse_args()
    meta = run(review_date=args.review_date)["metadata"]
    print(json.dumps({k: meta[k] for k in ["removed_input", "housing_gap_reduction", "lost_defaults", "removal_adopted",
                                           "baseline_reproduction_max_difference"]}, indent=2))


if __name__ == "__main__":
    main()
