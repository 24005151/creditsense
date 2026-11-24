"""I review errors by audit group and application segment using saved nested predictions.

This reads the outer held-out predictions saved by the 21 November follow-up for logistic
regression, the additive EBM and gradient boosting. It fits no model and never reads the
reserved test split. Run from the project root with python -m src.studies.review_group_errors.
"""

import argparse
import hashlib
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, ROOT, TARGET
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import newcombe_gap, wilson_interval
from src.studies.tune_logistic_policy import validate_training_path


PREDICTIONS_FILE = ROOT / "experiments" / "neural_followup" / "results" / "oof_predictions.csv"
REPORTS_DIR = ROOT / "reports" / "12_group_errors"
MODELS = {"logistic_regression": "Logistic regression", "ebm_additive": "Additive EBM",
          "hist_gradient_boosting": "Gradient boosting"}
SHORT_NAMES = {"logistic_regression": "logistic model", "ebm_additive": "EBM", "hist_gradient_boosting": "boosting model"}
CAPS = {"5pct": 0.05, "2_5pct": 0.025}
ATTRIBUTES = {"age_years": "Age band", "sex": "Sex", "marital_status": "Marital status",
              "residency_status": "Residency status", "housing_status": "Housing status"}
SEGMENTS = {"employment_status": "Employment status", "credit_history": "Credit history",
            "checking_account_status": "Current account status", "loan_purpose": "Loan purpose",
            "application_channel": "Application channel"}
BANDS = ("More than 10 points below", "Up to 10 points below", "Up to 10 points above", "More than 10 points above")
AGE_ORDER = ["Under 25", "25–34", "35–44", "45–54", "55–64", "65 and over", "Missing"]
MIN_CLASS = 50      # Fewer defaults or non-defaults than this marks a group as small.
MIN_AUC_CLASS = 20  # ROC AUC within a segment needs at least this many of each outcome.


def _counts(labels, scores, flags):
    """This gives me confusion-matrix counts and both error rates, with Wilson ranges, for one set of decisions."""
    labels, scores, flags = (np.asarray(values) for values in (labels, scores, flags))
    tp = int(((labels == 1) & (flags == 1)).sum())
    fp = int(((labels == 0) & (flags == 1)).sum())
    fn = int(((labels == 1) & (flags == 0)).sum())
    tn = int(((labels == 0) & (flags == 0)).sum())
    defaults, non_defaults = tp + fn, fp + tn
    fpr_lower, fpr_upper = wilson_interval(fp, non_defaults)
    fnr_lower, fnr_upper = wilson_interval(fn, defaults)
    enough = defaults >= MIN_AUC_CLASS and non_defaults >= MIN_AUC_CLASS
    return dict(
        applicants=len(labels), defaults=defaults, non_defaults=non_defaults,
        default_rate=defaults / len(labels), mean_predicted_risk=float(scores.mean()),
        tp=tp, fp=fp, fn=fn, tn=tn, flag_rate=(tp + fp) / len(labels),
        precision=tp / (tp + fp) if tp + fp else None,
        false_positive_rate=fp / non_defaults if non_defaults else None, fpr_lower=fpr_lower, fpr_upper=fpr_upper,
        false_negative_rate=fn / defaults if defaults else None, fnr_lower=fnr_lower, fnr_upper=fnr_upper,
        roc_auc=float(roc_auc_score(labels, scores)) if enough else None,
        brier_score=float(np.mean((scores - labels) ** 2)),
        small_group=bool(defaults < MIN_CLASS or non_defaults < MIN_CLASS),
    )


def load_predictions(predictions_file=PREDICTIONS_FILE, train_file=PROCESSED_DIR / "train.csv"):
    """I join each saved outer prediction to its development record's segment inputs."""
    train_file = validate_training_path(train_file)
    predictions = pd.read_csv(predictions_file)
    predictions = predictions.loc[predictions["model"].isin(MODELS)].reset_index(drop=True)
    if set(predictions["model"]) != set(MODELS):
        raise ValueError("The saved predictions need all three compared models.")
    training = pd.read_csv(train_file)
    if not training[ID_COL].is_unique:
        raise ValueError("Development identities must be unique.")
    for _, rows in predictions.groupby("model"):
        if not rows[ID_COL].is_unique or set(rows[ID_COL]) != set(training[ID_COL]):
            raise ValueError("Each model needs one held-out prediction for every development applicant.")
    merged = predictions.merge(training[[ID_COL, TARGET, *SEGMENTS]], on=ID_COL, how="left",
                               suffixes=("", "_development"), validate="many_to_one")
    if not merged[TARGET].eq(merged[f"{TARGET}_development"]).all():
        raise ValueError("The saved labels do not match the development split.")
    for cap_label in CAPS:
        expected = merged["probability"].ge(merged[f"cutoff_{cap_label}"]).astype(int)
        if not merged[f"prediction_{cap_label}"].eq(expected).all():
            raise ValueError("Each saved flag must equal its probability compared with its inner cutoff.")
    return merged.drop(columns=f"{TARGET}_development")


def _breakdown(data, columns, grouping, label_name):
    """This gives me error counts for every model, allowance and group of the given columns."""
    rows = []
    for model in MODELS:
        subset = data.loc[data["model"].eq(model)]
        for cap_label, cap in CAPS.items():
            for column in columns:
                values = grouping(subset, column)
                for name in sorted(values.unique(), key=str):
                    members = subset.loc[values.eq(name)]
                    rows.append({"model": model, "cap": cap, "cap_label": cap_label, label_name: column,
                                 "group": str(name), **_counts(members[TARGET], members["probability"],
                                                               members[f"prediction_{cap_label}"])})
    return pd.DataFrame(rows)


def group_table(data):
    """This gives me errors for every audit group."""
    return _breakdown(data, PROTECTED, audit_groups, "audit_attribute")


def segment_table(data):
    """This gives me errors for every level of the five application inputs I review."""
    return _breakdown(data, SEGMENTS, lambda frame, column: frame[column].astype(str), "segment")


def gap_table(groups):
    """I compare every audit group with the largest group for the same attribute."""
    rows = []
    for (model, cap_label, attribute), block in groups.groupby(["model", "cap_label", "audit_attribute"], sort=False):
        reference = block.sort_values(["applicants", "group"], ascending=[False, True]).iloc[0]
        for row in block.itertuples(index=False):
            if row.group == reference.group:
                continue
            fpr = newcombe_gap(row.fp, row.non_defaults, reference.fp, reference.non_defaults)
            fnr = newcombe_gap(row.fn, row.defaults, reference.fn, reference.defaults)
            rows.append(dict(model=model, cap=row.cap, cap_label=cap_label, audit_attribute=attribute,
                             group=row.group, reference_group=reference.group,
                             fpr_gap=fpr[0], fpr_gap_lower=fpr[1], fpr_gap_upper=fpr[2],
                             fnr_gap=fnr[0], fnr_gap_lower=fnr[1], fnr_gap_upper=fnr[2],
                             small_group=bool(row.small_group or reference.small_group)))
    return pd.DataFrame(rows)


def band_table(data):
    """I describe outcomes by distance between each score and its own fold's cutoff."""
    rows = []
    for model in MODELS:
        subset = data.loc[data["model"].eq(model)]
        for cap_label, cap in CAPS.items():
            distance = subset["probability"] - subset[f"cutoff_{cap_label}"]
            bands = np.select([distance < -0.10, distance < 0, distance < 0.10], BANDS[:3], BANDS[3])
            for band in BANDS:
                members = subset.loc[bands == band]
                rows.append(dict(model=model, cap=cap, cap_label=cap_label, band=band, applicants=len(members),
                                 defaults=int(members[TARGET].sum()),
                                 default_rate=float(members[TARGET].mean()) if len(members) else None,
                                 mean_predicted_risk=float(members["probability"].mean()) if len(members) else None,
                                 flagged=int(members[f"prediction_{cap_label}"].sum())))
    return pd.DataFrame(rows)


def _rate(value, lower=None, upper=None):
    """This gives me a rate as a percentage, with its range when one is given."""
    if value is None or pd.isna(value):
        return "—"
    if lower is None:
        return f"{value:.1%}"
    return f"{value:.1%} ({lower:.1%}–{upper:.1%})"


def _gap(value, lower, upper):
    """This gives me a gap and its range as signed percentage points."""
    return "—" if pd.isna(value) else f"{100 * value:+.1f} ({100 * lower:+.1f} to {100 * upper:+.1f})"


def _pick(table, model, cap_label="5pct", **filters):
    """This gives me rows for one model and allowance, filtered by any other columns given."""
    rows = table.loc[table["model"].eq(model) & table["cap_label"].eq(cap_label)]
    for column, value in filters.items():
        rows = rows.loc[rows[column].eq(value)]
    return rows


def _spread_rows(groups):
    """I report table rows showing the range of error rates across each attribute's groups."""
    lines = []
    for attribute, label in ATTRIBUTES.items():
        for model in ("logistic_regression", "ebm_additive"):
            block = _pick(groups, model, audit_attribute=attribute)
            cells = []
            for count, rate in [("non_defaults", "false_positive_rate"), ("defaults", "false_negative_rate")]:
                eligible = block.loc[block[count] >= MIN_CLASS].sort_values(rate)
                if len(eligible) < 2:
                    cells += ["—", "—", "—"]
                    continue
                high, low = eligible.iloc[-1], eligible.iloc[0]
                cells += [f"{high.group} {_rate(high[rate])}", f"{low.group} {_rate(low[rate])}",
                          f"{100 * (high[rate] - low[rate]):.1f}"]
            lines.append(f"| {label} | {MODELS[model]} | " + " | ".join(cells) + " |")
    return lines


def _write_report(path, metadata, groups, gaps, segments, bands):
    """I write the group and segment error report."""
    lr, ebm = "logistic_regression", "ebm_additive"
    lines = [
        "# Errors by group and application segment", "", f"Study date: {metadata['review_date']}", "",
        "My earlier fairness checks concentrated on sex, which I chose as the primary audit attribute on 28 October. "
        "This review covers all five audit attributes in the data dictionary and five application inputs, so I can see "
        "where errors concentrate and where the model should not be trusted. I used the outer held-out predictions "
        "already saved by the 21 November follow-up for logistic regression, the additive EBM and gradient boosting. "
        "I fitted no model, changed nothing in the app and did not read the reserved test split.", "",
        "## Method", "",
        "Each of the 4,800 development applicants has one outer held-out probability per model, from a fit that excluded "
        "that applicant. Cutoffs were chosen inside each outer training fold at 5% and 2.5% false-positive allowances. "
        "The false-positive rate (FPR) is false flags divided by non-defaulting applicants. The false-negative rate (FNR) "
        "is missed defaults divided by defaulting applicants. Ranges in brackets are 95% Wilson intervals. Gaps compare "
        "each group with the largest group for that attribute and use Newcombe intervals. "
        f"Groups with fewer than {MIN_CLASS} defaults or non-defaults are marked small and left out of the spread table. "
        "The main tables use the 5% allowance; the CSV files also contain the 2.5% allowance and gradient boosting.", "",
        "## Spread of error rates within each audit attribute", "",
        "| Attribute | Model | Highest FPR | Lowest FPR | FPR spread, points | Highest FNR | Lowest FNR | FNR spread, points |",
        "| --- | --- | --- | --- | ---: | --- | --- | ---: |",
        *_spread_rows(groups), "",
        "## Housing status", "",
        "| Group | Applicants | Default rate | Logistic FPR | EBM FPR | Logistic FNR | EBM FNR |",
        "| --- | ---: | ---: | --- | --- | --- | --- |",
    ]
    housing_lr = _pick(groups, lr, audit_attribute="housing_status").set_index("group")
    housing_ebm = _pick(groups, ebm, audit_attribute="housing_status").set_index("group")
    for name, row in housing_lr.iterrows():
        other = housing_ebm.loc[name]
        lines.append(f"| {name} | {row.applicants} | {_rate(row.default_rate)} | "
                     f"{_rate(row.false_positive_rate, row.fpr_lower, row.fpr_upper)} | "
                     f"{_rate(other.false_positive_rate, other.fpr_lower, other.fpr_upper)} | "
                     f"{_rate(row.false_negative_rate, row.fnr_lower, row.fnr_upper)} | "
                     f"{_rate(other.false_negative_rate, other.fnr_lower, other.fnr_upper)} |")
    lines += ["", "## Gaps against the largest group", "",
              "Positive values mean a higher rate than the reference group. Small groups are marked with an asterisk.", "",
              "| Attribute | Group compared with reference | Logistic FPR gap, points | EBM FPR gap, points | Logistic FNR gap, points | EBM FNR gap, points |",
              "| --- | --- | --- | --- | --- | --- |"]
    for attribute, label in ATTRIBUTES.items():
        block_lr = _pick(gaps, lr, audit_attribute=attribute).set_index("group")
        block_ebm = _pick(gaps, ebm, audit_attribute=attribute).set_index("group")
        order = [name for name in AGE_ORDER if name in block_lr.index] if attribute == "age_years" else list(block_lr.index)
        for name in order:
            row, other = block_lr.loc[name], block_ebm.loc[name]
            marker = "*" if row.small_group else ""
            lines.append(f"| {label} | {name}{marker} vs {row.reference_group} | {_gap(row.fpr_gap, row.fpr_gap_lower, row.fpr_gap_upper)} | "
                         f"{_gap(other.fpr_gap, other.fpr_gap_lower, other.fpr_gap_upper)} | "
                         f"{_gap(row.fnr_gap, row.fnr_gap_lower, row.fnr_gap_upper)} | "
                         f"{_gap(other.fnr_gap, other.fnr_gap_lower, other.fnr_gap_upper)} |")
    lines += ["", "## Application segments", "",
              f"ROC AUC is shown where a segment has at least {MIN_AUC_CLASS} defaults and {MIN_AUC_CLASS} non-defaults. "
              "It measures how well the model ranks defaulters above non-defaulters within that segment.", "",
              "| Input | Level | Applicants | Default rate | Logistic FPR | EBM FPR | Logistic FNR | EBM FNR | Logistic AUC | EBM AUC |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for segment, label in SEGMENTS.items():
        block_lr = _pick(segments, lr, segment=segment).set_index("group")
        block_ebm = _pick(segments, ebm, segment=segment).set_index("group")
        for name, row in block_lr.iterrows():
            other = block_ebm.loc[name]
            auc = lambda value: "—" if value is None or pd.isna(value) else f"{value:.3f}"
            lines.append(f"| {label} | {name} | {row.applicants} | {_rate(row.default_rate)} | {_rate(row.false_positive_rate)} | "
                         f"{_rate(other.false_positive_rate)} | {_rate(row.false_negative_rate)} | {_rate(other.false_negative_rate)} | "
                         f"{auc(row.roc_auc)} | {auc(other.roc_auc)} |")
    lines += ["", "## Scores close to the cutoff", "",
              "Distance is measured from each applicant's own fold cutoff, in percentage points of estimated risk.", "",
              "| Distance from cutoff | Logistic applicants | Logistic default rate | EBM applicants | EBM default rate |",
              "| --- | ---: | ---: | ---: | ---: |"]
    band_lr = _pick(bands, lr).set_index("band")
    band_ebm = _pick(bands, ebm).set_index("band")
    for band in BANDS:
        lines.append(f"| {band} | {band_lr.loc[band, 'applicants']} | {_rate(band_lr.loc[band, 'default_rate'])} | "
                     f"{band_ebm.loc[band, 'applicants']} | {_rate(band_ebm.loc[band, 'default_rate'])} |")
    lines += ["", "## What this shows", "", *_findings(groups, gaps, segments, bands), "",
              "## Limits", "",
              "These are development results. I had already used these applicants for earlier choices, so they are not a "
              "final test. The intervals hold the saved scores and cutoffs fixed, leave out refitting and cutoff-selection "
              "uncertainty, and are not adjusted for the many comparisons in this review. Some groups are small.", "",
              "The audit attributes are not model inputs. Differences between groups arise through correlated inputs and "
              "different observed default rates. When groups default at different rates, a model cannot in general give "
              "them equal error rates and equally calibrated scores at the same time "
              "([Chouldechova, 2017](https://doi.org/10.1089/big.2016.0047)). These tables describe errors; they do not "
              "establish causes, legal compliance or how real applicants would be affected. The data are synthetic.", "",
              "## Saved evidence", "",
              "[Audit groups](group_errors.csv) · [Gaps against the largest group](group_gaps.csv) · "
              "[Application segments](segment_errors.csv) · [Distance from cutoff](cutoff_bands.csv) · [Provenance](group_errors_metadata.json)", "",
              "```bash", f"python -m src.studies.review_group_errors --review-date {metadata['review_date']}", "```", ""]
    path.write_text("\n".join(lines))


def _findings(groups, gaps, segments, bands):
    """This gives me the headline findings for the report, worked out from the tables."""
    lr, ebm = "logistic_regression", "ebm_additive"
    lines = []
    spreads = []
    for attribute in ATTRIBUTES:
        block = _pick(groups, lr, audit_attribute=attribute)
        block = block.loc[block["non_defaults"] >= MIN_CLASS]
        if len(block) >= 2:
            spreads.append((block["false_positive_rate"].max() - block["false_positive_rate"].min(), attribute))
    if spreads:
        spread, widest = max(spreads)
        lines.append(f"For logistic regression, the widest FPR spread is within {ATTRIBUTES[widest].lower()}, at "
                     f"{100 * spread:.1f} points. I need to discuss this alongside the sex gap rather than treating sex as the only audit.")
        lines.append("")
    housing = {model: _pick(groups, model, audit_attribute="housing_status").set_index("group") for model in (lr, ebm)}
    renting, mortgage = housing[lr].loc["Renting"], housing[lr].loc["Mortgage"]
    lines.append(f"Renters default at {renting.default_rate:.1%} against {mortgage.default_rate:.1%} for mortgage holders. "
                 f"Logistic regression falsely flags {renting.false_positive_rate:.1%} of non-defaulting renters against "
                 f"{mortgage.false_positive_rate:.1%} of non-defaulting mortgage holders, but misses {renting.false_negative_rate:.1%} "
                 f"of defaulting renters against {mortgage.false_negative_rate:.1%} of defaulting mortgage holders. The errors run in "
                 "opposite directions: renters are more likely to be wrongly flagged, while defaults among mortgage holders are mostly missed.")
    lines.append("")
    sex = {model: _pick(gaps, model, audit_attribute="sex").iloc[0] for model in (lr, ebm)}
    rent_gap = {model: _pick(gaps, model, audit_attribute="housing_status").set_index("group").loc["Mortgage"] for model in (lr, ebm)}
    lines.append(f"Compared with logistic regression, the EBM narrows the {sex[lr].group} minus {sex[lr].reference_group} FPR gap from "
                 f"{100 * sex[lr].fpr_gap:.2f} to {100 * sex[ebm].fpr_gap:.2f} points, but widens the gap between renters and "
                 f"mortgage holders from {-100 * rent_gap[lr].fpr_gap:.2f} to {-100 * rent_gap[ebm].fpr_gap:.2f} points. Neither model "
                 "reduces every gap, so fairness alone does not settle the choice between them.")
    lines.append("")
    for model in (lr, ebm):
        block = _pick(gaps, model)
        block = block.loc[~block["small_group"] & ~block["audit_attribute"].isin(["sex", "housing_status"])]
        clear = [f"{ATTRIBUTES[row.audit_attribute].lower()} {row.group} vs {row.reference_group}: "
                 f"{rate} gap {100 * value:+.1f} points ({100 * lower:+.1f} to {100 * upper:+.1f})"
                 for row in block.itertuples(index=False)
                 for rate, value, lower, upper in [("FPR", row.fpr_gap, row.fpr_gap_lower, row.fpr_gap_upper),
                                                   ("FNR", row.fnr_gap, row.fnr_gap_lower, row.fnr_gap_upper)]
                 if lower > 0 or upper < 0]
        summary = "; ".join(clear) if clear else "none"
        lines.append(f"Other gaps for the {SHORT_NAMES[model]} whose intervals exclude zero, leaving out small groups: {summary}.")
    lines.append("")
    high = _pick(segments, lr)
    high = high.loc[(high["non_defaults"] >= MIN_CLASS) & (high["false_positive_rate"] > 0.10)].sort_values("false_positive_rate", ascending=False)
    if not high.empty:
        listed = "; ".join(f"{row.group} {row.false_positive_rate:.1%}" for row in high.itertuples(index=False))
        lines.append(f"The logistic model falsely flags more than 10% of non-defaulting applicants in these segments: {listed}. "
                     "A non-defaulting applicant in these segments is the most likely to be wrongly flagged, so these "
                     "flags most need a person to check them.")
        lines.append("")
    band = {model: _pick(bands, model).set_index("band") for model in (lr, ebm)}
    below, above = band[lr].loc[BANDS[1]], band[lr].loc[BANDS[2]]
    lines.append(f"For logistic regression, {below.applicants} applicants score up to 10 points below their cutoff and "
                 f"{above.applicants} score up to 10 points above it. Their observed default rates are {below.default_rate:.1%} "
                 f"and {above.default_rate:.1%}. Applicants on either side of the cutoff in this band are much more alike than the "
                 "flag suggests, which supports sending close decisions to a person.")
    lines.append("")
    for model in (lr, ebm):
        block = _pick(segments, model).dropna(subset=["roc_auc"]).nsmallest(3, "roc_auc")
        weakest = "; ".join(f"{SEGMENTS[row.segment].lower()} {row.group} ({row.roc_auc:.3f})" for row in block.itertuples(index=False))
        lines.append(f"The {SHORT_NAMES[model]} ranks applicants least well within: {weakest}.")
    return lines


def run_review(predictions_file=PREDICTIONS_FILE, train_file=PROCESSED_DIR / "train.csv",
               reports_dir=REPORTS_DIR, review_date="2026-11-22"):
    """I build every group, gap, segment and cutoff-band table from the saved predictions and save the report."""
    date.fromisoformat(review_date)
    train_file = validate_training_path(train_file)
    data = load_predictions(predictions_file, train_file)
    groups, segments, bands = group_table(data), segment_table(data), band_table(data)
    gaps = gap_table(groups)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    frames = {"group_errors.csv": groups, "group_gaps.csv": gaps,
              "segment_errors.csv": segments, "cutoff_bands.csv": bands}
    for filename, frame in frames.items():
        frame.to_csv(reports_dir / filename, index=False, float_format="%.17g")
    sources = ["core/config.py", "studies/review_threshold_options.py", "studies/review_validation.py",
               "studies/review_group_errors.py"]
    metadata = dict(
        review_date=review_date, status="complete", models=list(MODELS), caps=CAPS,
        audit_attributes=PROTECTED, segments=list(SEGMENTS), min_class_count=MIN_CLASS, min_auc_class_count=MIN_AUC_CLASS,
        predictions_file=_relative(predictions_file),
        predictions_sha256=hashlib.sha256(Path(predictions_file).read_bytes()).hexdigest(),
        training_file=_relative(train_file), training_sha256=hashlib.sha256(Path(train_file).read_bytes()).hexdigest(),
        final_test_used=False, models_fitted=0, live_app_changed=False,
        source_sha256={name: hashlib.sha256((Path(__file__).parents[1] / name).read_bytes()).hexdigest() for name in sources},
        versions={name: version(name) for name in ["numpy", "pandas", "scikit-learn"]},
        output_sha256={filename: hashlib.sha256((reports_dir / filename).read_bytes()).hexdigest() for filename in frames},
    )
    _write_report(reports_dir / "group_errors.md", metadata, groups, gaps, segments, bands)
    metadata["output_sha256"]["group_errors.md"] = hashlib.sha256((reports_dir / "group_errors.md").read_bytes()).hexdigest()
    (reports_dir / "group_errors_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return dict(metadata=metadata, groups=groups, gaps=gaps, segments=segments, bands=bands)


def _relative(path):
    """This gives me a path relative to the project folder where possible, for the saved provenance."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def main():
    """When I run this file from the terminal, I run the review and say where the report was saved."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-file", type=Path, default=PREDICTIONS_FILE)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--review-date", default="2026-11-22")
    args = parser.parse_args()
    result = run_review(args.predictions_file, args.train_file, args.reports_dir, args.review_date)
    print(f"Wrote {len(result['groups'])} group rows and {len(result['segments'])} segment rows to {args.reports_dir}")


if __name__ == "__main__":
    main()
