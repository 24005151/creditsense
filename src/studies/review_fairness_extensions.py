"""I extend the selected model's development audit without fitting or tuning anything.

The fixed analysis adds sex-by-housing intersections, calibration by risk band and
coverage of the same staff-referral rule used by the app. The reserved split is refused.
"""

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.config import ID_COL, PROCESSED_DIR, PROTECTED, ROOT, TARGET
from src.model.review_policy import BAND_WIDTH, REVIEW_SEGMENTS, review_application
from src.studies.review_threshold_options import audit_groups
from src.studies.review_validation import newcombe_gap, wilson_interval
from src.studies.tune_logistic_policy import validate_training_path


REPORT_DIR = ROOT / "reports" / "17_fairness_extensions"
OOF_FILE = ROOT / "reports" / "14_final_model" / "final_model_oof_predictions.csv"
POLICY_FILE = ROOT / "reports" / "14_final_model" / "final_model_policy.json"
MIN_CLASS = 50
RISK_EDGES = np.linspace(0, 1, 11)
SUMMARY_PATH = REPORT_DIR / "summary.json"


def error_row(data, mask, flags, reviewed):
    """I keep each rate beside its own denominator and fixed-score Wilson interval."""
    labels = data[TARGET].to_numpy()
    defaults = int((mask & (labels == 1)).sum())
    non_defaults = int((mask & (labels == 0)).sum())
    tp = int((mask & flags & (labels == 1)).sum())
    fp = int((mask & flags & (labels == 0)).sum())
    fn = defaults - tp
    fpr_low, fpr_high = wilson_interval(fp, non_defaults)
    fnr_low, fnr_high = wilson_interval(fn, defaults)
    return dict(applicants=int(mask.sum()), defaults=defaults, non_defaults=non_defaults,
                detected_defaults=tp, false_flags=fp, missed_defaults=fn, correct_approvals=non_defaults-fp,
                false_positive_rate=fp/non_defaults if non_defaults else np.nan,
                fpr_lower=fpr_low, fpr_upper=fpr_high,
                false_negative_rate=fn/defaults if defaults else np.nan, fnr_lower=fnr_low, fnr_upper=fnr_high,
                declines=int((mask & flags).sum()), reviewed=int((mask & reviewed).sum()),
                false_flags_reviewed=int((mask & reviewed & (labels == 0)).sum()),
                defaults_reviewed=int((mask & reviewed & (labels == 1)).sum()),
                review_coverage=float((mask & reviewed).sum()/(mask & flags).sum()) if (mask & flags).sum() else np.nan,
                small_group=defaults < MIN_CLASS or non_defaults < MIN_CLASS)


def calculate_tables(data, cutoff):
    """I apply the shared live referral rule to saved out-of-fold development scores."""
    scores = data.probability.to_numpy(dtype=float)
    flags = scores >= cutoff
    reviewed = np.array([review_application(record, float(score), float(cutoff))["requires_review"]
                         for record, score in zip(data[["employment_status"]].to_dict("records"), scores)], dtype=bool)
    overall = error_row(data, np.ones(len(data), dtype=bool), flags, reviewed)
    intersections = []
    for sex in sorted(data.sex.unique()):
        for housing in sorted(data.housing_status.unique()):
            mask = (data.sex.eq(sex) & data.housing_status.eq(housing)).to_numpy()
            intersections.append(dict(sex=sex, housing_status=housing, **error_row(data, mask, flags, reviewed)))
    groups = []
    for attribute in PROTECTED:
        values = audit_groups(data, attribute).astype(str)
        for group in sorted(values.unique()):
            mask = values.eq(group).to_numpy()
            groups.append(dict(attribute=attribute, group=group, **error_row(data, mask, flags, reviewed)))
    calibration = []
    for attribute in PROTECTED:
        values = audit_groups(data, attribute).astype(str)
        for group in sorted(values.unique()):
            members = values.eq(group).to_numpy()
            for index, (lower, upper) in enumerate(zip(RISK_EDGES[:-1], RISK_EDGES[1:])):
                band = (scores >= lower) & (scores <= upper if index == len(RISK_EDGES)-2 else scores < upper)
                calibration.append(calibration_row(data, members & band, scores, attribute, group,
                                                   f"{lower:.1f} to {upper:.1f}", lower, upper))
            near = (scores >= cutoff) & (scores < cutoff + BAND_WIDTH)
            calibration.append(calibration_row(data, members & near, scores, attribute, group,
                                               "cutoff to 10 points above", cutoff, cutoff + BAND_WIDTH))
    return overall, pd.DataFrame(intersections), pd.DataFrame(groups), pd.DataFrame(calibration)


def calibration_row(data, mask, scores, attribute, group, band, lower, upper):
    """The gap interval holds the fitted scores and band membership fixed."""
    n = int(mask.sum())
    events = int((mask & data[TARGET].eq(1).to_numpy()).sum())
    mean = float(scores[mask].mean()) if n else np.nan
    observed = events/n if n else np.nan
    lo, hi = wilson_interval(events, n)
    return dict(attribute=attribute, group=group, band=band, band_lower=lower, band_upper=upper,
                applicants=n, defaults=events, non_defaults=n-events,
                mean_predicted=mean, observed_default_rate=observed,
                observed_lower=lo, observed_upper=hi, observed_minus_predicted=observed-mean,
                gap_lower=lo-mean, gap_upper=hi-mean,
                small_group=events < MIN_CLASS or n-events < MIN_CLASS)


def clean_records(frame):
    """JSON null, rather than NaN, represents a rate with no denominator."""
    return json.loads(frame.to_json(orient="records", double_precision=15))


def plot_calibration(calibration, path):
    """I plot the two prioritised audit attributes with fixed-score outcome intervals."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, attribute in zip(axes, ["sex", "housing_status"]):
        axis.plot([0, 1], [0, 1], "--", color="#666666", linewidth=1)
        subset = calibration.loc[calibration.attribute.eq(attribute) & ~calibration.band.eq("cutoff to 10 points above")]
        for group, rows in subset.groupby("group", sort=True):
            rows = rows.loc[rows.applicants.gt(0)]
            # Floating-point Wilson endpoints can differ from 0 or 1 by rounding noise.
            errors = np.maximum(0, np.vstack([rows.observed_default_rate-rows.observed_lower,
                                             rows.observed_upper-rows.observed_default_rate]))
            axis.errorbar(rows.mean_predicted, rows.observed_default_rate, yerr=errors, fmt="o-", capsize=2,
                          linewidth=1, markersize=3, label=group, alpha=.85)
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted default probability", ylabel="Observed default rate",
                 title=attribute.replace("_", " ").capitalize())
        axis.xaxis.set_major_formatter(PercentFormatter(1)); axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(alpha=.2); axis.legend(fontsize=8)
    fig.suptitle("Development calibration by fixed risk band\n95% outcome intervals; fitted-model uncertainty excluded", fontsize=11)
    fig.savefig(path, dpi=170, facecolor="white"); plt.close(fig)


def markdown_report(summary):
    """I distinguish automatic recommendations, referrals and unobserved staff outcomes."""
    o = summary["overview"]
    lines = ["# Selected model fairness and review extension", "", f"Analysis date: {summary['analysis_date']}", "",
             "I used the saved development out-of-fold scores at the existing common cut-off. I did not fit a model, "
             "change a threshold or read the reserved split. The same shared referral function now supplies the app's "
             "workflow status. The underlying model recommendation remains separate from a final staff outcome.", "",
             "## Current model and referral coverage", "",
             f"The model detects {o['detected_defaults']} defaults, falsely flags {o['false_flags']} non-defaulting records "
             f"and misses {o['missed_defaults']} defaults among {o['applicants']:,} development records. "
             f"The common cut-off is {summary['cutoff']:.8%}.", "",
             f"The referral rule covers {o['reviewed']} of {o['declines']} declines ({o['review_coverage']:.1%}), "
             f"including {o['false_flags_reviewed']} false flags and {o['defaults_reviewed']} defaults. "
             "This is coverage only. No reviewer outcomes establish how many errors would be corrected. "
             "Approving everyone referred would also approve the recorded defaults in that set.", "",
             "## Sex by housing intersections", "",
             "I fixed this intersection before calculating its results. The class-count warning uses fewer than 50 "
             "defaults or 50 non-defaults, rather than the total group size. Rates with small denominators are "
             "inconclusive and are not used to rank groups.", "",
             "| Sex | Housing | Applicants | False flags / non-defaults | FPR and 95% range | Missed / defaults | Small class warning |",
             "| --- | --- | ---: | ---: | --- | ---: | --- |"]
    for row in summary["intersections"]:
        fpr = "undefined" if row["false_positive_rate"] is None else f"{row['false_positive_rate']:.1%} ({row['fpr_lower']:.1%} to {row['fpr_upper']:.1%})"
        lines.append(f"| {row['sex']} | {row['housing_status']} | {row['applicants']} | {row['false_flags']}/{row['non_defaults']} | "
                     f"{fpr} | {row['missed_defaults']}/{row['defaults']} | {'Yes' if row['small_group'] else 'No'} |")
    lines += ["", "## Calibration within risk bands", "",
              "For each of the five audit attributes I compare mean predicted risk with the observed default rate in "
              "fixed 10-point probability bands and in the existing close-decline band. The observed-minus-predicted "
              "gap is positive when observed defaults exceed the predicted average. Its 95% interval is the Wilson "
              "outcome-rate interval minus the fixed mean prediction. It does not account for fitting, feature selection "
              "or threshold-selection uncertainty, and is not a future-applicant prediction interval.", "",
              "Agreement in a group's overall mean does not establish calibration in every band, explain away its "
              "false-positive gap or establish fair treatment. Empty bands have undefined rates. Thin bands are "
              "flagged and should not support strong comparisons.", "",
              "![Calibration by sex and housing](calibration_by_group.png)", "",
              "## Limits", ""]
    lines += [f"- {item}" for item in summary["limitations"]]
    lines += ["", "## Saved evidence", "",
              "[Summary](summary.json) · [Intersection counts](intersectional_errors.csv) · "
              "[Calibration bands](calibration_bands.csv) · [Group review coverage](review_coverage_by_group.csv) · "
              "[Fixed analysis plan](protocol.json) · [Source hashes](metadata.json)", "",
              "```sh", "OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m src.studies.review_fairness_extensions", "```", ""]
    return "\n".join(lines)


def run(train_file=PROCESSED_DIR / "train.csv", oof_file=OOF_FILE, policy_file=POLICY_FILE,
        report_dir=REPORT_DIR, analysis_date="2026-11-26"):
    """I save a fixed descriptive audit of existing development predictions."""
    date.fromisoformat(analysis_date)
    train_file = validate_training_path(train_file)
    oof_file = validate_training_path(oof_file)
    report_dir = Path(report_dir); report_dir.mkdir(parents=True, exist_ok=True)
    protocol = dict(analysis_date=analysis_date, analysis="descriptive extension of saved development OOF scores",
                    intersections=["sex", "housing_status"], minimum_per_class=MIN_CLASS,
                    calibration_attributes=PROTECTED, fixed_probability_edges=RISK_EDGES.tolist(),
                    close_band_width=BAND_WIDTH, review_segments=list(REVIEW_SEGMENTS),
                    model_refit=False, threshold_tuning=False, test_set_used=False,
                    intervals="95% Wilson outcome intervals conditional on fixed fitted scores and cutoff")
    (report_dir / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    train = pd.read_csv(train_file)
    predictions = pd.read_csv(oof_file)
    if not train[ID_COL].is_unique or not predictions[ID_COL].is_unique or set(train[ID_COL]) != set(predictions[ID_COL]):
        raise ValueError("Development rows and saved predictions must match one-to-one by application ID.")
    check = train.set_index(ID_COL).loc[predictions[ID_COL]]
    if not np.array_equal(check[TARGET].to_numpy(), predictions[TARGET].to_numpy()):
        raise ValueError("Development labels do not match the saved out-of-fold predictions.")
    scores = predictions.probability.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Saved out-of-fold probabilities must be finite and between zero and one.")
    data = predictions.copy(); data["employment_status"] = check.employment_status.to_numpy()
    policy = json.loads(Path(policy_file).read_text()); cutoff = float(policy["cutoff"])
    if not np.array_equal(scores >= cutoff, data.flagged.to_numpy(dtype=bool)):
        raise ValueError("The saved flag decisions do not match the current cut-off.")
    overall, intersections, groups, calibration = calculate_tables(data, cutoff)
    headline = []
    for attribute, first, second in [("sex", "Female", "Male"), ("housing_status", "Renting", "Mortgage")]:
        indexed = groups.loc[groups.attribute.eq(attribute)].set_index("group")
        a, b = indexed.loc[first], indexed.loc[second]
        gap, lo, hi = newcombe_gap(a.false_flags, a.non_defaults, b.false_flags, b.non_defaults)
        headline.append(dict(attribute=attribute, first=first, second=second, difference=gap, lower=lo, upper=hi))
    limitations = [
        "These are synthetic development records, not evidence about a real lending population.",
        "Each score excludes its own record from fitting, but the common cutoff was selected and described on the same pooled scores.",
        "Intervals hold fitted scores and threshold fixed; they do not cover model fitting or selection uncertainty.",
        "The many group and band comparisons have no multiplicity adjustment; small class counts are marked inconclusive.",
        "Audit fields are excluded from prediction inputs, but other inputs can still act as proxies.",
        "Referral coverage is not demonstrated error correction; staff decisions and resulting outcomes have not been evaluated.",
        "No equal-rate or legal-compliance conclusion follows from these tables.",
    ]
    summary = dict(schema_version=1, analysis_date=analysis_date, model=policy["model"], cutoff=cutoff,
                   evidence_scope="Development out-of-fold predictions; common threshold chosen on the same scores",
                   status="descriptive development evidence", minimum_per_class=MIN_CLASS,
                   overview=overall, headline_gaps=headline, intersections=clean_records(intersections),
                   calibration=clean_records(calibration), review_groups=clean_records(groups),
                   review_policy=dict(band_width=BAND_WIDTH, employment_segments=list(REVIEW_SEGMENTS),
                                      final_staff_outcomes_evaluated=False), limitations=limitations)
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    intersections.to_csv(report_dir / "intersectional_errors.csv", index=False)
    groups.to_csv(report_dir / "review_coverage_by_group.csv", index=False)
    calibration.to_csv(report_dir / "calibration_bands.csv", index=False)
    plot_calibration(calibration, report_dir / "calibration_by_group.png")
    metadata = dict(analysis_date=analysis_date, model_refit=False, test_set_used=False,
                    input_sha256={str(Path(path).relative_to(ROOT)): sha256(Path(path).read_bytes()).hexdigest()
                                  for path in [train_file, oof_file, policy_file]},
                    source_sha256={str(Path(path).relative_to(ROOT)): sha256(Path(path).read_bytes()).hexdigest()
                                   for path in [__file__, ROOT / "src/model/review_policy.py"]})
    (report_dir / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (report_dir / "fairness_extensions.md").write_text(markdown_report(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    arguments = parser.parse_args()
    result = run(train_file=arguments.train_file, report_dir=arguments.report_dir)
    print(json.dumps({"report_dir": str(arguments.report_dir), "overview": result["overview"]}, indent=2))
