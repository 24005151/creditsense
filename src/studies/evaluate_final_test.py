"""I freeze the selected decisions before opening the reserved outcomes, then assess them once.

This runner never fits a predictor or chooses a cut-off. A durable started marker prevents
an accidental second scoring attempt, including after an interrupted run. The Markdown
report can be rendered again from the saved results without scoring applicants again.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.core.config import ID_COL, PROTECTED, ROOT, TARGET
from src.core.preprocessing import INPUT_COLUMNS, _validate_inputs, select_model_inputs
from src.model.final_model import check_constraint
from src.model.review_policy import BAND_WIDTH, REVIEW_SEGMENTS
from src.model.train_baseline import calibration_table
from src.model.train_final_model import counts, group_table
from src.studies.review_fairness_extensions import calculate_tables
from src.studies.review_validation import newcombe_gap, wilson_interval


REPORT_NAME = "19_final_test"
MODEL_FILES = {
    "selected_ebm": "models/ebm_final.joblib",
    "logistic_comparator": "models/logistic_baseline.joblib",
}
POLICY_FILES = {
    "selected_ebm": "reports/14_final_model/final_model_policy.json",
    "logistic_comparator": "reports/06_false_flags/false_flag_policy.json",
}
SUPPORT_FILES = ["models/ebm_seed_checks.joblib", "models/ebm_final_shap_reference.npz"]
SOURCE_FILES = [
    "src/core/config.py", "src/core/preprocessing.py", "src/preprocessing.py",
    "src/model/final_model.py", "src/model/train_final_model.py", "src/model/train_baseline.py",
    "src/model/review_policy.py", "src/explain/explain_ebm_shap.py", "src/model/assess_final.py",
    "src/studies/evaluate_final_test.py", "src/studies/review_validation.py",
    "src/studies/review_threshold_options.py", "src/studies/review_fairness_extensions.py",
]
PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "interpret-core", "shap"]
REQUIRED_COLUMNS = [ID_COL, *INPUT_COLUMNS, *PROTECTED, TARGET]


def file_hash(path):
    """I fingerprint file bytes without parsing applicant records or their outcomes."""
    return sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    """I record actual UTC timestamps so the freeze precedes the evaluation."""
    return datetime.now(timezone.utc).isoformat()


def clean_json(value):
    """I write undefined rates as JSON null, never as non-standard NaN values."""
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value, exclusive=True):
    """I refuse to silently replace a freeze, ledger status or completed result."""
    with Path(path).open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(clean_json(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_ledger(report_dir, ledger):
    """I atomically replace my own prediction journal so an interrupted save keeps its earlier checkpoint."""
    destination = Path(report_dir) / "final_test_predictions.csv"
    pending = Path(report_dir) / "final_test_predictions.pending.csv"
    with pending.open("x", encoding="utf-8", newline="") as handle:
        ledger.to_csv(handle, index=False, float_format="%.17g")
        handle.flush()
        os.fsync(handle.fileno())
    pending.replace(destination)


def validate_data(data, expected_rows=None):
    """I check identity, exact binary outcomes, schema and valid prediction inputs before scoring."""
    if not data.columns.is_unique or set(data.columns) != set(REQUIRED_COLUMNS):
        raise ValueError("The evaluation needs exactly the declared 27 applicant columns.")
    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(f"Expected {expected_rows} applicant records, found {len(data)}.")
    ids = data[ID_COL]
    if ids.isna().any() or not ids.is_unique or ids.astype(str).str.strip().eq("").any():
        raise ValueError("Applicant identities must be unique and non-missing.")
    labels = data[TARGET]
    if (not pd.api.types.is_numeric_dtype(labels) or pd.api.types.is_bool_dtype(labels)
            or not labels.isin([0, 1]).all() or set(labels.unique()) != {0, 1}):
        raise ValueError("Outcomes must contain both exact binary numeric labels, 0 and 1.")
    if data[PROTECTED].isna().any().any():
        raise ValueError("The supplied evaluation must retain every declared audit attribute.")
    _validate_inputs(select_model_inputs(data))


def _valid_cutoff(value):
    """I require a finite probability cut-off already chosen on development data."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 < value < 1:
        raise ValueError("A frozen cut-off must be a finite number strictly between zero and one.")
    return float(value)


def freeze(root=ROOT, train_file=None, test_file=None, report_dir=None, expected_test_rows=1200):
    """I save the decisions and hashes before reading the reserved CSV as applicant data.

    The test file is hashed as opaque bytes only. The development split supplies the
    majority-class reference, its probability prior and the expected input schema.
    """
    root = Path(root).resolve()
    train_file = Path(train_file or root / "data/processed/train.csv").resolve()
    test_file = Path(test_file or root / "data/processed/test.csv").resolve()
    report_dir = Path(report_dir or root / "reports" / REPORT_NAME).resolve()
    if train_file == test_file:
        raise ValueError("Development and reserved paths must differ.")
    if not isinstance(expected_test_rows, int) or isinstance(expected_test_rows, bool) or expected_test_rows < 2:
        raise ValueError("The expected reserved sample size must be declared before evaluation.")
    if report_dir.exists() and any(report_dir.iterdir()):
        raise FileExistsError("The freeze directory is not empty; existing evidence must not be overwritten.")
    development = pd.read_csv(train_file)
    validate_data(development)
    prior = float(development[TARGET].mean())
    if prior >= .5:
        raise ValueError("This declared majority reference expects the development majority to be non-default.")
    artifacts = {}
    models = {}
    for name, relative in MODEL_FILES.items():
        policy_relative = POLICY_FILES[name]
        policy = json.loads((root / policy_relative).read_text())
        model_sha = file_hash(root / relative)
        if policy.get("model_sha256") != model_sha or policy.get("test_set_used") is not False:
            raise ValueError(f"The saved {name} policy must match its model and exclude reserved tuning.")
        models[name] = {"model_file": relative, "policy_file": policy_relative,
                        "cutoff": _valid_cutoff(policy.get("cutoff")), "model_sha256": model_sha}
        artifacts[relative], artifacts[policy_relative] = model_sha, file_hash(root / policy_relative)
    for relative in SUPPORT_FILES:
        artifacts[relative] = file_hash(root / relative)
    selected_policy = json.loads((root / POLICY_FILES["selected_ebm"]).read_text())
    if artifacts[SUPPORT_FILES[0]] != selected_policy.get("seed_models_sha256"):
        raise ValueError("The seed refits do not match the selected policy.")
    selected = joblib.load(root / MODEL_FILES["selected_ebm"])
    evidence = check_constraint(selected)
    if not evidence["passed"]:
        raise ValueError("The selected saved model fails the declared constraint.")
    models["majority_reference"] = {"cutoff": .5, "constant_probability": prior, "majority_class": 0}
    protocol = {
        "schema_version": 1, "frozen_at_utc": utc_now(), "status": "frozen_before_final_predictive_evaluation",
        "root_at_freeze": str(root), "development_file": str(train_file), "reserved_file": str(test_file),
        "development_sha256": file_hash(train_file), "reserved_sha256": file_hash(test_file),
        "development_rows": len(development), "development_default_prior": prior,
        "expected_reserved_rows": expected_test_rows, "required_columns": REQUIRED_COLUMNS,
        "input_columns": INPUT_COLUMNS, "audit_attributes": PROTECTED,
        "models": models, "artifact_sha256": artifacts,
        "source_sha256": {relative: file_hash(root / relative) for relative in SOURCE_FILES},
        "fitted_preprocessing_fingerprint": joblib.hash(selected.named_steps["preprocessing"]),
        "constraint": evidence, "split_seed": 42, "test_fraction": .2,
        "decision_rule": "probability >= each model's previously fixed cut-off",
        "planned_probability_metrics": ["roc_auc", "average_precision", "brier_score", "log_loss"],
        "planned_classification_metrics": ["tp", "fp", "fn", "tn", "precision", "recall", "specificity",
                                           "false_positive_rate", "false_negative_rate", "accuracy", "decline_rate"],
        "intervals": "95% Wilson binomial intervals for rates; Newcombe differences; fixed model and cut-off",
        "calibration_edges": np.linspace(0, 1, 11).tolist(), "minimum_per_class": 50,
        "exploratory_intersection": ["sex", "housing_status"],
        "planned_gaps": [["sex", "Female", "Male"], ["housing_status", "Renting", "Mortgage"]],
        "review_policy": {"close_band_width": BAND_WIDTH, "employment_segments": list(REVIEW_SEGMENTS),
                          "measured_outcomes": False},
        "no_fitting": True, "no_threshold_tuning": True,
        "reserved_csv_parsed_at_freeze": False,
        "prior_reserved_use": "Split-integrity checks inspected the file structurally; not used for fitting, model selection, cut-off tuning or predictive evaluation before this final assessment.",
        "after_evaluation": "Keep the frozen choice unchanged. Any later tuning needs new independent validation.",
        "versions": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
        "limitations": [
            "Synthetic random held-out records do not establish real-world or temporal generalisation.",
            "Development model selection reused one sample; the reserved assessment is a single final snapshot.",
            "The development five-per-cent false-positive allowance is not a reserved or future guarantee.",
            "Comparators retain their own predeclared cut-offs; their held-out false-positive rates may differ.",
            "Intervals condition on this fitted model and frozen choices; they omit fitting and dataset-generation uncertainty.",
            "Group and risk-band comparisons are descriptive, unadjusted for multiplicity; small class counts are inconclusive.",
            "A recorded non-default within 24 months is not proof of full repayment or suitability for credit.",
            "Referral coverage does not establish reviewer decisions or corrected errors.",
            "Meridian's actual legacy rules and outcomes are unavailable, so superiority to that system is unmeasured.",
        ],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = report_dir / "freeze_protocol.json"
    write_json(protocol_path, protocol)
    write_json(report_dir / "freeze_receipt.json", {"frozen_at_utc": protocol["frozen_at_utc"],
                                                  "protocol_sha256": file_hash(protocol_path),
                                                  "reserved_csv_parsed": False})
    return protocol


def verify_freeze(report_dir, root=ROOT):
    """I refuse changed data, decision code, saved preprocessing, models, policies or package versions."""
    root, report_dir = Path(root).resolve(), Path(report_dir)
    path = report_dir / "freeze_protocol.json"
    receipt = json.loads((report_dir / "freeze_receipt.json").read_text())
    if receipt["protocol_sha256"] != file_hash(path):
        raise ValueError("The frozen protocol changed.")
    protocol = json.loads(path.read_text())
    for section in ["artifact_sha256", "source_sha256"]:
        for relative, digest in protocol[section].items():
            if file_hash(root / relative) != digest:
                raise ValueError(f"A frozen decision file changed: {relative}")
    for key in ["development", "reserved"]:
        if file_hash(protocol[f"{key}_file"]) != protocol[f"{key}_sha256"]:
            raise ValueError(f"The frozen {key} dataset changed.")
    versions = {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}}
    if versions != protocol["versions"]:
        raise ValueError("The frozen prediction environment changed.")
    return protocol


def probability_metrics(labels, probabilities, cutoff):
    """I calculate classification rates and probability scores without choosing a new policy."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if probabilities.shape != labels.shape or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predictions must be one finite probability per record, between zero and one.")
    flagged = probabilities >= cutoff
    row = counts(labels, flagged)
    row.update(specificity=row["tn"] / row["non_defaults"] if row["non_defaults"] else None,
               accuracy=float((flagged == labels).mean()), roc_auc=float(roc_auc_score(labels, probabilities)),
               average_precision=float(average_precision_score(labels, probabilities)),
               brier_score=float(brier_score_loss(labels, probabilities)),
               log_loss=float(log_loss(labels, probabilities, labels=[0, 1])), cutoff=float(cutoff))
    denominators = {"precision": (row["tp"], row["declined"]), "recall": (row["tp"], row["defaults"]),
                    "specificity": (row["tn"], row["non_defaults"]),
                    "false_positive_rate": (row["fp"], row["non_defaults"]),
                    "false_negative_rate": (row["fn"], row["defaults"]),
                    "accuracy": (row["tp"]+row["tn"], row["applicants"]),
                    "decline_rate": (row["declined"], row["applicants"]),
                    "default_rate": (row["defaults"], row["applicants"])}
    row["rate_intervals"] = {name: {"events": numerator, "denominator": total,
                                         "lower": wilson_interval(numerator, total)[0],
                                         "upper": wilson_interval(numerator, total)[1]}
                             for name, (numerator, total) in denominators.items()}
    return clean_json(row)


def group_gaps(groups):
    """I calculate the two predeclared contrasts without searching for a favourable comparison."""
    rows = []
    for attribute, first, second in [("sex", "Female", "Male"), ("housing_status", "Renting", "Mortgage")]:
        subset = groups.loc[groups.audit_attribute.eq(attribute)].set_index("group")
        for rate, count, total in [("false_positive_rate", "fp", "non_defaults"), ("false_negative_rate", "fn", "defaults")]:
            if first not in subset.index or second not in subset.index:
                values, warning = (None, None, None), True
            else:
                a, b = subset.loc[first], subset.loc[second]
                values = newcombe_gap(int(a[count]), int(a[total]), int(b[count]), int(b[total]))
                warning = bool(a.small_group or b.small_group)
            rows.append({"attribute": attribute, "first": first, "second": second, "metric": rate,
                         "difference": values[0], "lower": values[1], "upper": values[2], "small_group": warning})
    return clean_json(rows)


def evaluate(report_dir=None, root=ROOT):
    """I open the reserved outcomes once and save every predeclared prediction without refitting."""
    root = Path(root).resolve()
    report_dir = Path(report_dir or root / "reports" / REPORT_NAME).resolve()
    started = report_dir / "evaluation_started.json"
    if started.exists() or (report_dir / "evaluation_completed.json").exists():
        raise FileExistsError("Reserved scoring already started. Use render on saved outputs; do not score again.")
    protocol = verify_freeze(report_dir, root)
    write_json(started, {"started_at_utc": utc_now(), "protocol_sha256": file_hash(report_dir / "freeze_protocol.json"),
                         "status": "started; a second scoring attempt is prohibited"})
    try:
        development = pd.read_csv(protocol["development_file"])
        data = pd.read_csv(protocol["reserved_file"])
        validate_data(development, protocol["development_rows"])
        validate_data(data, protocol["expected_reserved_rows"])
        if set(data[ID_COL]) & set(development[ID_COL]):
            raise ValueError("Development and reserved identities overlap.")
        X, y = select_model_inputs(data), data[TARGET].to_numpy(dtype=int)
        ledger = data[[ID_COL, *PROTECTED, TARGET]].copy()
        write_ledger(report_dir, ledger)
        summaries, group_frames, calibrations = {}, [], []
        for name, settings in protocol["models"].items():
            if name == "majority_reference":
                probabilities = np.full(len(data), settings["constant_probability"], dtype=float)
            else:
                pipeline = joblib.load(root / settings["model_file"])
                if list(pipeline.classes_) != [0, 1]:
                    raise ValueError("Saved predictor class order must be [0, 1].")
                if name == "selected_ebm" and joblib.hash(pipeline.named_steps["preprocessing"]) != protocol["fitted_preprocessing_fingerprint"]:
                    raise ValueError("The saved fitted preprocessing changed.")
                probabilities = np.asarray(pipeline.predict_proba(X), dtype=float)[:, 1]
            summary = probability_metrics(y, probabilities, settings["cutoff"])
            ledger[f"{name}_probability"] = probabilities
            ledger[f"{name}_flagged"] = (probabilities >= settings["cutoff"]).astype(int)
            # Each successful predictor is saved immediately, so a later failure cannot erase its evidence.
            write_ledger(report_dir, ledger)
            summaries[name] = summary
            groups = group_table(data, probabilities >= settings["cutoff"])
            groups.insert(0, "model", name); group_frames.append(groups)
            calibrations.append(pd.DataFrame(calibration_table(y, probabilities, name)))
        selected_scores = ledger.selected_ebm_probability.to_numpy()
        review, intersections, review_groups, bands = calculate_tables(data.assign(probability=selected_scores), protocol["models"]["selected_ebm"]["cutoff"])
        review["staff_outcomes_measured"] = False
        selected_groups = group_frames[list(protocol["models"]).index("selected_ebm")]
        results = {"schema_version": 1, "evaluated_at_utc": utc_now(), "scope": "once-only reserved synthetic hold-out",
                   "model_selection_changed": False, "predictor_refitted": False, "cutoffs_changed": False,
                   "models": summaries, "selected_group_gaps": group_gaps(selected_groups),
                   "review_coverage": clean_json(review), "limitations": protocol["limitations"]}
        pd.concat(group_frames, ignore_index=True).to_csv(report_dir / "group_metrics.csv", index=False, float_format="%.17g")
        pd.concat(calibrations, ignore_index=True).to_csv(report_dir / "calibration.csv", index=False, float_format="%.17g")
        intersections.to_csv(report_dir / "intersectional_errors.csv", index=False, float_format="%.17g")
        review_groups.to_csv(report_dir / "review_coverage_by_group.csv", index=False, float_format="%.17g")
        bands.to_csv(report_dir / "selected_group_calibration.csv", index=False, float_format="%.17g")
        write_json(report_dir / "metrics.json", results)
        verify_freeze(report_dir, root)
        output_files = ["final_test_predictions.csv", "group_metrics.csv", "calibration.csv", "intersectional_errors.csv",
                        "review_coverage_by_group.csv", "selected_group_calibration.csv", "metrics.json"]
        metadata = {"protocol_sha256": file_hash(report_dir / "freeze_protocol.json"),
                    "input_and_decision_hashes_unchanged": True, "model_and_policy_unchanged": True,
                    "reserved_rows": len(data), "development_reserved_id_overlap": 0,
                    "outputs_sha256": {name: file_hash(report_dir / name) for name in output_files},
                    "privacy": "Synthetic applicant-level ledger retained locally; no real people or external transmissions.",
                    "versions": protocol["versions"]}
        write_json(report_dir / "metadata.json", metadata)
        write_json(report_dir / "evaluation_completed.json", {"completed_at_utc": utc_now(),
                   "protocol_sha256": metadata["protocol_sha256"], "metadata_sha256": file_hash(report_dir / "metadata.json"),
                   "status": "completed; no further tuning on these reserved outcomes"})
        render_report(report_dir)
        return results
    except Exception as error:
        if not (report_dir / "evaluation_completed.json").exists():
            write_json(report_dir / "evaluation_failure.json", {"failed_at_utc": utc_now(), "exception": type(error).__name__,
                       "message": str(error), "scoring_restart_permitted": False,
                       "instruction": "Preserve this evidence. Diagnose without another reserved scoring pass."})
        raise


def _percentage(value):
    """I label a rate with no denominator as undefined."""
    return "undefined" if value is None or pd.isna(value) else f"{value:.2%}"


def render_report(report_dir):
    """I regenerate explanatory Markdown from completed saved outputs, without loading any predictor or source CSV."""
    report_dir = Path(report_dir)
    if not (report_dir / "evaluation_completed.json").is_file():
        raise ValueError("A completed saved evaluation is required before rendering its report.")
    metadata = json.loads((report_dir / "metadata.json").read_text())
    for name, digest in metadata["outputs_sha256"].items():
        if file_hash(report_dir / name) != digest:
            raise ValueError(f"A completed evaluation output changed: {name}")
    result = json.loads((report_dir / "metrics.json").read_text())
    protocol = json.loads((report_dir / "freeze_protocol.json").read_text())
    selected = result["models"]["selected_ebm"]
    lines = ["# Final reserved evaluation", "", f"Evaluation completed: {result['evaluated_at_utc']}", "",
             "I froze the saved EBM, its fitted preprocessing, cut-off, explanation reference, review rule, comparator "
             "policies and analysis code before this reserved predictive evaluation. Earlier split-integrity checks "
             "inspected the reserved file structurally, but it was not used for fitting, selection, cut-off tuning or "
             "predictive performance evaluation. The same saved pipelines "
             "then scored the reserved records once. No predictor was fitted and no cut-off or model was changed "
             "after these results. The freeze hashes the reserved file as opaque bytes, without inspecting outcomes.", "",
             f"The selected EBM uses its previously chosen cut-off of {selected['cutoff']:.10f} "
             f"({_percentage(selected['cutoff'])}). Positive means a default within 24 months. A false positive is "
             "a model decline recommendation for a record with no observed default in that window; a false negative "
             "is a model approval recommendation for a recorded default. These recommendation metrics precede staff review.", "",
             "## Fixed comparisons", "",
             "The logistic comparator retains its development-selected cut-off. The naive reference always recommends "
             "approval and uses the development default prevalence as a constant probability. Comparators were "
             "declared before the reserved outcomes were evaluated; they are descriptive comparisons, not new model-selection candidates. "
             "The policies can produce different false-positive rates on the reserved sample.", "",
             "| Fixed model | TP | FP | FN | TN | Precision | Recall | FPR | Accuracy | ROC AUC | Average precision | Brier | Log loss |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in result["models"].items():
        lines.append(f"| {name} | {row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | {_percentage(row['precision'])} | "
                     f"{_percentage(row['recall'])} | {_percentage(row['false_positive_rate'])} | {_percentage(row['accuracy'])} | "
                     f"{row['roc_auc']:.4f} | {row['average_precision']:.4f} | {row['brier_score']:.4f} | {row['log_loss']:.4f} |")
    lines += ["", "## Selected model errors and uncertainty", "",
              f"Among {selected['applicants']:,} reserved records, {selected['defaults']} have a recorded default and "
              f"{selected['non_defaults']} have none. The frozen model catches {selected['tp']} defaults, flags "
              f"{selected['fp']} non-defaults, misses {selected['fn']} defaults and correctly leaves {selected['tn']} "
              "non-defaults unflagged. Requested amounts are not measured losses or full repayment outcomes.", "",
              "| Rate | Events / denominator | Estimate | 95% Wilson interval |", "| --- | ---: | ---: | --- |"]
    for name, interval in selected["rate_intervals"].items():
        lines.append(f"| {name} | {interval['events']} / {interval['denominator']} | {_percentage(selected[name])} | "
                     f"{_percentage(interval['lower'])} to {_percentage(interval['upper'])} |")
    lines += ["", "The development allowance of no more than 5% false positives was a policy-selection rule on "
              "development scores, not a guarantee that this rate would hold on reserved or future applicants. "
              "The intervals describe finite-sample outcome variation for these frozen choices; they omit model-fitting "
              "and synthetic-population uncertainty.", "", "## Results by audit group", "",
              "The selected-model rows below use the same common cut-off. FPR denominators are non-defaults; "
              "FNR denominators are defaults. Any group with fewer than 50 members of either outcome class is "
              "marked inconclusive. Every comparator's group results are retained in the supporting CSV.", "",
              "| Attribute | Group | Applicants | Default rate | Decline rate | FP / non-defaults | FPR (95% interval) | FN / defaults | FNR (95% interval) | Small class |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |"]
    groups = pd.read_csv(report_dir / "group_metrics.csv")
    for row in groups.loc[groups.model.eq("selected_ebm")].itertuples(index=False):
        lines.append(f"| {row.audit_attribute} | {row.group} | {row.applicants} | {_percentage(row.default_rate)} | "
                     f"{_percentage(row.decline_rate)} | {row.fp}/{row.non_defaults} | {_percentage(row.false_positive_rate)} "
                     f"({_percentage(row.fpr_lower)} to {_percentage(row.fpr_upper)}) | {row.fn}/{row.defaults} | "
                     f"{_percentage(row.false_negative_rate)} ({_percentage(row.fnr_lower)} to {_percentage(row.fnr_upper)}) | "
                     f"{'Inconclusive' if row.small_group else 'No'} |")
    lines += ["", "| Predeclared contrast | Metric | Difference in percentage points | 95% Newcombe interval | Small class |",
              "| --- | --- | ---: | --- | --- |"]
    for row in result["selected_group_gaps"]:
        def pp(value):
            """I display a group-rate difference in percentage points."""
            return "undefined" if value is None else f"{100 * value:+.2f}"
        lines.append(f"| {row['first']} minus {row['second']} | {row['metric']} | {pp(row['difference'])} | "
                     f"{pp(row['lower'])} to {pp(row['upper'])} | {'Yes' if row['small_group'] else 'No'} |")
    review = result["review_coverage"]
    lines += ["", "## Proposed review coverage", "",
              f"Applying the unchanged review rule refers {review['reviewed']} of {review['declines']} model declines, "
              f"including {review['false_flags_reviewed']} false flags and {review['defaults_reviewed']} recorded defaults. "
              "No reviewer outcome or error correction is measured. Referring a case does not automatically approve "
              "it. Staff outcomes in the app remain demonstration records, separate from this prediction evaluation.", "",
              "## Calibration and limitations", "",
              "Calibration uses the predeclared ten equal-width probability bins. The supporting files retain counts, "
              "mean predictions, observed default rates and selected-model group bands. Empty or thin bands cannot "
              "support strong calibration conclusions. Fairness measures can conflict; leaving audit fields out does "
              "not remove proxy discrimination, and these descriptive comparisons do not establish legal compliance.", ""]
    lines.extend(f"- {item}" for item in result["limitations"])
    lines += ["", "## Evidence and reproduction", "",
              "[Freeze protocol](freeze_protocol.json) · [Freeze receipt](freeze_receipt.json) · [Metrics](metrics.json) · "
              "[Group metrics](group_metrics.csv) · [Calibration](calibration.csv) · "
              "[Intersectional errors](intersectional_errors.csv) · [Review coverage](review_coverage_by_group.csv) · "
              "[Group calibration](selected_group_calibration.csv) · [Metadata](metadata.json) · "
              "[Completed marker](evaluation_completed.json)", "",
              "The applicant-level prediction ledger is synthetic but remains an internal assessment artifact. "
              "It contains identities, labels and audit attributes and should not be confused with a public applicant notice.", "",
              "To render this report again without another prediction pass:", "", "```sh",
              "python -m src.studies.evaluate_final_test render", "```", ""]
    (report_dir / "final_evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    return report_dir / "final_evaluation.md"


def main():
    """I expose separate freeze, once-only evaluation and saved-result rendering commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["freeze", "evaluate", "render"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--test-file", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--expected-test-rows", type=int, default=1200)
    args = parser.parse_args()
    report_dir = args.report_dir or args.root / "reports" / REPORT_NAME
    if args.operation == "freeze":
        result = freeze(args.root, args.train_file, args.test_file, report_dir, args.expected_test_rows)
        print(f"Frozen before final reserved predictive evaluation: {result['frozen_at_utc']}")
        print(f"Selected EBM cut-off: {result['models']['selected_ebm']['cutoff']:.15f}")
    elif args.operation == "evaluate":
        result = evaluate(report_dir, args.root)
        row = result["models"]["selected_ebm"]
        print(f"Reserved evaluation completed once: {row['tp']} defaults caught, {row['fp']} false flags, "
              f"{row['fn']} missed defaults, {row['tn']} correct non-default decisions.")
        print(f"Precision {row['precision']:.2%}; recall {row['recall']:.2%}; FPR {row['false_positive_rate']:.2%}.")
        print("Saved predictor, preprocessing and cut-off unchanged; no fitting or threshold tuning.")
    else:
        print(render_report(report_dir))


if __name__ == "__main__":
    main()
