"""I reconstruct one held-out false flag for the development demonstration.

Run from the project root with: python -m src.studies.review_failure_case
"""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.core.config import ID_COL, PROCESSED_DIR, ROOT, TARGET
from src.model.predict_applicant import MODEL_PATH, assess_applicant
from src.core.preprocessing import INPUT_COLUMNS, build_model_pipeline, select_model_inputs
from src.model.train_baseline import _fit


def choose_false_flag(predictions, cutoff):
    """I choose the nearest held-out false flag above the cutoff, breaking ties by ID."""
    eligible = predictions.loc[
        predictions[TARGET].eq(0)
        & predictions["logistic_regression_probability"].ge(cutoff)
    ]
    if eligible.empty:
        raise ValueError("The saved development predictions contain no false flag at this cutoff.")
    return eligible.sort_values(
        ["logistic_regression_probability", ID_COL], kind="stable"
    ).iloc[0]


def review_failure_case(output_dir):
    """I read only development data and reconstruct the selected record's held-out model."""
    train_file = PROCESSED_DIR / "train.csv"
    predictions_file = ROOT / "reports" / "01_baseline" / "baseline_oof_predictions.csv"
    metadata = json.loads((ROOT / "reports" / "01_baseline" / "baseline_metadata.json").read_text())
    training_hash = hashlib.sha256(train_file.read_bytes()).hexdigest()
    if training_hash != metadata["training_file_sha256"]:
        raise ValueError("The development data differ from the saved baseline run.")
    data = pd.read_csv(train_file)
    predictions = pd.read_csv(predictions_file)
    if not data[ID_COL].is_unique or not predictions[ID_COL].is_unique:
        raise ValueError("Each development application needs one unique ID.")
    if data[ID_COL].tolist() != predictions[ID_COL].tolist():
        raise ValueError("Saved predictions must match the development rows in order.")
    if not data[TARGET].equals(predictions[TARGET]):
        raise ValueError("Saved labels must match the development labels.")
    cutoff = float(metadata["threshold"])
    selected = choose_false_flag(predictions, cutoff)
    position = predictions.index[predictions[ID_COL].eq(selected[ID_COL])][0]
    X = select_model_inputs(data)
    y = data[TARGET].astype(int)
    splitter = StratifiedKFold(
        n_splits=metadata["cv_folds"], shuffle=True,
        random_state=metadata["random_state"],
    )
    assigned_folds = np.zeros(len(data), dtype=int)
    selected_split = None
    for fold, (fit_rows, validation_rows) in enumerate(splitter.split(X, y), start=1):
        assigned_folds[validation_rows] = fold
        if position in validation_rows:
            selected_split = (fold, fit_rows, validation_rows)
    if not np.array_equal(assigned_folds, predictions["fold"].to_numpy()):
        raise ValueError("Reconstructed folds do not match the saved validation folds.")
    if selected_split is None:
        raise ValueError("The selected application has no validation fold.")
    fold, fit_rows, validation_rows = selected_split
    if position in fit_rows:
        raise ValueError("The failure example must be outside its model's fitting rows.")
    fitted = _fit(build_model_pipeline(), X.iloc[fit_rows], y.iloc[fit_rows])
    record = X.iloc[position].to_dict()
    held_out = assess_applicant(record, cutoff=cutoff, pipeline=fitted)
    saved_probability = float(selected["logistic_regression_probability"])
    # Baseline CSV probabilities were rounded to ten decimal places when written.
    if not np.isclose(held_out["probability"], saved_probability, rtol=0, atol=5.1e-11):
        raise ValueError("The reconstructed score does not reproduce the saved held-out score.")
    app_result = assess_applicant(record, cutoff=cutoff)
    if not held_out["flagged"] or not app_result["flagged"]:
        raise ValueError("This demonstration needs a false flag in both the held-out and app views.")
    result = {
        "application_id": str(selected[ID_COL]), "label": int(selected[TARGET]),
        "selection_rule": "Nearest held-out false flag above the provisional cutoff; ID breaks ties",
        "fold": int(fold), "fitting_rows": len(fit_rows),
        "validation_rows": len(validation_rows), "selected_row_used_for_fold_fit": False,
        "cutoff": cutoff, "saved_oof_probability": saved_probability,
        "reconstructed_oof_probability": held_out["probability"],
        "held_out_intercept": held_out["intercept"],
        "held_out_log_odds": held_out["log_odds"],
        "held_out_contribution_sum": float(held_out["contributions"]["contribution"].sum()),
        "saved_app_probability": app_result["probability"],
        "saved_app_fit_includes_selected_record": True,
        "test_set_used": False, "training_file_sha256": training_hash,
        "baseline_oof_sha256": hashlib.sha256(predictions_file.read_bytes()).hexdigest(),
        "saved_app_model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
        "reconstruction_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "package_versions": {
            name: version(name) for name in ["joblib", "numpy", "pandas", "scikit-learn"]
        },
        "held_out_reason_groups": held_out["reasons"].to_dict(orient="records"),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([record], columns=INPUT_COLUMNS).to_csv(
        output_dir / "failure_case_inputs.csv", index=False
    )
    held_out["contributions"].to_csv(
        output_dir / "failure_case_contributions.csv", index=False, float_format="%.12g"
    )
    (output_dir / "failure_case_metadata.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    top_reasons = held_out["reasons"].loc[held_out["reasons"]["contribution"] > 0].head(3)
    lines = [
        "# Development example the model handles badly", "",
        f"Application **{result['application_id']}** is a false default flag at the provisional "
        f"{cutoff:.0%} cutoff. Its held-out risk estimate is **{held_out['probability']:.6%}**, "
        "while its recorded label is **0**, meaning no default recorded within 24 months.", "",
        "## Why this application was chosen", "",
        "This is the held-out false flag closest to the cutoff, with application ID breaking "
        "any ties. It was deliberately selected to examine an error near the decision boundary. "
        "It is not a representative sample or an estimate of the overall error rate.", "",
        "## The held-out evidence", "",
        f"The record belongs to validation fold {fold}. A reconstruction fits preprocessing and "
        f"logistic regression on the other {len(fit_rows):,} development records. This validation "
        f"fold contains {len(validation_rows):,} records; the reconstruction scores the selected "
        "application, which is absent from the fitting set. Fold assignments and labels "
        "match the saved baseline outputs. "
        "The reconstructed score agrees with the saved score to its ten-decimal export precision. "
        "The reserved test split is not loaded.", "",
        "| View | Estimated default risk | Flag at 50% | Role |",
        "| --- | --- | --- | --- |",
        f"| Held-out fold model | {held_out['probability']:.6%} | Yes | Independent of this record's fitting |",
        f"| Current saved app model | {app_result['probability']:.6%} | Yes | Live illustration fitted on all development rows |",
        "", "The current app model was fitted on all 4,800 development records, including this "
        "application. Its displayed score is therefore not an independent performance result. "
        "The false-flag evidence comes from the held-out prediction. The two fitted models "
        "have different coefficients and preparation values, so their scores need not match.", "",
        "## What raised the held-out score", "",
        "The table groups related inputs. Values are contributions to log-odds, not changes in "
        "percentage points. They describe the model's calculation and do not establish what "
        "caused the applicant's outcome.", "",
        "| Positive reason group | Contribution to log-odds |", "| --- | ---: |",
    ]
    for row in top_reasons.itertuples(index=False):
        lines.append(f"| {row.reason} | {row.contribution:+.6f} |")
    lines += [
        "", f"The intercept is {held_out['intercept']:+.8f}. All 47 contributions sum to "
        f"{result['held_out_contribution_sum']:+.8f}. Together they give log-odds "
        f"{held_out['log_odds']:+.8f}, which converts to the held-out probability above. "
        "The full terms are in `failure_case_contributions.csv`.", "",
        "## Consequences and limits", "",
        "If every default flag led directly to a decline, this application would be declined "
        "despite its non-default label for the observed two-year period. In a real lending "
        "process, such a mistake could deny access to credit and would need a suitable review "
        "and correction route. These are synthetic records, so there is no real person harmed "
        "by this demonstration. A zero label also does not prove repayment over the full loan term.", "",
        "The held-out estimate is only slightly above 50%. A small cutoff change could reverse "
        "the flag, but changing a cutoff to rescue one chosen example would not justify a policy. "
        "The overall false-flag allowance and group trade-offs need to be assessed across "
        "the development predictions before final selection.", "",
        "## Demonstration and feedback", "",
        "For the demonstration, I'll enter this application's 20 inputs from "
        "`failure_case_inputs.csv` into the app and select the earlier 50% reference cutoff. "
        "I'll explain why its score differs from the "
        "held-out prediction before showing the draft notice. The two fictional examples "
        "will let me show how changing debt changes the risk estimate. At the feedback "
        "session, I want to ask my tutor how I should justify the number of false flags, "
        "whether the notice is clear, and whether flagged applications should be declined "
        "or reviewed.", "",
        "**19 November update:** the app now starts with the provisional 55.75% lower-false-flag "
        "candidate. Both scores for this record are below that candidate. This report preserves "
        "the historical error at 50%; it does not describe a false flag at the new default. "
        "The [false-flag review](../06_false_flags/false_flag_review.md) records the population-level trade-off. "
        "Changing the cutoff does not change either predicted probability. I will review the "
        "failure demonstration again when I fix the final model and cutoff.", "",
        "I can reproduce the report and fold explanation by running this command from the "
        "project root.", "", "```bash",
        "python -m src.studies.review_failure_case", "```", "",
        "The command reads `train.csv`, the existing baseline metadata and predictions, "
        "and the saved app artifact. It saves this report, the 20 input values, all 47 held-out "
        "contributions and the reconstruction metadata. It does not replace the model or "
        "existing comparison outputs.", "",
    ]
    (output_dir / "failure_case.md").write_text("\n".join(lines), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "11_failure_case")
    args = parser.parse_args()
    result = review_failure_case(args.output_dir)
    print(
        f"{result['application_id']}: held-out risk {result['reconstructed_oof_probability']:.6%}; "
        f"saved app risk {result['saved_app_probability']:.6%}; label {result['label']}"
    )
