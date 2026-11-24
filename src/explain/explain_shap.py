"""I explain the saved logistic score with development-referenced SHAP values.

The independent-feature linear explanation needs only transformed background
means. Those means are saved during development, so live scoring never reads
applicant CSVs or fits a model. Values are in log-odds, not percentage points.
"""

import argparse
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
import shap
from sklearn.linear_model import LogisticRegression

from src.core.config import MODELS_DIR, PROCESSED_DIR
from src.core.preprocessing import select_model_inputs


MODEL_PATH = MODELS_DIR / "logistic_baseline.joblib"
REFERENCE_PATH = MODELS_DIR / "logistic_baseline_shap_reference.json"
SHAP_COLUMNS = ["feature", "transformed_value", "background_mean", "shap_value"]
METHOD = "linear_interventional_transformed_features"


def _fingerprint(pipeline):
    """This gives me a fingerprint of the fitted pipeline, so a reference cannot be used with a different model."""
    return joblib.hash(pipeline, hash_name="sha1")


def _check_model(pipeline):
    """I stop unless the pipeline ends in the binary logistic model, with class 1 meaning default."""
    model = pipeline.named_steps["model"]
    if (not isinstance(model, LogisticRegression)
            or model.classes_.tolist() != [0, 1] or model.coef_.shape[0] != 1):
        raise ValueError("SHAP requires the binary logistic model with class 1 for default.")
    return model


def create_reference(pipeline, development_frame, *, model_path, development_path=None):
    """I record all supplied development rows' transformed means and provenance.

    The input must be the development split used to fit the saved pipeline.
    This function transforms those rows; it does not refit any preprocessing.
    """
    _check_model(pipeline)
    model_path = Path(model_path)
    if development_path is not None:
        development_path = Path(development_path)
        if (development_path.name.lower() == "test.csv"
                or development_path.resolve() == (PROCESSED_DIR / "test.csv").resolve()):
            raise ValueError("The reserved final test split cannot provide the SHAP background.")
    if development_frame.empty:
        raise ValueError("The SHAP background needs development applications.")
    # I tie the reference to the complete fitted pipeline, including preprocessing.
    if _fingerprint(joblib.load(model_path)) != _fingerprint(pipeline):
        raise ValueError("The SHAP pipeline does not match the saved model artifact.")
    preprocessor = pipeline.named_steps["preprocessing"]
    transformed = preprocessor.transform(select_model_inputs(development_frame))
    if not np.isfinite(transformed).all():
        raise ValueError("The transformed SHAP background must contain finite values.")
    return {
        "schema_version": 1,
        "method": METHOD,
        "output_units": "log_odds_default_within_24m",
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "pipeline_fingerprint": _fingerprint(pipeline),
        "background_file": development_path.name if development_path is not None else None,
        "background_file_sha256": (
            hashlib.sha256(development_path.read_bytes()).hexdigest()
            if development_path is not None else None
        ),
        "background_rows": len(development_frame),
        "background_scope": "development_split_only",
        "test_set_used": False,
        "feature_names": preprocessor.get_feature_names_out().tolist(),
        "transformed_mean": np.asarray(transformed.mean(axis=0), dtype=float).tolist(),
        "package_versions": {
            name: version(name) for name in ["shap", "scikit-learn", "numpy", "joblib"]
        },
    }


def write_reference(pipeline, development_frame, reference_path=REFERENCE_PATH,
                    *, model_path=MODEL_PATH, development_path=None):
    """I save a compact SHAP reference beside its matching model artifact."""
    reference = create_reference(
        pipeline, development_frame, model_path=model_path, development_path=development_path,
    )
    reference_path = Path(reference_path)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return reference


def _validate_reference(pipeline, reference):
    """I check a saved SHAP reference has the right version, column names and finite means."""
    model = _check_model(pipeline)
    names = pipeline.named_steps["preprocessing"].get_feature_names_out().tolist()
    try:
        means = np.asarray(reference["transformed_mean"], dtype=float)
        valid = (
            reference["schema_version"] == 1
            and reference["method"] == METHOD
            and reference["output_units"] == "log_odds_default_within_24m"
            and reference["background_scope"] == "development_split_only"
            and reference["test_set_used"] is False
            and isinstance(reference["background_rows"], int)
            and reference["background_rows"] > 0
            and reference["feature_names"] == names
            and reference["pipeline_fingerprint"] == _fingerprint(pipeline)
            and means.shape == (len(names),)
            and model.coef_.shape == (1, len(names))
            and np.isfinite(means).all()
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The saved SHAP reference is invalid. Rebuild it for this model.") from exc
    if not valid:
        raise ValueError("The saved SHAP reference does not match this fitted model. Rebuild it.")
    return means


def load_reference(pipeline, reference_path=REFERENCE_PATH, model_path=MODEL_PATH):
    """I load and validate a reference without reading development or test CSVs."""
    try:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("The saved SHAP reference is invalid. Rebuild it for this model.") from exc
    _validate_reference(pipeline, reference)
    expected_hash = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if reference.get("model_sha256") != expected_hash:
        raise ValueError("The saved SHAP reference and model artifact do not match. Rebuild the reference.")
    return reference


@lru_cache(maxsize=4)
def _linear_explainer(coefficients, intercept, means):
    # One mean row preserves the exact full-background expectation for a linear
    # model. It is a summary, not a claim that the mean is a real applicant.
    """This gives me a SHAP explainer for the logistic model, using the development means as its single background
    row."""
    masker = shap.maskers.Independent(np.asarray(means, dtype=float)[None, :])
    return shap.LinearExplainer((np.asarray(coefficients), intercept), masker)


def explain_application(pipeline, frame, reference):
    """This gives me genuine SHAP values for one application's class-1 log-odds.

    Independent transformed-feature masking does not preserve relationships
    between ratios and their source inputs, or among one-hot categories. These
    are model attributions, not causal effects or valid financial interventions.
    """
    means = _validate_reference(pipeline, reference)
    if len(frame) != 1:
        raise ValueError("A live SHAP explanation needs exactly one application.")
    selected = select_model_inputs(frame)
    preprocessor = pipeline.named_steps["preprocessing"]
    transformed = preprocessor.transform(selected)
    model = pipeline.named_steps["model"]
    explainer = _linear_explainer(tuple(model.coef_[0]), float(model.intercept_[0]), tuple(means))
    explanation = explainer(transformed)
    values = pd.DataFrame({
        "feature": reference["feature_names"],
        "transformed_value": transformed[0],
        "background_mean": means,
        "shap_value": explanation.values[0],
    }, columns=SHAP_COLUMNS)
    base_value = float(np.asarray(explanation.base_values).reshape(-1)[0])
    log_odds = float(base_value + values["shap_value"].sum())
    actual_log_odds = float(pipeline.decision_function(selected)[0])
    probability = float(pipeline.predict_proba(selected)[0, 1])
    if (not np.isclose(log_odds, actual_log_odds, rtol=0, atol=1e-10)
            or not np.isclose(expit(log_odds), probability, rtol=0, atol=1e-12)):
        raise ValueError("The SHAP explanation could not reproduce the saved model's score.")
    return {
        "base_value": base_value,
        "log_odds": log_odds,
        "probability": probability,
        "values": values,
        "background_rows": reference["background_rows"],
    }


def main():
    """When I run this file from the terminal, I rebuild the SHAP reference from the development data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--reference-path", type=Path)
    args = parser.parse_args()
    # I reject the reserved file before reading any of its rows.
    if (args.train_file.name.lower() == "test.csv"
            or args.train_file.resolve() == (PROCESSED_DIR / "test.csv").resolve()):
        raise ValueError("The reserved final test split cannot provide the SHAP background.")
    pipeline = joblib.load(args.model_path)
    data = pd.read_csv(args.train_file)
    reference_path = args.reference_path or args.model_path.with_name(args.model_path.stem + "_shap_reference.json")
    reference = write_reference(
        pipeline, data, reference_path, model_path=args.model_path, development_path=args.train_file,
    )
    print(f"Saved SHAP reference for {reference['background_rows']:,} development applications: {reference_path}")
    print("No model was refitted. The reserved test split was not read.")


if __name__ == "__main__":
    main()
