"""I explain the selected EBM with SHAP on its transformed inputs.

The reference contains every transformed development row, not a single mean
row or a subsample. Independent masking defines an interventional attribution
on the 48 transformed inputs. It does not preserve dependencies between
one-hot columns, ratios and their source values, and is not a causal account.
Live explanation loads the saved reference; it never reads applicant CSVs or
fits either preprocessing or a predictor.
"""

import argparse
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
import shap

from src.core.config import MODELS_DIR, PROCESSED_DIR
from src.core.preprocessing import select_model_inputs
from src.model.final_model import MODEL_PATH, input_names, load_final_model


REFERENCE_PATH = MODELS_DIR / "ebm_final_shap_reference.npz"
METHOD = "shap_additive_interventional_transformed_inputs"
REFERENCE_DESCRIPTION = (
    "All 4,800 transformed development applications, equally weighted; independent "
    "masking of transformed inputs. The baseline is their mean fitted log-odds, "
    "not a prediction for an average applicant. Correlated ratios and category "
    "indicators are explained as separate model inputs, not causal interventions."
)


def _fingerprint(pipeline):
    """I fingerprint the fitted pipeline, so a SHAP reference only works with the model it was built for."""
    return joblib.hash(pipeline, hash_name="sha1")


def _check_model(pipeline):
    """I require a binary EBM with exactly one term per transformed input."""
    from interpret.glassbox import ExplainableBoostingClassifier

    model = pipeline.named_steps["model"]
    names = input_names(pipeline)
    if (not isinstance(model, ExplainableBoostingClassifier)
            or model.classes_.tolist() != [0, 1]
            or model.interactions != 0
            or len(model.term_features_) != len(names)
            or any(tuple(term) != (i,) for i, term in enumerate(model.term_features_))):
        raise ValueError("Selected-model SHAP needs a binary additive EBM without interactions.")
    return model


def _reject_reserved(path):
    """I refuse the reserved test file, by name or by path, before it can become the SHAP background."""
    path = Path(path)
    if path.name.lower() == "test.csv" or path.resolve() == (PROCESSED_DIR / "test.csv").resolve():
        raise ValueError("The reserved final test split cannot provide the SHAP background.")


def _array_hash(array):
    """I hash an array's exact values, so any change to the saved background is detected."""
    return sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def write_reference(pipeline, development_frame, reference_path=REFERENCE_PATH,
                    *, model_path=MODEL_PATH, development_path=None):
    """I save the full transformed development background without refitting."""
    model = _check_model(pipeline)
    if development_path is not None:
        _reject_reserved(development_path)
    if development_frame.empty:
        raise ValueError("The SHAP background needs development applications.")
    model_path = Path(model_path)
    if _fingerprint(joblib.load(model_path)) != _fingerprint(pipeline):
        raise ValueError("The SHAP pipeline does not match the saved model artifact.")
    background = np.asarray(pipeline.named_steps["preprocessing"].transform(
        select_model_inputs(development_frame)), dtype=np.float64)
    if not np.isfinite(background).all():
        raise ValueError("The transformed SHAP background must contain finite values.")
    native_mean = np.asarray(model.eval_terms(background)).mean(axis=0)
    metadata = {
        "schema_version": 1,
        "method": METHOD,
        "output_units": "log_odds_default_within_24m",
        "model_file": model_path.name,
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "pipeline_fingerprint": _fingerprint(pipeline),
        "background_file": Path(development_path).name if development_path is not None else None,
        "background_file_sha256": (sha256(Path(development_path).read_bytes()).hexdigest()
                                   if development_path is not None else None),
        "background_rows": len(background),
        "background_scope": "development_split_only",
        "background_sha256": _array_hash(background),
        "masker_max_samples": len(background),
        "test_set_used": False,
        "feature_names": input_names(pipeline),
        "mean_fitted_log_odds": float(np.mean(model.decision_function(background))),
        "native_intercept": float(np.asarray(model.intercept_).reshape(-1)[0]),
        "native_mean_terms": native_mean.tolist(),
        "package_versions": {name: version(name) for name in
                             ["shap", "interpret-core", "scikit-learn", "numpy", "joblib"]},
    }
    reference_path = Path(reference_path)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(reference_path, background=background,
                        metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    return metadata


def build_reference(train_file=PROCESSED_DIR / "train.csv", reference_path=REFERENCE_PATH,
                    model_path=MODEL_PATH):
    """I reject the reserved path before opening the development CSV."""
    _reject_reserved(train_file)
    pipeline = joblib.load(model_path)
    return write_reference(pipeline, pd.read_csv(train_file), reference_path,
                           model_path=model_path, development_path=train_file)


def load_reference(pipeline, reference_path=REFERENCE_PATH, model_path=MODEL_PATH):
    """I validate the saved numeric background against the model and its metadata."""
    model = _check_model(pipeline)
    try:
        with np.load(reference_path, allow_pickle=False) as saved:
            background = np.asarray(saved["background"], dtype=float)
            metadata = json.loads(str(saved["metadata"].item()))
        names = input_names(pipeline)
        valid = (
            metadata["schema_version"] == 1 and metadata["method"] == METHOD
            and metadata["output_units"] == "log_odds_default_within_24m"
            and metadata["background_scope"] == "development_split_only"
            and metadata["test_set_used"] is False
            and metadata["feature_names"] == names
            and metadata["pipeline_fingerprint"] == _fingerprint(pipeline)
            and metadata["model_sha256"] == sha256(Path(model_path).read_bytes()).hexdigest()
            and isinstance(metadata["background_rows"], int) and metadata["background_rows"] > 0
            and metadata["masker_max_samples"] == metadata["background_rows"]
            and background.shape == (metadata["background_rows"], len(names))
            and np.isfinite(background).all()
            and metadata["background_sha256"] == _array_hash(background)
            and np.isfinite(metadata["mean_fitted_log_odds"])
            and np.asarray(metadata["native_mean_terms"]).shape == (len(names),)
            and np.isfinite(metadata["native_mean_terms"]).all()
        )
        if valid:
            # I also verify the recorded baseline from the actual saved model.
            actual_mean = float(np.mean(model.decision_function(background)))
            valid = np.isclose(actual_mean, metadata["mean_fitted_log_odds"], rtol=0, atol=1e-10)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("The selected-model SHAP reference is invalid; rebuild it for this model.") from exc
    if not valid:
        raise ValueError("The selected-model SHAP reference does not match this model; rebuild it.")
    return background, metadata


@lru_cache(maxsize=2)
def _saved_explainer(reference_path, model_path, reference_hash, model_hash):
    """I initialise SHAP once for a matching pair of saved artifacts."""
    pipeline = joblib.load(model_path)
    background, metadata = load_reference(pipeline, reference_path, model_path)
    # Independent defaults to 100 rows. Explicit max_samples keeps every row.
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(pipeline.named_steps["model"], masker,
                               algorithm="additive", feature_names=metadata["feature_names"])
    if masker.data.shape != background.shape:
        raise ValueError("SHAP unexpectedly reduced the declared development background.")
    return explainer, metadata


def explain_ebm(record_frame, pipeline=None, reference_path=REFERENCE_PATH, model_path=MODEL_PATH):
    """I execute SHAP for one application and check its complete reconstruction."""
    if len(record_frame) != 1:
        raise ValueError("A live SHAP explanation needs exactly one application.")
    pipeline = load_final_model() if pipeline is None else pipeline
    model = _check_model(pipeline)
    reference_path, model_path = Path(reference_path), Path(model_path)
    reference_hash, model_hash = sha256(reference_path.read_bytes()).hexdigest(), sha256(model_path.read_bytes()).hexdigest()
    explainer, metadata = _saved_explainer(str(reference_path), str(model_path), reference_hash, model_hash)
    if metadata["pipeline_fingerprint"] != _fingerprint(pipeline) or metadata["feature_names"] != input_names(pipeline):
        raise ValueError("The selected-model SHAP reference does not match this fitted pipeline.")
    frame = select_model_inputs(record_frame)
    transformed = np.asarray(pipeline.named_steps["preprocessing"].transform(frame), dtype=float)
    explanation = explainer(transformed)
    values = np.asarray(explanation.values[0], dtype=float)
    baseline = float(np.asarray(explanation.base_values).reshape(-1)[0])
    log_odds = float(baseline + values.sum())
    probability = float(pipeline.predict_proba(frame)[0, 1])
    native = np.asarray(model.eval_terms(transformed))[0] - np.asarray(metadata["native_mean_terms"])
    if (not np.isfinite(values).all()
            or not np.isclose(baseline, metadata["mean_fitted_log_odds"], rtol=0, atol=1e-10)
            or not np.isclose(log_odds, float(np.asarray(model.decision_function(transformed)).reshape(-1)[0]), rtol=0, atol=1e-10)
            or not np.isclose(expit(log_odds), probability, rtol=0, atol=1e-10)
            or not np.allclose(values, native, rtol=0, atol=1e-10)):
        raise ValueError("The EBM SHAP explanation could not reproduce the saved model's score.")
    return {
        "baseline": baseline, "values": values, "feature_names": metadata["feature_names"],
        "log_odds": log_odds, "probability": probability, "method": METHOD,
        "background_rows": metadata["background_rows"], "explanation": explanation,
        "reference_description": (
            f"All {metadata['background_rows']:,} transformed development applications, equally weighted; "
            "independent masking of transformed inputs. The baseline is their mean fitted log-odds, "
            "not a prediction for an average applicant. This does not preserve dependencies between "
            "ratios, their source inputs and one-hot categories, and is not a causal explanation."
        ),
    }


def main():
    """I rebuild the SHAP reference from every development row without fitting a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--reference-path", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    metadata = build_reference(args.train_file, args.reference_path, args.model_path)
    print(f"Saved EBM SHAP reference with all {metadata['background_rows']:,} development rows: {args.reference_path}")
    print(f"Output: log-odds; mean fitted development log-odds: {metadata['mean_fitted_log_odds']:+.12f}")
    print("No predictor was fitted. The reserved test split was not read.")


if __name__ == "__main__":
    main()
