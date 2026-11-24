"""I fit a local LIME approximation to the saved model's class-1 probability.

The development reference stores aggregate transformed-feature statistics.
LIME perturbs that space independently, so sampled vectors need not describe
possible applications. Live scoring validates the actual application through
the saved pipeline before explaining it; no applicant CSV is read here.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from src.core.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.core.preprocessing import select_model_inputs


MODEL_PATH = MODELS_DIR / "logistic_baseline.joblib"
REFERENCE_PATH = MODELS_DIR / "logistic_baseline_lime_reference.json"
LIME_COLUMNS = ["feature", "lime_weight", "interpretable_value", "lime_contribution"]
METHOD = "lime_classification_transformed_features"
DEFAULT_SAMPLES = 5000


def _fingerprint(pipeline):
    """This gives me a fingerprint of the fitted pipeline, so a reference cannot be used with a different model."""
    return joblib.hash(pipeline, hash_name="sha1")


def _check_model(pipeline):
    """I stop unless the pipeline ends in the binary logistic model, with class 1 meaning default."""
    model = pipeline.named_steps["model"]
    if (not isinstance(model, LogisticRegression)
            or model.classes_.tolist() != [0, 1] or model.coef_.shape[0] != 1):
        raise ValueError("LIME requires the binary logistic model with class 1 for default.")
    return model


def _categorical_indices(names):
    """This gives me positions of the 0/1 columns, which LIME must sample as categories rather than numbers."""
    return [index for index, name in enumerate(names)
            if name.startswith(("binary__", "categorical__"))]


def _guard_development_path(path):
    """I refuse the reserved test file as a source for the LIME reference."""
    path = Path(path)
    if (path.name.lower() == "test.csv"
            or path.resolve() == (PROCESSED_DIR / "test.csv").resolve()):
        raise ValueError("The reserved final test split cannot provide the LIME reference.")
    return path


def create_reference(pipeline, development_frame, *, model_path, development_path=None):
    """I save full-development moments and frequencies without storing its rows."""
    _check_model(pipeline)
    model_path = Path(model_path)
    if development_path is not None:
        development_path = _guard_development_path(development_path)
    if development_frame.empty:
        raise ValueError("The LIME reference needs development applications.")
    if _fingerprint(joblib.load(model_path)) != _fingerprint(pipeline):
        raise ValueError("The LIME pipeline does not match the saved model artifact.")
    preprocessor = pipeline.named_steps["preprocessing"]
    transformed = preprocessor.transform(select_model_inputs(development_frame))
    if not np.isfinite(transformed).all():
        raise ValueError("The transformed LIME reference must contain finite values.")
    names = preprocessor.get_feature_names_out().tolist()
    scaler = StandardScaler(with_mean=False).fit(transformed)
    categorical = _categorical_indices(names)
    values, frequencies = {}, {}
    for index in categorical:
        unique, counts = np.unique(transformed[:, index], return_counts=True)
        if not np.isin(unique, [0, 1]).all():
            raise ValueError("Encoded LIME categorical features must be binary.")
        values[str(index)] = unique.astype(int).tolist()
        frequencies[str(index)] = (counts / counts.sum()).tolist()
    return {
        "schema_version": 1, "method": METHOD,
        "output_units": "default_probability",
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "pipeline_fingerprint": _fingerprint(pipeline),
        "background_file": development_path.name if development_path is not None else None,
        "background_file_sha256": (
            hashlib.sha256(development_path.read_bytes()).hexdigest()
            if development_path is not None else None
        ),
        "background_rows": len(development_frame),
        "background_scope": "development_split_only", "test_set_used": False,
        "feature_names": names, "categorical_indices": categorical,
        "means": scaler.mean_.tolist(),
        "stds": np.sqrt(scaler.var_).tolist(),
        "variances": scaler.var_.tolist(), "scales": scaler.scale_.tolist(),
        "mins": transformed.min(axis=0).tolist(),
        "maxs": transformed.max(axis=0).tolist(),
        "feature_values": values, "feature_frequencies": frequencies,
        "package_versions": {
            name: version(name) for name in ["lime", "scikit-learn", "numpy", "joblib"]
        },
    }


def write_reference(pipeline, development_frame, reference_path=REFERENCE_PATH,
                    *, model_path=MODEL_PATH, development_path=None):
    """I build the LIME reference from development data and save it as JSON."""
    reference = create_reference(
        pipeline, development_frame, model_path=model_path, development_path=development_path,
    )
    reference_path = Path(reference_path)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(json.dumps(reference, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return reference


def _validate_reference(pipeline, reference):
    """I check a saved LIME reference has the right shape and values for this model."""
    _check_model(pipeline)
    names = pipeline.named_steps["preprocessing"].get_feature_names_out().tolist()
    expected_categorical = _categorical_indices(names)
    try:
        moments = {key: np.asarray(reference[key], dtype=float)
                   for key in ["means", "stds", "mins", "maxs", "variances", "scales"]}
        valid = (
            reference["schema_version"] == 1 and reference["method"] == METHOD
            and reference["output_units"] == "default_probability"
            and reference["background_scope"] == "development_split_only"
            and reference["test_set_used"] is False
            and type(reference["background_rows"]) is int and reference["background_rows"] > 0
            and reference["feature_names"] == names
            and reference["categorical_indices"] == expected_categorical
            and reference["pipeline_fingerprint"] == _fingerprint(pipeline)
            and all(array.shape == (len(names),) and np.isfinite(array).all()
                    for array in moments.values())
            and (moments["stds"] >= 0).all()
            and (moments["variances"] >= 0).all() and (moments["scales"] > 0).all()
            and (moments["mins"] <= moments["maxs"]).all()
        )
        for index in expected_categorical:
            values = np.asarray(reference["feature_values"][str(index)], dtype=float)
            frequencies = np.asarray(reference["feature_frequencies"][str(index)], dtype=float)
            valid = valid and (
                values.ndim == 1 and 1 <= len(values) <= 2
                and len(set(values)) == len(values) and np.isin(values, [0, 1]).all()
                and frequencies.shape == values.shape and np.isfinite(frequencies).all()
                and (frequencies > 0).all() and np.isclose(frequencies.sum(), 1, rtol=0, atol=1e-12)
            )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("The saved LIME reference is invalid. Rebuild it for this model.") from exc
    if not valid:
        raise ValueError("The saved LIME reference does not match this fitted model. Rebuild it.")
    return moments


def load_reference(pipeline, reference_path=REFERENCE_PATH, model_path=MODEL_PATH):
    """I load the saved LIME reference, refusing it if it belongs to a different model file."""
    try:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("The saved LIME reference is invalid. Rebuild it for this model.") from exc
    _validate_reference(pipeline, reference)
    if reference.get("model_sha256") != hashlib.sha256(Path(model_path).read_bytes()).hexdigest():
        raise ValueError("The saved LIME reference and model artifact do not match. Rebuild the reference.")
    return reference


def _make_explainer(reference, seed):
    """I reconstruct LIME's reference from moments rather than applicant rows."""
    means = np.asarray(reference["means"], dtype=float)
    stds = np.asarray(reference["stds"], dtype=float)
    categorical = reference["categorical_indices"]
    statistics = {
        key: reference[key] for key in ["means", "stds", "mins", "maxs"]
    }
    statistics.update({
        key: {int(index): value for index, value in reference[key].items()}
        for key in ["feature_values", "feature_frequencies"]
    })
    # These two synthetic summary rows are not individual applications.
    summary = np.vstack([means - stds, means + stds])
    summary[:, categorical] = 0
    explainer = LimeTabularExplainer(
        summary, mode="classification", feature_names=reference["feature_names"],
        categorical_features=categorical,
        class_names=["No recorded default within 24 months", "Default within 24 months"],
        discretize_continuous=False, feature_selection="none", sample_around_instance=True,
        kernel_width=np.sqrt(len(means)) * 0.75,
        random_state=seed, training_data_stats=statistics,
    )
    # training_data_stats restores categorical frequencies, but LIME 0.2.0.1
    # still fits its continuous scaler on training_data. Restore the exact
    # development moments, including its population variance and row count.
    explainer.scaler.mean_ = means.copy()
    explainer.scaler.var_ = np.asarray(reference["variances"], dtype=float)
    explainer.scaler.scale_ = np.asarray(reference["scales"], dtype=float).copy()
    explainer.scaler.n_samples_seen_ = reference["background_rows"]
    explainer.scaler.mean_[categorical] = 0
    explainer.scaler.scale_[categorical] = 1
    return explainer


def _independent_neighborhood_check(model, instance, reference, explainer, weights, intercept, seed):
    """I check the fitted surrogate on fresh samples from the same sampling scheme."""
    count = 1000
    check_seed = (seed + 1000003) % (2 ** 32)
    rng = np.random.RandomState(check_seed)
    # The numeric perturbations are centred on the actual instance, as in LIME.
    raw = instance + rng.normal(size=(count, len(instance))) * explainer.scaler.scale_
    design = (raw - explainer.scaler.mean_) / explainer.scaler.scale_
    for index in reference["categorical_indices"]:
        raw[:, index] = rng.choice(
            reference["feature_values"][str(index)], size=count,
            p=reference["feature_frequencies"][str(index)],
        )
        design[:, index] = (raw[:, index] == instance[index]).astype(float)
    actual = model.predict_proba(raw)[:, 1]
    predicted = intercept + design @ weights
    row = (instance - explainer.scaler.mean_) / explainer.scaler.scale_
    row[reference["categorical_indices"]] = 1
    distances = np.linalg.norm(design - row, axis=1)
    kernel = explainer.base.kernel_fn(distances)
    return {
        "neighborhood_check_samples": count,
        "neighborhood_check_seed": check_seed,
        "neighborhood_weighted_mae": float(np.average(np.abs(predicted - actual), weights=kernel)),
        "neighborhood_weighted_r2": float(r2_score(actual, predicted, sample_weight=kernel)),
    }


def explain_application(pipeline, frame, reference, *, seed=RANDOM_STATE,
                        num_samples=DEFAULT_SAMPLES, evaluate_neighborhood=False):
    """I explain one valid application; the LIME surrogate is not the risk model."""
    _validate_reference(pipeline, reference)
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("The LIME seed must be an integer between zero and 2**32 - 1.")
    features = len(reference["feature_names"])
    if type(num_samples) is not int or num_samples < features + 2:
        raise ValueError("The LIME neighborhood needs at least two more samples than features.")
    if len(frame) != 1:
        raise ValueError("A live LIME explanation needs exactly one application.")
    selected = select_model_inputs(frame)
    transformed = pipeline.named_steps["preprocessing"].transform(selected)[0]
    model = pipeline.named_steps["model"]
    # A fresh explainer fixes repeated-call behaviour without a shared mutable RNG.
    explainer = _make_explainer(reference, seed)
    explanation = explainer.explain_instance(
        transformed, model.predict_proba, labels=(1,), num_features=features,
        num_samples=num_samples, distance_metric="euclidean",
    )
    weights = np.zeros(features)
    for index, weight in explanation.local_exp[1]:
        weights[index] = weight
    interpretable = (transformed - explainer.scaler.mean_) / explainer.scaler.scale_
    interpretable[reference["categorical_indices"]] = 1
    values = pd.DataFrame({
        "feature": reference["feature_names"], "lime_weight": weights,
        "interpretable_value": interpretable, "lime_contribution": weights * interpretable,
    }, columns=LIME_COLUMNS)
    intercept = float(explanation.intercept[1])
    local_probability = float(np.asarray(explanation.local_pred).reshape(-1)[0])
    true_probability = float(pipeline.predict_proba(selected)[0, 1])
    if (not np.isfinite(values.select_dtypes("number").to_numpy()).all()
            or not np.isclose(intercept + values.lime_contribution.sum(), local_probability,
                              rtol=0, atol=1e-10)):
        raise ValueError("The LIME explanation could not reproduce its local surrogate score.")
    if not np.isclose(true_probability, explanation.predict_proba[1], rtol=0, atol=1e-12):
        raise ValueError("The LIME explanation did not score the saved model's application.")
    result = {
        "values": values, "intercept": intercept,
        "local_probability": local_probability, "true_probability": true_probability,
        "absolute_error": abs(local_probability - true_probability),
        "weighted_training_r2": float(explanation.score),
        "background_rows": reference["background_rows"],
        "settings": {
            "seed": seed, "num_samples": num_samples,
            "kernel_width": float(np.sqrt(features) * 0.75),
            "sample_around_instance": True, "discretize_continuous": False,
            "feature_selection": "none", "distance_metric": "euclidean",
            "ridge_alpha": 1.0, "mode": "classification", "explained_class": 1,
            "output_units": "default_probability",
        },
    }
    if evaluate_neighborhood:
        result.update(_independent_neighborhood_check(
            model, transformed, reference, explainer, weights, intercept, seed,
        ))
    return result


def main():
    """When I run this file from the terminal, I rebuild the LIME reference from the development data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--reference-path", type=Path)
    args = parser.parse_args()
    train_file = _guard_development_path(args.train_file)
    pipeline = joblib.load(args.model_path)
    data = pd.read_csv(train_file)
    reference_path = args.reference_path or args.model_path.with_name(args.model_path.stem + "_lime_reference.json")
    reference = write_reference(
        pipeline, data, reference_path, model_path=args.model_path, development_path=train_file,
    )
    print(f"Saved LIME reference for {reference['background_rows']:,} development applications: {reference_path}")
    print("No risk model was refitted. The reserved test split was not read.")


if __name__ == "__main__":
    main()
