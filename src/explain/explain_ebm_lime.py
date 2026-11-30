"""I compare a local LIME approximation with the selected EBM on the 20 original inputs.

LIME independently samples numeric and categorical inputs from development
summary statistics. Before scoring, I project those samples to valid applications:
counts are whole and non-negative, loan terms are supported, income and loan
amount are positive, and structural zeros are respected. Derived ratios and
one-hot columns are then recalculated by the unchanged saved pipeline. This
avoids impossible encoded vectors, but does not preserve all real dependencies
or make the sampled neighbourhood representative or causal.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from src.core.config import MODELS_DIR, PROCESSED_DIR, RANDOM_STATE
from src.core.preprocessing import BINARY_COLUMNS, CATEGORIES, INPUT_COLUMNS, LOAN_TERMS, NUMERIC_COLUMNS, select_model_inputs
from src.explain.explain_ebm_shap import _check_model, _fingerprint, _reject_reserved
from src.model.final_model import MODEL_PATH, load_final_model
from src.model.predict_applicant import WHOLE_NUMBER_COLUMNS


REFERENCE_PATH = MODELS_DIR / "ebm_final_lime_reference.json"
METHOD = "lime_selected_ebm_original_inputs_projected_neighbourhood"
COLUMNS = ["input", "value_used", "contribution"]
DEFAULT_SAMPLES = 5000
CATEGORY_LEVELS = {**{name: ["No", "Yes"] for name in BINARY_COLUMNS}, **CATEGORIES}
CATEGORICAL_INDICES = [index for index, name in enumerate(INPUT_COLUMNS)
                       if name in CATEGORY_LEVELS or name == "loan_term_months"]
REFERENCE_DESCRIPTION = (
    "Moments and category frequencies from all 4,800 development applications; "
    "independently sampled original inputs projected to valid counts, supported "
    "loan terms, positive income and loan amount, and structural zeros. The saved "
    "pipeline recalculates ratios and encoding. Dependencies between other inputs "
    "are not preserved. LIME is a sampled local approximation, not a causal explanation."
)


def encode_records(frame, pipeline):
    """I encode original categories, using the saved pipeline's actual blank-fill values."""
    selected = select_model_inputs(frame)
    prepared = pipeline.named_steps["preprocessing"].named_steps["features"].transform(selected)
    # This validates categories, numeric values and structural zeros without fitting.
    pipeline.named_steps["preprocessing"].transform(selected)
    encoded = selected.copy()
    for name in NUMERIC_COLUMNS:
        encoded[name] = pd.to_numeric(encoded[name], errors="raise").astype(float)
    for name in WHOLE_NUMBER_COLUMNS:
        if not np.equal(encoded[name], np.rint(encoded[name])).all():
            raise ValueError(f"LIME requires whole-number {name} values.")
    encoded["savings_balance_gbp"] = prepared["savings_balance_gbp"]
    numeric = pipeline.named_steps["preprocessing"].named_steps["columns"].named_transformers_["numeric"]
    address_median = numeric.named_steps["imputer"].statistics_[list(numeric.feature_names_in_).index("years_at_current_address")]
    encoded["years_at_current_address"] = encoded["years_at_current_address"].fillna(address_median)
    for name, levels in CATEGORY_LEVELS.items():
        encoded[name] = encoded[name].map({value: index for index, value in enumerate(levels)})
    values = encoded.loc[:, INPUT_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("The original-input LIME reference must contain finite values.")
    return values


def decode_samples(samples):
    """I deterministically project independently sampled vectors to valid original inputs."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[1] != len(INPUT_COLUMNS) or not np.isfinite(samples).all():
        raise ValueError("LIME samples must be a finite table with the 20 original inputs.")
    frame = pd.DataFrame(samples.copy(), columns=INPUT_COLUMNS)
    for name in NUMERIC_COLUMNS:
        frame[name] = np.maximum(frame[name], 0)
    for name in WHOLE_NUMBER_COLUMNS:
        frame[name] = np.rint(frame[name])
    for name in ["annual_income_gbp", "loan_amount_gbp"]:
        frame[name] = np.maximum(frame[name], .01)
    terms = np.asarray(LOAN_TERMS)
    frame["loan_term_months"] = terms[np.abs(frame["loan_term_months"].to_numpy()[:, None] - terms).argmin(axis=1)]
    for name, levels in CATEGORY_LEVELS.items():
        codes = np.clip(np.rint(frame[name].to_numpy()), 0, len(levels) - 1).astype(int)
        frame[name] = np.asarray(levels, dtype=object)[codes]
    frame.loc[frame["has_savings_account"].eq("No"), "savings_balance_gbp"] = 0
    frame.loc[frame["employment_status"].eq("Unemployed"), "months_in_current_job"] = 0
    return frame.loc[:, INPUT_COLUMNS]


def create_reference(pipeline, development_frame, *, model_path=MODEL_PATH, development_path=None):
    """I save full-development moments and frequencies, with no predictor refit or row data."""
    _check_model(pipeline)
    if development_path is not None:
        _reject_reserved(development_path)
    if development_frame.empty:
        raise ValueError("The selected EBM LIME reference needs development applications.")
    model_path = Path(model_path)
    if _fingerprint(joblib.load(model_path)) != _fingerprint(pipeline):
        raise ValueError("The selected EBM LIME pipeline does not match the model artifact.")
    values = encode_records(development_frame, pipeline)
    scaler = StandardScaler(with_mean=False).fit(values)
    category_values, frequencies = {}, {}
    for index in CATEGORICAL_INDICES:
        unique, counts = np.unique(values[:, index], return_counts=True)
        category_values[str(index)] = unique.tolist()
        frequencies[str(index)] = (counts / counts.sum()).tolist()
    return {
        "schema_version": 1, "method": METHOD, "output_units": "default_probability",
        "feature_names": INPUT_COLUMNS, "categorical_indices": CATEGORICAL_INDICES,
        "category_levels": CATEGORY_LEVELS, "loan_terms": list(LOAN_TERMS),
        "pipeline_fingerprint": _fingerprint(pipeline), "model_file": model_path.name,
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "background_rows": len(values), "background_scope": "development_split_only", "test_set_used": False,
        "background_file": Path(development_path).name if development_path is not None else None,
        "background_file_sha256": sha256(Path(development_path).read_bytes()).hexdigest() if development_path is not None else None,
        "means": scaler.mean_.tolist(), "stds": np.sqrt(scaler.var_).tolist(),
        "variances": scaler.var_.tolist(), "scales": scaler.scale_.tolist(),
        "mins": values.min(axis=0).tolist(), "maxs": values.max(axis=0).tolist(),
        "feature_values": category_values, "feature_frequencies": frequencies,
        "projection": "nonnegative_and_whole_counts_positive_income_and_loan_supported_terms_structural_zeros",
    }


def write_reference(pipeline, development_frame, reference_path=REFERENCE_PATH, *, model_path=MODEL_PATH, development_path=None):
    """I build the LIME summary reference from development rows and save it, so the app never reads applicant data."""
    reference = create_reference(pipeline, development_frame, model_path=model_path, development_path=development_path)
    path = Path(reference_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return reference


def load_reference(pipeline, reference_path=REFERENCE_PATH, model_path=MODEL_PATH):
    """I reject references made for another pipeline, model, feature list or category mapping."""
    _check_model(pipeline)
    try:
        reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
        moments = {key: np.asarray(reference[key], dtype=float) for key in ["means", "stds", "variances", "scales", "mins", "maxs"]}
        valid = (
            reference["schema_version"] == 1 and reference["method"] == METHOD
            and reference["output_units"] == "default_probability"
            and reference["feature_names"] == INPUT_COLUMNS and reference["categorical_indices"] == CATEGORICAL_INDICES
            and reference["category_levels"] == CATEGORY_LEVELS and reference["loan_terms"] == list(LOAN_TERMS)
            and reference["pipeline_fingerprint"] == _fingerprint(pipeline)
            and reference["model_sha256"] == sha256(Path(model_path).read_bytes()).hexdigest()
            and reference["background_scope"] == "development_split_only" and reference["test_set_used"] is False
            and type(reference["background_rows"]) is int and reference["background_rows"] > 0
            and all(array.shape == (20,) and np.isfinite(array).all() for array in moments.values())
            and (moments["stds"] >= 0).all() and (moments["variances"] >= 0).all()
            and (moments["scales"] > 0).all() and (moments["mins"] <= moments["maxs"]).all()
        )
        for index in CATEGORICAL_INDICES:
            values = np.asarray(reference["feature_values"][str(index)], dtype=float)
            frequencies = np.asarray(reference["feature_frequencies"][str(index)], dtype=float)
            name = INPUT_COLUMNS[index]
            allowed = list(LOAN_TERMS) if name == "loan_term_months" else range(len(CATEGORY_LEVELS[name]))
            valid = valid and (values.ndim == 1 and len(values) > 0 and len(set(values)) == len(values)
                               and np.isin(values, list(allowed)).all() and frequencies.shape == values.shape
                               and np.isfinite(frequencies).all() and (frequencies > 0).all()
                               and np.isclose(frequencies.sum(), 1, rtol=0, atol=1e-12))
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("The selected EBM LIME reference is invalid or does not match the saved model.") from exc
    if not valid:
        raise ValueError("The selected EBM LIME reference is invalid or does not match the saved model.")
    return reference


def _make_explainer(reference, seed):
    """I restore the complete development statistics without loading application CSVs."""
    means, stds = np.asarray(reference["means"]), np.asarray(reference["stds"])
    stats = {key: reference[key] for key in ["means", "stds", "mins", "maxs"]}
    stats.update({key: {int(index): value for index, value in reference[key].items()}
                  for key in ["feature_values", "feature_frequencies"]})
    summary = np.vstack([means - stds, means + stds])
    summary[:, CATEGORICAL_INDICES] = 0
    explainer = LimeTabularExplainer(
        summary, mode="classification", feature_names=INPUT_COLUMNS,
        categorical_features=CATEGORICAL_INDICES,
        class_names=["No recorded default within 24 months", "Default within 24 months"],
        discretize_continuous=False, feature_selection="none", sample_around_instance=True,
        kernel_width=np.sqrt(20) * .75, random_state=seed, training_data_stats=stats,
    )
    explainer.scaler.mean_ = means.copy()
    explainer.scaler.var_ = np.asarray(reference["variances"], dtype=float)
    explainer.scaler.scale_ = np.asarray(reference["scales"], dtype=float).copy()
    explainer.scaler.n_samples_seen_ = reference["background_rows"]
    explainer.scaler.mean_[CATEGORICAL_INDICES] = 0
    explainer.scaler.scale_[CATEGORICAL_INDICES] = 1
    return explainer


def explain_ebm_lime(record_frame, pipeline=None, reference_path=REFERENCE_PATH, model_path=MODEL_PATH,
                     *, seed=RANDOM_STATE, num_samples=DEFAULT_SAMPLES, evaluate_neighbourhood=True):
    """I fit a repeatable local surrogate; its probability estimate is kept separate from the EBM's."""
    if len(record_frame) != 1:
        raise ValueError("A live EBM LIME explanation needs exactly one application.")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("The LIME seed must be an integer between zero and 2**32 - 1.")
    if type(num_samples) is not int or num_samples < 22:
        raise ValueError("The LIME neighbourhood needs at least 22 samples.")
    pipeline = load_final_model() if pipeline is None else pipeline
    reference = load_reference(pipeline, reference_path, model_path)
    instance = encode_records(record_frame, pipeline)[0]
    explainer = _make_explainer(reference, seed)

    def predict_samples(samples):
        """I decode LIME's sampled values into application records and score them with the saved pipeline."""
        return pipeline.predict_proba(decode_samples(samples))

    explanation = explainer.explain_instance(
        instance, predict_samples, labels=(1,), num_features=20, num_samples=num_samples,
        distance_metric="euclidean",
    )
    weights = np.zeros(20)
    for index, weight in explanation.local_exp[1]:
        weights[index] = weight
    interpretable = (instance - explainer.scaler.mean_) / explainer.scaler.scale_
    interpretable[CATEGORICAL_INDICES] = 1
    contributions = weights * interpretable
    intercept = float(explanation.intercept[1])
    local_probability = float(np.asarray(explanation.local_pred).reshape(-1)[0])
    true_probability = float(pipeline.predict_proba(select_model_inputs(record_frame))[0, 1])
    if (not np.isfinite([intercept, local_probability, true_probability, explanation.score, *weights, *contributions]).all()
            or not np.isclose(intercept + contributions.sum(), local_probability, rtol=0, atol=1e-10)
            or not np.isclose(explanation.predict_proba[1], true_probability, rtol=0, atol=1e-12)):
        raise ValueError("The EBM LIME approximation could not reproduce its own local surrogate estimate.")
    values_used = decode_samples(instance.reshape(1, -1)).iloc[0]
    table = pd.DataFrame({"input": INPUT_COLUMNS, "value_used": [values_used[name] for name in INPUT_COLUMNS],
                          "contribution": contributions}, columns=COLUMNS)
    result = {
        "values": table, "intercept": intercept, "local_probability": local_probability,
        "true_probability": true_probability, "absolute_error": abs(local_probability - true_probability),
        "weighted_training_r2": float(explanation.score), "background_rows": reference["background_rows"],
        "method": METHOD, "reference_description": REFERENCE_DESCRIPTION.replace("4,800", f"{reference['background_rows']:,}"),
        "settings": {"seed": seed, "num_samples": num_samples, "kernel_width": float(np.sqrt(20) * .75),
                     "sample_around_instance": True, "discretize_continuous": False, "feature_selection": "none",
                     "ridge_alpha": 1.0, "output_units": "default_probability", "explained_class": 1,
                     "original_inputs": 20, "projection": reference["projection"]},
    }
    if evaluate_neighbourhood:
        count, check_seed = 1000, (seed + 1000003) % (2 ** 32)
        rng = np.random.RandomState(check_seed)
        raw = instance + rng.normal(size=(count, 20)) * explainer.scaler.scale_
        design = (raw - explainer.scaler.mean_) / explainer.scaler.scale_
        for index in CATEGORICAL_INDICES:
            raw[:, index] = rng.choice(reference["feature_values"][str(index)], size=count,
                                       p=reference["feature_frequencies"][str(index)])
            design[:, index] = (raw[:, index] == instance[index]).astype(float)
        actual = predict_samples(raw)[:, 1]
        predicted = intercept + design @ weights
        distances = np.linalg.norm(design - interpretable, axis=1)
        kernel = explainer.base.kernel_fn(distances)
        result.update(neighbourhood_check_samples=count, neighbourhood_check_seed=check_seed,
                      neighbourhood_weighted_r2=float(r2_score(actual, predicted, sample_weight=kernel)),
                      neighbourhood_weighted_mae=float(np.average(np.abs(predicted - actual), weights=kernel)))
    return result


def main():
    """I rebuild the saved LIME reference from the development split, refusing the reserved test file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=PROCESSED_DIR / "train.csv")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--reference-path", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    _reject_reserved(args.train_file)
    reference = write_reference(joblib.load(args.model_path), pd.read_csv(args.train_file),
                                args.reference_path, model_path=args.model_path, development_path=args.train_file)
    print(f"Saved original-input EBM LIME reference: {reference['background_rows']:,} development rows, 20 inputs.")
    print("The saved EBM was not fitted and the reserved test split was not read.")


if __name__ == "__main__":
    main()
