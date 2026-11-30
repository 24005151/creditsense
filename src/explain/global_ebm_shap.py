"""I summarise exact additive SHAP effects across the saved development background.

For this no-interaction EBM, each transformed-input SHAP value is its native
term value minus its mean across the declared background. I sum related terms
within each row before taking absolute values and averaging, so a group's
opposing effects are not counted twice. This is descriptive fitted-development
evidence, not validation performance or a causal account.
"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from textwrap import fill

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.core.config import ROOT
from src.explain.explain_ebm_shap import REFERENCE_PATH, _check_model, _fingerprint, load_reference
from src.model.final_model import MODEL_PATH, input_names, load_final_model


DIRECTORY = ROOT / "reports" / "22_feedback"
JSON_PATH = DIRECTORY / "global_shap.json"
CSV_PATH = DIRECTORY / "global_shap.csv"
FIGURE_PATH = DIRECTORY / "global_shap.png"
METHOD = "exact_additive_interventional_grouped_mean_absolute_shap"


def global_group_importance(pipeline, background):
    """I calculate per-row grouped effects before mean absolute log-odds magnitude."""
    # Imported here to avoid a module cycle when the application imports these summaries.
    from src.model.assess_final import reason_group

    model = _check_model(pipeline)
    background = np.asarray(background, dtype=float)
    if background.ndim != 2 or background.shape[0] == 0 or background.shape[1] != len(input_names(pipeline)) or not np.isfinite(background).all():
        raise ValueError("Global SHAP needs a non-empty finite transformed background in model input order.")
    terms = np.asarray(model.eval_terms(background), dtype=float)
    baseline = float(np.mean(model.decision_function(background)))
    values = terms - terms.mean(axis=0)
    if not np.allclose(baseline + values.sum(axis=1), model.decision_function(background), rtol=0, atol=1e-9):
        raise ValueError("Global SHAP values did not reproduce the model scores.")
    frame = pd.DataFrame(values, columns=input_names(pipeline))
    grouped = frame.T.groupby(frame.columns.map(reason_group), sort=False).sum().T
    return pd.DataFrame({"reason": grouped.columns, "mean_absolute_shap": grouped.abs().mean().to_numpy()}).sort_values(
        "mean_absolute_shap", ascending=False, kind="stable").reset_index(drop=True)


def global_shap_figure(table):
    """I draw each reason group's average effect size across the development applications, largest at the top."""
    if table.empty or not np.isfinite(table["mean_absolute_shap"]).all() or (table["mean_absolute_shap"] < 0).any():
        raise ValueError("Global SHAP magnitudes must be finite and non-negative.")
    figure = Figure(figsize=(10, 7.5), layout="constrained")
    axis = figure.subplots()
    ordered = table.iloc[::-1]
    axis.barh([fill(str(reason), 31) for reason in ordered["reason"]], ordered["mean_absolute_shap"], color="#247e79")
    axis.set_xlabel("Mean absolute grouped SHAP contribution (log-odds)")
    # I keep the method note (related inputs summed per application, then absolute values averaged) in the saved
    # metadata and the report rather than on the chart.
    figure.suptitle("Global SHAP: average effect of each reason across 4,800 development applications", fontsize=12)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", color="#e5e8eb", linewidth=.6)
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0, labelsize=9)
    return figure


def write_global_evidence(pipeline=None, reference_path=REFERENCE_PATH, model_path=MODEL_PATH,
                          json_path=JSON_PATH, csv_path=CSV_PATH, figure_path=FIGURE_PATH):
    """I create a global chart and its checked numeric table without opening any applicant CSV."""
    pipeline = load_final_model() if pipeline is None else pipeline
    background, reference = load_reference(pipeline, reference_path, model_path)
    table = global_group_importance(pipeline, background)
    for path in [json_path, csv_path, figure_path]:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(csv_path, index=False, float_format="%.15g")
    figure = global_shap_figure(table)
    figure.savefig(figure_path, dpi=160, facecolor="white")
    metadata = {
        "schema_version": 1, "method": METHOD, "output_units": "mean_absolute_log_odds",
        "model_sha256": sha256(Path(model_path).read_bytes()).hexdigest(),
        "pipeline_fingerprint": _fingerprint(pipeline),
        "reference_sha256": sha256(Path(reference_path).read_bytes()).hexdigest(),
        "csv_sha256": sha256(Path(csv_path).read_bytes()).hexdigest(),
        "figure_sha256": sha256(Path(figure_path).read_bytes()).hexdigest(),
        "background_rows": reference["background_rows"], "transformed_inputs": len(input_names(pipeline)),
        "background_scope": "development_split_only", "test_set_used": False,
        "baseline": reference["mean_fitted_log_odds"],
        "ranking": table.to_dict("records"),
        "calculation": "Mean of absolute per-application grouped SHAP sums; transformed term values minus their full-background means.",
        "limitations": "Fitted-development description, not held-out performance. Magnitude does not show direction. Independent transformed-input attribution does not preserve all dependencies and is not causal.",
    }
    Path(json_path).write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return metadata


def load_global_evidence(pipeline=None, json_path=JSON_PATH, csv_path=CSV_PATH, figure_path=FIGURE_PATH,
                         model_path=MODEL_PATH, reference_path=REFERENCE_PATH):
    """I fail rather than display a chart made for a different model or changed evidence file."""
    pipeline = load_final_model() if pipeline is None else pipeline
    _check_model(pipeline)
    try:
        _, reference = load_reference(pipeline, reference_path, model_path)
        metadata = json.loads(Path(json_path).read_text(encoding="utf-8"))
        with Path(csv_path).open(encoding="utf-8", newline="") as source:
            table = pd.DataFrame(list(csv.DictReader(source)))
        table["mean_absolute_shap"] = pd.to_numeric(table["mean_absolute_shap"], errors="raise")
        valid = (
            metadata["schema_version"] == 1 and metadata["method"] == METHOD
            and metadata["output_units"] == "mean_absolute_log_odds"
            and metadata["model_sha256"] == sha256(Path(model_path).read_bytes()).hexdigest()
            and metadata["pipeline_fingerprint"] == _fingerprint(pipeline)
            and metadata["reference_sha256"] == sha256(Path(reference_path).read_bytes()).hexdigest()
            and metadata["csv_sha256"] == sha256(Path(csv_path).read_bytes()).hexdigest()
            and metadata["figure_sha256"] == sha256(Path(figure_path).read_bytes()).hexdigest()
            and metadata["background_scope"] == "development_split_only" and metadata["test_set_used"] is False
            and type(metadata["background_rows"]) is int and metadata["background_rows"] > 0
            and metadata["background_rows"] == reference["background_rows"]
            and np.isfinite(metadata["baseline"])
            and np.isclose(metadata["baseline"], reference["mean_fitted_log_odds"], rtol=0, atol=1e-12)
            and metadata["transformed_inputs"] == len(input_names(pipeline))
            and table.columns.tolist() == ["reason", "mean_absolute_shap"] and len(table) > 0
            and table["reason"].is_unique and np.isfinite(table["mean_absolute_shap"]).all()
            and (table["mean_absolute_shap"] >= 0).all()
        )
        ranking = pd.DataFrame(metadata["ranking"])
        valid = valid and ranking["reason"].tolist() == table["reason"].tolist() and np.allclose(
            ranking["mean_absolute_shap"], table["mean_absolute_shap"], rtol=0, atol=1e-12)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("The saved global SHAP evidence is invalid or does not match the selected model.") from exc
    if not valid:
        raise ValueError("The saved global SHAP evidence is invalid or does not match the selected model.")
    return metadata


def main():
    """I save the global SHAP chart, table and metadata without opening applicant data or fitting a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    metadata = write_global_evidence()
    print(f"Saved global SHAP chart, table and metadata for {metadata['background_rows']:,} development applications.")
    print("No applicant CSV was opened. No predictor was fitted. Reserved results were not evaluated again.")


if __name__ == "__main__":
    main()
