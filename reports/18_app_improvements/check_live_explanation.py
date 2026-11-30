"""I check actual live SHAP execution without reading data or refitting.

From the project root:
    python reports/18_app_improvements/check_live_explanation.py

This exercises the three saved demonstration records. It is a software and
explanation check, not an independent predictive performance evaluation.
"""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit
import shap
from interpret.glassbox import ExplainableBoostingClassifier

from src.model.assess_final import FINAL_EXAMPLES, assess


def check():
    """I execute the live scorer and record the SHAP calls and reconstruction."""
    artifacts = ["models/ebm_final.joblib", "models/ebm_seed_checks.joblib",
                 "models/ebm_final_shap_reference.npz",
                 "reports/14_final_model/final_model_policy.json"]
    before = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in artifacts}
    calls = []
    original_call = shap.explainers.AdditiveExplainer.__call__

    def observed_call(explainer, values, *args, **kwargs):
        calls.append({"implementation": f"{type(explainer).__module__}.{type(explainer).__name__}",
                      "input_shape": list(values.shape),
                      "background_shape": list(explainer.masker.data.shape)})
        return original_call(explainer, values, *args, **kwargs)

    def refuse(*args, **kwargs):
        raise AssertionError("This live check must not read applicant CSVs or fit a predictor.")

    results = []
    with patch.object(shap.explainers.AdditiveExplainer, "__call__", observed_call), \
            patch.object(pd, "read_csv", refuse), \
            patch.object(ExplainableBoostingClassifier, "fit", refuse):
        for name, record in FINAL_EXAMPLES.items():
            result = assess(record)
            explanation = result["shap"]
            total = float(np.sum(explanation["values"]))
            reconstructed = float(explanation["baseline"] + total)
            residual = abs(reconstructed - result["log_odds"])
            assert residual < 1e-10
            assert abs(float(expit(reconstructed)) - result["probability"]) < 1e-10
            assert explanation["background_rows"] == 4800
            results.append({"example": name, "method": explanation["method"],
                            "background_rows": explanation["background_rows"],
                            "native_baseline_log_odds": result["baseline"],
                            "shap_baseline_log_odds": explanation["baseline"],
                            "shap_values_sum_log_odds": total,
                            "reconstructed_log_odds": reconstructed,
                            "model_log_odds": result["log_odds"],
                            "absolute_log_odds_residual": residual,
                            "predicted_probability": result["probability"],
                            "cutoff": result["cutoff"], "model_recommendation": result["model_decision"],
                            "application_status": result["application_status"]})
    assert len(calls) == len(results) == 3
    after = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in artifacts}
    assert before == after
    return {"software_check": "live EBM SHAP execution and exact reconstruction",
            "package_versions": {name: version(name) for name in ["shap", "interpret-core", "scikit-learn"]},
            "actual_shap_library_calls": calls, "examples": results,
            "artifact_sha256_before": before, "artifact_sha256_after": after,
            "artifact_bytes_unchanged": True, "csv_reads_blocked": True,
            "predictor_fitting_blocked": True, "reserved_performance_evaluated": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("live_explanation_check.json"))
    args = parser.parse_args()
    result = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Actual SHAP AdditiveExplainer calls: {len(result['actual_shap_library_calls'])}")
    print("Background: all 4,800 transformed development rows; 48 inputs; no subsampling")
    print("Output scale: log-odds of default within 24 months")
    for item in result["examples"]:
        print(f"\n{item['example']}: {item['predicted_probability']:.4%}; {item['application_status']}")
        print(f"  SHAP baseline {item['shap_baseline_log_odds']:+.12f} + contributions "
              f"{item['shap_values_sum_log_odds']:+.12f} = {item['reconstructed_log_odds']:+.12f}")
        print(f"  Model score {item['model_log_odds']:+.12f}; absolute residual "
              f"{item['absolute_log_odds_residual']:.3e}")
    print("\nSaved models, policy and SHAP reference unchanged: yes")
    print("Applicant CSV reads and predictor fitting were blocked during this check.")
    print("No reserved predictive evaluation was performed.")
    print(f"Saved check: {args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output}")


if __name__ == "__main__":
    main()
