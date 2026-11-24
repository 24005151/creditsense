"""I document the live SHAP calculation using the two fictional app examples."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.core.config import ROOT
from src.explain.explain_shap import load_reference
from src.model.predict_applicant import FICTIONAL_APPLICANTS, assess_applicant, load_pipeline


def review_shap(output_dir):
    """I explain each fictional example with SHAP and save the worked report and tables."""
    pipeline = load_pipeline()
    reference = load_reference(pipeline)
    results = {
        name: assess_applicant(record, pipeline=pipeline, shap_reference=reference)
        for name, record in FICTIONAL_APPLICANTS.items()
    }
    flagged = results["Flagged example"]
    lines = [
        "# SHAP explanations in the local app", "", "Updated 19 November 2026.", "",
        "My informal feedback required LIME or SHAP in the live app. I chose SHAP because "
        "its LinearExplainer supports the saved logistic regression model. I kept the "
        "existing exact coefficient calculation alongside it. Neither explanation changes "
        "the fitted model or its predictions.", "",
        "## Reference and method", "",
        f"The reference contains the means of all {len(reference['feature_names'])} transformed "
        f"columns across the {reference['background_rows']:,} development applications. It stores "
        "aggregate means and feature names, not individual applicants. The saved reference "
        "records the development-file hash, model hash, fitted-pipeline fingerprint and package "
        "versions. The SHAP calculation uses saved artifacts without refitting the credit predictor "
        "or reading applicant CSVs. The retained offline LIME comparison fits a local explanatory surrogate. "
        "The reserved test set was not used for the reference.", "",
        "I use `shap.LinearExplainer` with an independent masker containing the transformed mean "
        "vector. For a linear model, this gives the same reference expectation as the full "
        "development background. Each value is the coefficient multiplied by the difference "
        "between the application's transformed feature and its reference mean. "
        "[Official LinearExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html)", "",
        "## Two calculations of the same score", "",
        "The exact coefficient view adds the intercept and each coefficient × transformed value. "
        "SHAP adds a reference log-odds score and each reference-centred SHAP value. The starting "
        "points differ; the resulting application score is the same.", "",
        "| Fictional example | Model intercept | Raw coefficient-term sum | SHAP reference | SHAP sum | Total log-odds | Default risk |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, result in results.items():
        explanation = result["shap"]
        lines.append(
            f"| {name} | {result['intercept']:+.8f} | {result['contributions']['contribution'].sum():+.8f} | "
            f"{explanation['base_value']:+.8f} | {explanation['values']['shap_value'].sum():+.8f} | "
            f"{result['log_odds']:+.8f} | {result['probability']:.6%} |"
        )
    lines += [
        "", "These values are in log-odds, not percentage-point changes in probability. "
        "The logistic function converts the final sum to the displayed risk. The reference "
        "is expected log-odds; converting it to a probability does not generally give the "
        "average predicted probability across the development records.", "",
        "## Reasons in the flagged fictional example", "",
        "I sum related transformed terms into 19 reason groups, including repayment history "
        "and debt or expenses with their income ratios. The live chart shows the ten largest "
        "absolute grouped effects. The full table retains all 47 SHAP values. The applicant "
        "notice uses the three largest positive groups for the same scored application.", "",
        "| Positive reason group | Grouped SHAP value (log-odds) |", "| --- | ---: |",
    ]
    for row in flagged["shap"]["reasons"].loc[lambda frame: frame.shap_value > 1e-12].head(3).itertuples(index=False):
        lines.append(f"| {row.reason} | {row.shap_value:+.8f} |")
    lines += [
        "", "The SHAP ranking can differ from the older coefficient-term ranking because its "
        "reference is different. For example, the current-account contribution is measured "
        "against its average encoded value rather than the all-zero category reference. "
        "I do not label raw coefficient terms as SHAP values.", "",
        "## Limitations", "",
        "The independent-feature assumption does not preserve correlations between income, "
        "debt, expenses and their ratios, or the relationships among one-hot categories. "
        "The average transformed reference is a mathematical summary, not necessarily a "
        "possible individual application. The groups are sums of transformed-feature SHAP "
        "values; they are not a separate calculation of Shapley values for the original "
        "20 raw inputs. These attributions describe the model and do not establish causal "
        "effects, a guaranteed benefit from changing one field, fairness or regulatory compliance.", "",
        "SHAP explains the score. The cutoff determines whether it is flagged. I keep the "
        "[false-flag policy comparison](../06_false_flags/false_flag_review.md) separate, including the additional "
        "missed defaults and group error trade-offs under the higher provisional cutoff.", "",
        "## Reproduce", "", "```bash", "python -m src.explain.explain_shap", "python -m src.explain.review_shap", "```", "",
        "The first command rebuilds the reference from the saved model and development split "
        "without refitting. The second reads only saved artifacts and fictional inputs, and "
        "writes this report, all example SHAP values, grouped values and a summary JSON. "
        "The model/reference hashes are recorded in `models/logistic_baseline_shap_reference.json`.", "",
    ]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "shap_explanations.md").write_text("\n".join(lines), encoding="utf-8")
    tables, groups, summary = [], [], []
    for name, result in results.items():
        explanation = result["shap"]
        tables.append(explanation["values"].assign(example=name))
        groups.append(explanation["reasons"].assign(example=name))
        summary.append({
            "example": name, "probability": result["probability"], "log_odds": result["log_odds"],
            "intercept": result["intercept"], "base_value": explanation["base_value"],
            "shap_sum": float(explanation["values"]["shap_value"].sum()),
            "model_sha256": reference["model_sha256"],
            "background_file_sha256": reference["background_file_sha256"],
            "background_rows": reference["background_rows"], "test_set_used": False,
        })
    pd.concat(tables, ignore_index=True).to_csv(output_dir / "shap_example_values.csv", index=False, float_format="%.12g")
    pd.concat(groups, ignore_index=True).to_csv(output_dir / "shap_example_groups.csv", index=False, float_format="%.12g")
    (output_dir / "shap_examples.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    """When I run this file from the terminal, I write the fictional SHAP examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "10_explanations")
    args = parser.parse_args()
    summary = review_shap(args.output_dir)
    print(f"Documented {len(summary)} fictional SHAP explanations: {args.output_dir}")


if __name__ == "__main__":
    main()
