# Why I selected SHAP for the app

Decision recorded on 20 November 2026.

I compared SHAP and LIME using the same saved logistic model and the same applicant inputs. I selected SHAP for the live app. The app now shows the risk, the SHAP explanation and the applicant notice. I kept the LIME code, reference and results as a separate comparison so the evidence for my choice can still be checked.

## What the comparison showed

I used three documented examples and five LIME seeds, with 5,000 synthetic neighbours per explanation. These were deliberately chosen illustrations, rather than a representative sample of applicants. The detailed methods and results are in the [explanation comparison](explanation_comparison.md).

| Example | Actual model risk | Risk reconstructed from SHAP | LIME approximation across five seeds |
| --- | ---: | ---: | ---: |
| Fictional flagged application | 58.4521% | 58.4521% | 52.0078–55.3975% |
| Fictional lower-score application | 43.2694% | 43.2694% | 43.9814–48.4733% |
| Development illustration APP-004069 | 51.0170% | 51.0170% | 49.5258–51.1254% |

APP-004069 was included in the saved app model's fitting data. Its score here is an illustration, not an independent performance result. Its separate held-out error at the original 50% reference is recorded in the [failure example](../11_failure_case/failure_case.md).

## Why I chose SHAP

SHAP's reference log-odds plus its 47 feature values reconstruct the saved logistic model's score to numerical precision. I can check that calculation against the model's decision score and convert it back to the displayed probability. The reference uses the transformed means of the 4,800 development applications and is checked against the saved model. The exact coefficient calculation remains available alongside it.

LIME fitted a local approximation to the model's probabilities. For the flagged example, its error ranged from 3.055 to 6.444 percentage points across the five seeds. Its leading positive reason groups also changed between runs. That gave me a reason to prefer the direct reconstruction available for this linear model. The live SHAP calculation also avoids fitting a separate local surrogate for every application.

I did not use LIME's approximate probability to make lending decisions. In the flagged example, substituting it for the real score would have changed the flag at the provisional 55.75% cutoff in all five runs. The actual model risk was still 58.45%.

## Limits of this choice

This supports choosing SHAP for my current model and explanation settings. It does not show that SHAP is better for every model or applicant. Linear SHAP explains log-odds relative to a fixed reference, while this LIME setup approximates probability using a local surrogate. Their units and starting points differ, so I did not compare contribution sizes directly or treat SHAP's ranking as ground truth.

Both methods work with transformed features. Independent feature assumptions can break relationships among one-hot categories or between income and its ratios. The 19 reason groups are sums of transformed-feature values, not a separate calculation of Shapley values for the original 20 inputs. Exact reconstruction does not make the prediction correct or establish fairness, causation or regulatory compliance.

The [SHAP method report](shap_explanations.md), [comparison runs](explanation_comparison_runs.csv), [seed comparisons](explanation_comparison_stability.csv) and [comparison metadata](explanation_comparison_metadata.json) retain the supporting calculations and provenance. The 19 November screenshots show the earlier comparison stage; the 20 November screenshots show the selected SHAP app.

## What remains provisional

I have selected the explanation method. I still need to justify the final predictive model, cutoff and review policy, and complete the reserved-test evaluation after those choices are fixed. The [cutoff review](../06_false_flags/false_flag_review.md) records why 0.5 was my starting reference and why the current 55.75% candidate is still provisional. Choosing SHAP does not change those error counts or resolve the fairness trade-off.
