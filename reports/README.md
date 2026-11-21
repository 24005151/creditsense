# CreditSense reports

My model comparison, calibration and cutoff review, and worked applicant explanation document the main development findings. The latest project status is in [the decision log](../DECISIONS.md).

## Results to read

| Report | Purpose |
| --- | --- |
| [Model comparison](model_comparison.md) | Five models evaluated on the same development folds |
| [Calibration and cutoffs](calibration_and_cutoffs.md) | Predicted risk, candidate cutoffs, group errors and uncertainty |
| [False-flag review](false_flag_review.md) | Lower-false-flag candidate, missed defaults and group error trade-offs |
| [Further cutoff options](threshold_options.md) | Higher cutoffs, all five audit attributes, common model budgets and a proposed human-review route |
| [Nested logistic study](tuning_logistic_policy.md) | A small regularisation and feature search with separate inner selection and outer assessment |
| [Savings and missing-value comparison](savings_feature_comparison.md) | Four fixed logistic variants with inner-selected cutoffs at two exploratory allowances |
| [Separate neural network benchmark](../experiments/neural_network/README.md) | One small architecture at three seeds, with logistic and boosting comparators on identical nested folds |
| [Neural tuning, calibration and additive EBM](../experiments/neural_followup/results/report.md) | Four neural configurations, nested sigmoid calibration, additive boosting and fixed-model learning curves |
| [Live SHAP explanations](shap_explanations.md) | Reference-based SHAP values alongside the exact logistic calculation |
| [SHAP and LIME comparison](explanation_comparison.md) | Local approximation error, reason agreement and sensitivity to sampling seed |
| [Explanation choice](explanation_selection.md) | Why I selected SHAP for the app and retained LIME as comparison evidence |
| [Applicant explanation](applicant_example.md) | One fictional record with a traceable technical calculation and draft notice |
| [Development failure example](failure_case.md) | A labelled synthetic development record falsely flagged by its held-out model, with the separate app score |
| [Class weighting](class_weighting.md) | Unweighted and balanced logistic regression |
| [Income ratios](ratio_ablation.md) | Logistic regression with and without both income ratios |
| [Original baseline](baseline_results.md) | First comparison of logistic regression with the dummy benchmark |

The initial model comparison records the work at that stage. Its later comparisons and checks are documented in the separate reports above. On 19 November I added SHAP, LIME and a provisional lower-false-flag cutoff candidate. On 20 November I selected SHAP for live app explanations and retained LIME as an offline comparison. The app still offers the approximately 55.75% candidate and the 50% reference. Final model and cutoff selection remain open for formal feedback on Monday 23 November 2026.

## Supporting outputs

| File name or prefix | Associated work |
| --- | --- |
| `baseline_*` | Original logistic baseline and dummy comparison |
| `comparison_*` | Five-model comparison |
| `ratio_*` | Income-ratio comparison |
| `class_weight_*` | Class weighting and the first group error check |
| `validation_*` | Calibration bins and candidate cutoff results |
| `false_flag_policy.json` | Exact provisional app cutoff, development evidence and saved-model provenance |
| `false_flag_study_protocol.json` | Plan fixed before fitting the additional logistic candidates |
| `threshold_*` | Further cutoff, group-error, model-budget and proposed review-band comparisons |
| `tuning_*` | Nested logistic settings, inner candidate results, outer predictions, errors and calibration |
| `savings_*` | Savings transformation, missing-value flags, declared protocol and paired outer-fold results |
| `explanation_*` | SHAP/LIME comparison results, settings and example-level evidence |
| [Decision tree rules](decision_tree_rules.txt) | Full rule list for the shallow comparison tree |
| [Calibration chart](figures/validation_calibration.png) | Unweighted and balanced logistic risk calibration |

`cv_folds` files contain the results for each fold. `cv_summary` files contain averages, fold variation and pooled prediction metrics. `oof_predictions` files contain predictions for records excluded from the fit that produced them. Metadata files record settings and data and source hashes for the recorded run.

These files describe development results. The final test split is reserved until the final model and cutoff are fixed. Commands to reproduce the reports are in the [project README](../README.md).

The further cutoff and nested logistic studies were added on 20 November. They support the discussion of false flags and missed defaults; they do not replace the app policy. The nested study chooses settings and cutoffs inside each outer training partition, then measures their errors on that outer fold. Previous exploration of the same development sample still limits claims of independent validation. The human-review bands are a proposed route with no measured reviewer outcomes.

The same day's savings study compares four fixed feature treatments at two inner false-positive allowances. Its small changes are mixed across allowances and probability metrics, so the saved live model remains the existing baseline. All four variants, including those that performed worse, remain in the report and supporting outputs.

The separate neural-network benchmark ran on 20 November and was reviewed on 21 November. Its three seeds use the same 4,800 applicants separately. The network made fewer false flags but detected substantially fewer defaults than the logistic and boosting comparators, with worse average precision and Brier scores. It remains a separate experiment with no selected replacement or change to the live app.

`failure_case_inputs.csv` holds the selected record’s 20 prediction inputs. `failure_case_contributions.csv` and `failure_case_metadata.json` retain the held-out calculation and reconstruction checks. Reproduce them with `python -m src.review_failure_case`.

The failure example records an error at the original 50% reference. Its held-out and app scores are below the new 55.75% candidate; I select the reference cutoff when demonstrating that historical error. The app uses `models/logistic_baseline_shap_reference.json`. The separate `models/logistic_baseline_lime_reference.json` supports the retained offline comparison. LIME's weighted neighbourhood fit score describes its fitted synthetic sample; it is not the credit model's accuracy on real or reserved test applicants.

The 21 November follow-up completed 570 base-model fits. Smaller, more strongly regularised networks improved the neural benchmark; all seeds and the separate calibration and additive EBM results remain available. The live model, cutoff and SHAP route remain unchanged pending their final justification.
