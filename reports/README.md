# CreditSense reports

My model comparison, calibration and cutoff review, and worked applicant explanation document the main development findings. The latest project status is in [the decision log](../DECISIONS.md).

## Results to read

| Report | Purpose |
| --- | --- |
| [Final model and cutoff](14_final_model/final_model.md) | The selected EBM, its constraint test, cutoff, held-out errors and what they mean, and results by group |
| [Reason stability](15_explanation_stability/explanation_stability.md) | Whether the notice reasons stay the same when the model is refitted with other seeds |
| [Proxy check and fairness response](16_proxy_fairness/proxy_fairness.md) | Which inputs reveal the audit attributes, where the score gaps come from, three responses tested before and after, and my fairness response |
| [Model comparison](02_model_comparison/model_comparison.md) | Five models evaluated on the same development folds |
| [Calibration and cutoffs](05_calibration_cutoffs/calibration_and_cutoffs.md) | Predicted risk, candidate cutoffs, group errors and uncertainty |
| [False-flag review](06_false_flags/false_flag_review.md) | Lower-false-flag candidate, missed defaults and group error trade-offs |
| [Further cutoff options](07_cutoff_options/threshold_options.md) | Higher cutoffs, all five audit attributes, common model budgets and a proposed human-review route |
| [Nested logistic study](08_nested_logistic/tuning_logistic_policy.md) | A small regularisation and feature search with separate inner selection and outer assessment |
| [Group and segment errors](12_group_errors/group_errors.md) | Error rates and gaps for all five audit attributes, five application inputs and scores near the cutoff |
| [Ordinal encoding comparison](13_ordinal_encoding/ordinal_encoding_comparison.md) | One-hot against ordered scores for credit history and current-account status |
| [Affordability ratio and monotone EBM](../experiments/affordability_monotone/results/report.md) | A repayment-to-income ratio for both models and monotone shape constraints for the EBM |
| [Savings and missing-value comparison](09_savings_features/savings_feature_comparison.md) | Four fixed logistic variants with inner-selected cutoffs at two exploratory allowances |
| [Separate neural network benchmark](../experiments/neural_network/README.md) | One small architecture at three seeds, with logistic and boosting comparators on identical nested folds |
| [Neural tuning, calibration and additive EBM](../experiments/neural_followup/results/report.md) | Four neural configurations, nested sigmoid calibration, additive boosting and fixed-model learning curves |
| [Live SHAP explanations](10_explanations/shap_explanations.md) | Reference-based SHAP values alongside the exact logistic calculation |
| [SHAP and LIME comparison](10_explanations/explanation_comparison.md) | Local approximation error, reason agreement and sensitivity to sampling seed |
| [Explanation choice](10_explanations/explanation_selection.md) | Why I selected SHAP for the app and retained LIME as comparison evidence |
| [Applicant explanation](10_explanations/applicant_example.md) | One fictional record with a traceable technical calculation and draft notice |
| [Development failure example](11_failure_case/failure_case.md) | A labelled synthetic development record falsely flagged by its held-out model, with the separate app score |
| [Class weighting](04_class_weighting/class_weighting.md) | Unweighted and balanced logistic regression |
| [Income ratios](03_income_ratios/ratio_ablation.md) | Logistic regression with and without both income ratios |
| [Original baseline](01_baseline/baseline_results.md) | First comparison of logistic regression with the dummy benchmark |

The initial model comparison records the work at that stage. Its later comparisons and checks are documented in the separate reports above. After formal feedback on 23 November I selected the additive EBM with the affordability ratio and monotone constraints, and the app now uses it with a cutoff of about 55.00%. The earlier logistic model, its SHAP explanation, the LIME comparison and the 55.75% logistic candidate remain as comparison evidence. The reserved test split has not been used. The proxy check found that the inputs reveal housing status strongly and sex only weakly. Removing the strongest removable proxy barely changed the housing gap, so the selected model is unchanged, and my response relies on review of close declines and on monitoring.

## Supporting outputs

Each study has its own numbered folder, in the order the work was done. A folder holds the study's report, its supporting CSV and JSON files and any chart in its `figures/` subfolder.

| Folder | Associated work |
| --- | --- |
| `01_baseline/` | Original logistic baseline and dummy comparison (`baseline_*`) |
| `02_model_comparison/` | Five-model comparison (`comparison_*`) and the full [decision tree rules](02_model_comparison/decision_tree_rules.txt) for the shallow comparison tree |
| `03_income_ratios/` | Income-ratio comparison (`ratio_*`) |
| `04_class_weighting/` | Class weighting and the first group error check (`class_weight_*`) |
| `05_calibration_cutoffs/` | Calibration bins and candidate cutoff results (`validation_*`), with the [calibration chart](05_calibration_cutoffs/figures/validation_calibration.png) for unweighted and balanced logistic risk |
| `06_false_flags/` | False-flag review, plus `false_flag_policy.json`: the exact provisional app cutoff, development evidence and saved-model provenance |
| `07_cutoff_options/` | Further cutoff, group-error, model-budget and proposed review-band comparisons (`threshold_*`), plus `false_flag_study_protocol.json`: the plan fixed before fitting the additional logistic candidates |
| `08_nested_logistic/` | Nested logistic settings, inner candidate results, outer predictions, errors and calibration (`tuning_*`) |
| `09_savings_features/` | Savings transformation, missing-value flags, declared protocol and paired outer-fold results (`savings_*`) |
| `10_explanations/` | Live SHAP explanations, the SHAP/LIME comparison results, settings and example-level evidence (`explanation_*`), the explanation choice and the worked applicant example |
| `11_failure_case/` | The development failure example, its inputs, contributions and reconstruction metadata (`failure_case_*`) |
| `12_group_errors/` | Group, gap, segment and cutoff-distance tables built from the saved nested predictions, with no new fits (`group_*`, `segment_errors.csv`, `cutoff_bands.csv`) |
| `13_ordinal_encoding/` | Ordinal encoding protocol, level default rates and nested outer-fold results (`ordinal_*`) |
| `14_final_model/` | The selected model's report, cutoff policy used by the app, held-out predictions and group results (`final_model_*`) |
| `15_explanation_stability/` | Seed-stability results for the notice reasons (`reason_stability.csv`, `stability_metadata.json`) |
| `16_proxy_fairness/` | The plan fixed before any refit (`proxy_fairness_protocol.json`), proxy strength for single inputs and all inputs (`proxy_*`), the exact split of the score gaps, calibration by group, the responses tested (`mitigation_*`) and the review workload |

`cv_folds` files contain the results for each fold. `cv_summary` files contain averages, fold variation and pooled prediction metrics. `oof_predictions` files contain predictions for records excluded from the fit that produced them. Metadata files record settings and data and source hashes for the recorded run.

These files describe development results. The final test split is reserved until the final model and cutoff are fixed. Commands to reproduce the reports are in the [project README](../README.md).

The further cutoff and nested logistic studies were added on 20 November. They support the discussion of false flags and missed defaults; they do not replace the app policy. The nested study chooses settings and cutoffs inside each outer training partition, then measures their errors on that outer fold. Previous exploration of the same development sample still limits claims of independent validation. The human-review bands are a proposed route with no measured reviewer outcomes.

The same day's savings study compares four fixed feature treatments at two inner false-positive allowances. Its small changes are mixed across allowances and probability metrics, so the saved live model remains the existing baseline. All four variants, including those that performed worse, remain in the report and supporting outputs.

The separate neural-network benchmark ran on 20 November and was reviewed on 21 November. Its three seeds use the same 4,800 applicants separately. The network made fewer false flags but detected substantially fewer defaults than the logistic and boosting comparators, with worse average precision and Brier scores. It remains a separate experiment with no selected replacement or change to the live app.

On 22 November I widened the error review to all five audit attributes and five application inputs, using predictions that were already saved. The largest gap is by housing status rather than sex. I also compared ordinal encoding for the two ordered categories. Its changes were small and mixed, so the live model keeps one-hot encoding.

`failure_case_inputs.csv` holds the selected record’s 20 prediction inputs. `failure_case_contributions.csv` and `failure_case_metadata.json` retain the held-out calculation and reconstruction checks. Reproduce them with `python -m src.studies.review_failure_case`.

The failure example records an error at the original 50% reference. Its held-out and app scores are below the new 55.75% candidate; I select the reference cutoff when demonstrating that historical error. The app uses `models/logistic_baseline_shap_reference.json`. The separate `models/logistic_baseline_lime_reference.json` supports the retained offline comparison. LIME's weighted neighbourhood fit score describes its fitted synthetic sample; it is not the credit model's accuracy on real or reserved test applicants.

The 21 November follow-up completed 570 base-model fits. Smaller, more strongly regularised networks improved the neural benchmark; all seeds and the separate calibration and additive EBM results remain available. The live model, cutoff and SHAP route remain unchanged pending their final justification.
