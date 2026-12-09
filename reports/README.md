# CreditSense reports

My model comparison, calibration and cutoff review, and worked applicant explanation document the main development findings. The latest project status is in [the decision log](../DECISIONS.md).

## Results to read

| Report | Purpose |
| --- | --- |
| [Current narrow repayment guard, before and after](26_repayment_guard/repayment_guard.md) | 6 December policy change, current development results and comparison with the superseded broad rule |
| [Current-version software evidence](22_feedback/evidence-captures/2026-12-06/current-version-check/README.md) | 625-test run after the guard, explanation-label and constraint-assertion fixes; raw output and source fingerprints, alongside the [6 December captures](22_feedback/evidence-captures/2026-12-06/README.md) of the current app |
| [27 November customer app and loan-income correction](22_feedback/feedback_changes.md) | Binary customer outcomes, reasons for approvals and declines, the former broad lower-bound rule, EBM LIME, global development SHAP and dated verification |
| [EDA and fresh environment verification](21_reproducibility/reproducibility.md) | 26 November notebook execution, isolated installation, 399 tests and application/notice checks for that version, with versions and preservation evidence |
| [Final reserved evaluation](19_final_test/final_evaluation.md) | Once-only assessment of the frozen model and fixed comparators on 1,200 reserved records, including uncertainty, group results and referral coverage |
| [Model card and responsible use](20_responsible_ai/model_card.md) | Intended use, current development and reserved results, affected people, limitations, regulatory assessment and proposed monitoring |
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
| [Historical logistic SHAP explanations](10_explanations/shap_explanations.md) | Reference-based SHAP values alongside the exact logistic calculation |
| [Historical logistic SHAP and LIME comparison](10_explanations/explanation_comparison.md) | Local approximation error, reason agreement and sensitivity to sampling seed |
| [Explanation choice](10_explanations/explanation_selection.md) | Earlier logistic explanation choice; selected EBM SHAP remains exact and its new live LIME route is documented in study 22 |
| [Applicant explanation](10_explanations/applicant_example.md) | One fictional record with a traceable technical calculation and draft notice |
| [Development failure example](11_failure_case/failure_case.md) | A labelled synthetic development record falsely flagged by its held-out model, with the separate app score |
| [Class weighting](04_class_weighting/class_weighting.md) | Unweighted and balanced logistic regression |
| [Income ratios](03_income_ratios/ratio_ablation.md) | Logistic regression with and without both income ratios |
| [Original baseline](01_baseline/baseline_results.md) | First comparison of logistic regression with the dummy benchmark |

The initial model comparison records the work at that stage. Its later comparisons and checks are documented in the separate reports above. After formal feedback on 23 November I selected the additive EBM with the affordability ratio and monotone constraints, and the app now uses it with a cutoff of about 55.00%. Since 6 December it also uses the separate narrow repayment guard in [study 26](26_repayment_guard/repayment_guard.md), which replaced the broad rule introduced on 27 November. The earlier logistic model, its SHAP explanation, its offline LIME comparison and the 55.75% logistic candidate remain comparison evidence. The 27 November customer app introduced optional LIME for the selected EBM and global grouped SHAP across all 4,800 development records. The reserved split was evaluated once on 26 November after the saved model, preparation and cut-off were frozen; [study 19](19_final_test/final_evaluation.md) keeps those results separate from the development studies. The proxy check found that the inputs reveal housing status strongly and sex only weakly. Removing the strongest removable proxy barely changed the housing gap, so the selected predictor remains unchanged. Proposed review coverage remains historical evidence; the current customer app gives binary outcomes without staff-review controls. Monitoring and operational challenge safeguards remain requirements for any future real-use design, not implemented services.

## Development checks after the reserved evaluation (27 November to 6 December)

These checks came after the once-only reserved evaluation on 26 November. They use development data or saved development scores only, none of them changed the frozen model, its cut-off or the explanation references, and none is independent test evidence.

| Study | What it asked and found |
| --- | --- |
| [Income, loan size and false flags](23_model_followup/model_followup.md) ([experiment](../experiments/income_loan_followup/README.md)) | Compared predictors under the former broad repayment rule; that rule alone caused 681 of the application's 704 development false flags at the time, so a different predictor could remove at most 23 |
| [Assessment requirements check](23_model_followup/assessment_check.md) | The project checked against the brief and guidance on 27 November, with the work still to finish |
| [EBM preprocessing check](24_preprocessing_check/preprocessing_check.md) ([experiment](../experiments/ebm_preprocessing/README.md)) | Six preprocessing variants; no consistent benefit over the current EBM |
| [Whole-pipeline review](25_pipeline_review/pipeline_review.md) ([experiment](../experiments/pipeline_followup/README.md)) | Training objectives and feature redundancy; small mixed effects, nothing adopted; the training script now refuses to overwrite saved outputs |
| [EBM settings, one change at a time](../experiments/ebm_settings/results/report.md) | Four single-setting changes, all far smaller than the spread between folds; model kept |
| [Repayment rule alternatives](../experiments/decision_rules/results/report.md) | Narrower rules added no development declines; the broad 27 November rule, replaced on 6 December, added 825 declines, 526 of them non-defaults |
| [Operating points](../experiments/operating_points/results/report.md) | Where the false flags fall by housing status, and stricter cut-offs on the development scores |
| [Separate housing rules and missed signal](../experiments/signal_checks/README.md) | Separate cut-offs for renters widen the gap; no single input or ratio shows unused signal beyond fold variation |
| [Three checks against the guidance](../experiments/guidance_checks/results/report.md) | EBM against logistic regression on paired folds, the effect of adding the audit attributes, and whether missing values carry signal |
| [Learning curves](../experiments/learning_curves/results/report.md) | Run on 6 December: the EBM's gain from each doubling of rows shrinks (+0.035, +0.015, +0.010 average precision), and all 6,000 rows would add about 0.002 by extrapolation; the neural network gains most |
| [Post-freeze side experiments](../experiments/post_freeze_checks/README.md) | Five development-only checks run on 3 December; the constrained variants moved average precision by at most 0.004, within the spread between folds, and feature pairs break the design constraint; nothing changed |
| [Self-declared fields](../experiments/post_freeze_checks/results/exp5_self_declared_fields/report.md) | Run on 7 December: removing credit history, previous declines and current account status lowered average precision by 0.0084 on every fold split, so all five self-declared fields stay |
| [Cut-off trade-off and renters](../experiments/post_freeze_checks/results/exp6_renter_false_flags/report.md) | Run on 7 December: a 30% cut-off would catch 71% of defaults but wrongly decline 31% of renters who would repay; at the 178-false-flag budget, controlling for housing in training caught a similar number of defaults on average (521 against 520; 14 fewer on one split) and declined fewer renters on every fold split; nothing adopted |
| [Narrow repayment guard, before and after](26_repayment_guard/repayment_guard.md) | On 6 December the app switched to the narrow guard declared in Entry 48; on the same development scores it adds no declines (511 caught, 178 false flags) against 810 and 704 for the broad 27 November rule, and the renting minus mortgage gap returns from 33.10 to 8.31 points |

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
| `10_explanations/` | Historical logistic SHAP explanations, the SHAP/LIME comparison results, settings and example-level evidence (`explanation_*`), the explanation choice and the worked applicant example |
| `11_failure_case/` | The development failure example, its inputs, contributions and reconstruction metadata (`failure_case_*`) |
| `12_group_errors/` | Group, gap, segment and cutoff-distance tables built from the saved nested predictions, with no new fits (`group_*`, `segment_errors.csv`, `cutoff_bands.csv`) |
| `13_ordinal_encoding/` | Ordinal encoding protocol, level default rates and nested outer-fold results (`ordinal_*`) |
| `14_final_model/` | The selected model's report, cutoff policy used by the app, held-out predictions and group results (`final_model_*`) |
| `15_explanation_stability/` | Seed-stability results for the notice reasons (`reason_stability.csv`, `stability_metadata.json`) |
| `22_feedback/` | 27 November application-policy correction, synthetic regressions, separate development audit and customer explanation changes |
| `23_model_followup/` | 27 November income, loan size and false-flag follow-up, and the assessment requirements check |
| `24_preprocessing_check/` | 27 November EBM preprocessing comparison, its figures and evidence index |
| `25_pipeline_review/` | 27 November whole-pipeline review, pipeline audit, figures and evidence index |
| `26_repayment_guard/` | 6 December before-and-after audit of the narrow repayment guard, group and intersection tables |
| `16_proxy_fairness/` | The plan fixed before any refit (`proxy_fairness_protocol.json`), proxy strength for single inputs and all inputs (`proxy_*`), the exact split of the score gaps, calibration by group, the responses tested (`mitigation_*`) and the review workload |

`cv_folds` files contain the results for each fold. `cv_summary` files contain averages, fold variation and pooled prediction metrics. `oof_predictions` files contain predictions for records excluded from the fit that produced them. Metadata files record settings and data and source hashes for the recorded run.

Studies 01–18 describe development and software evidence. Study 19 records the final reserved assessment after model and cut-off freeze; study 20 holds the model card, regulatory assessment and proposed monitoring plan. The reserved results must not be reused for tuning. Commands and the safe saved-result rendering route are in the [project README](../README.md).

The further cutoff and nested logistic studies were added on 20 November. They support the discussion of false flags and missed defaults; they do not replace the app policy. The nested study chooses settings and cutoffs inside each outer training partition, then measures their errors on that outer fold. Previous exploration of the same development sample still limits claims of independent validation. The human-review bands describe the earlier proposed route and have no measured reviewer outcomes. They are not active in the 27 November binary customer interface.

The same day's savings study compared four fixed feature treatments at two inner false-positive allowances. Its small changes were mixed across allowances and probability metrics, so the existing baseline was retained at that stage. All four variants, including those that performed worse, remain in the report and supporting outputs.

The separate neural-network benchmark ran on 20 November and was reviewed on 21 November. Its three seeds use the same 4,800 applicants separately. The network made fewer false flags but detected substantially fewer defaults than the logistic and boosting comparators, with worse average precision and Brier scores. It remains a separate experiment with no selected replacement or change to the live app.

On 22 November I widened the error review to all five audit attributes and five application inputs, using predictions that were already saved. The largest gap is by housing status rather than sex. I also compared ordinal encoding for the two ordered categories. Its changes were small and mixed, so the live model keeps one-hot encoding.

`failure_case_inputs.csv` holds the selected record’s 20 prediction inputs. `failure_case_contributions.csv` and `failure_case_metadata.json` retain the held-out calculation and reconstruction checks. Reproduce them with `python -m src.studies.review_failure_case`.

The historical logistic failure example records an error at its original 50% reference. Its held-out and fitted logistic scores are below the later 55.75% logistic candidate. The earlier logistic scorer uses `models/logistic_baseline_shap_reference.json`; the current EBM uses `models/ebm_final_shap_reference.npz`. The separate `models/logistic_baseline_lime_reference.json` supports the retained offline comparison. LIME's weighted neighbourhood fit score describes its fitted synthetic sample; it is not the credit model's accuracy on real or reserved test applicants.

The 21 November follow-up completed 570 base-model fits. Smaller, more strongly regularised networks improved the neural benchmark; all seeds and the separate calibration and additive EBM results remain available. At that stage the live logistic route was unchanged. The later EBM selection and 26 November frozen evaluation are recorded separately above.


## 26 November application and audit additions

- [17 Fairness extension](17_fairness_extensions/fairness_extensions.md): intersections, calibration bands and proposed referral coverage.
- [18 Live explanation verification](18_app_improvements/live_explanation_check.txt): actual SHAP calls, numeric reconstruction and unchanged predictor fingerprints.

## 26 November frozen final assessment

The selected EBM was retained unchanged for the final 1,200-record assessment: 130 detected defaults, 49 false flags, 177 missed defaults and 844 correct non-default decisions. The reserved FPR is 5.49%, so the 5% development allowance is not a guaranteed new-sample cap. Study 19 includes the pre-evaluation freeze, all fixed-comparator findings, group uncertainty and proposed review coverage. Study 20 completes the supporting model card, regulatory assessment and monitoring plan; it does not claim that production monitoring or real review has been implemented.

## 27 November customer application feedback

The customer app returns Approved or Declined and explains either result. The saved EBM and model cut-off remain unchanged. From 27 November until 6 December a separate principal-and-expenses lower-bound check could veto an approving model recommendation. That broad rule was not a complete affordability assessment and imposed no product maximum. [Study 22](22_feedback/feedback_changes.md) records that version, its separate application-policy development audit, optional raw-input EBM LIME and global grouped SHAP evidence. [Synthetic regression examples](22_feedback/affordability_examples/regression_examples.md) retain the reported low-income/large-loan failure and historical before/after calculations.

The 26 November counts of 130 caught defaults and 49 false flags, and their group findings, remain frozen model-only evaluation evidence. They do not independently validate either later application rule. The reserved set must not be rescored to tune those rules or reused as a fresh independent test. Earlier referral counts remain dated proposed coverage, not live workflow or measured corrections.

On 6 December the app replaced that check with the current narrow repayment guard ([study 26](26_repayment_guard/repayment_guard.md)): it declines requests whose monthly principal alone reaches gross monthly income, whose income is outside £6,500 to £171,520, or whose loan exceeds £45,000. It ignores declared expenses and is not a complete affordability assessment. It adds no declines among the development applications, so the current application's development counts equal the predictor's: 511 detected defaults and 178 false flags (FPR 4.98%, recall 41.68%). That is by construction, and these records cannot measure its behaviour on out-of-range requests. The [27 November combined-policy development audit](22_feedback/application_policy_development.md), kept as history, reports 810 detected defaults and 704 false flags for the superseded broad rule. That rule raised FPR from 4.98% to 19.70% and recall from 41.68% to 66.07%, adding 825 declines: 299 recorded defaults and 526 recorded non-defaults. Those historical results describe a material trade-off, not an overall performance improvement. Both audits use saved development predictions and are not independent policy validation.
