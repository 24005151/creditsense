# CreditSense reports

Start with the model comparison, then read the calibration and cutoff review and the worked applicant explanation. The latest project status is in [the decision log](../DECISIONS.md).

## Results to read

| Report | Purpose |
| --- | --- |
| [Model comparison](model_comparison.md) | Five models evaluated on the same development folds |
| [Calibration and cutoffs](calibration_and_cutoffs.md) | Predicted risk, candidate cutoffs, group errors and uncertainty |
| [Applicant explanation](applicant_example.md) | One fictional record with a traceable technical calculation and draft notice |
| [Class weighting](class_weighting.md) | Unweighted and balanced logistic regression |
| [Income ratios](ratio_ablation.md) | Logistic regression with and without both income ratios |
| [Original baseline](baseline_results.md) | First comparison of logistic regression with the dummy benchmark |

The initial model comparison records the work at that stage. Its later comparisons and checks are documented in the separate reports above. The model and cutoff remain provisional pending feedback on Wednesday 18 November 2026.

## Supporting outputs

| File name or prefix | Associated work |
| --- | --- |
| `baseline_*` | Original logistic baseline and dummy comparison |
| `comparison_*` | Five-model comparison |
| `ratio_*` | Income-ratio comparison |
| `class_weight_*` | Class weighting and the first group error check |
| `validation_*` | Calibration bins and candidate cutoff results |
| [Decision tree rules](decision_tree_rules.txt) | Full rule list for the shallow comparison tree |
| [Calibration chart](figures/validation_calibration.png) | Unweighted and balanced logistic risk calibration |

`cv_folds` files contain the results for each fold. `cv_summary` files contain averages, fold variation and pooled prediction metrics. `oof_predictions` files contain predictions made when each record was outside the fold used for fitting. Metadata files record settings and data and source hashes for the recorded run.

These files describe development results. The final test split is reserved until the final model and cutoff are fixed. Commands to reproduce the reports are in the [project README](../README.md).
