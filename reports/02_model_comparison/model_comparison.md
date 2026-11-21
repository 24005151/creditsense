# Initial model comparison

I compared 5 models using 4,800 training applications (1,226 defaults). The final test set was not loaded.

## Method

All models use the same 5 shuffled, stratified folds and seed 42. Each applicant has one held-out prediction per model. Imputation is fitted separately inside each fold. The ID, target and five marked protected attributes are excluded from prediction inputs. Audit attributes are retained separately in the prediction CSV.

The numeric inputs and two ratios are scaled for logistic regression and the dummy. The tree-based models use the same features, imputation and one-hot encoding without numeric scaling. Unsupported categories are rejected.

These are fixed initial settings, chosen before inspecting the comparison scores. There was no hyperparameter or threshold search. Logistic regression keeps the original baseline settings. The shallow tree has maximum depth 3 and at least 50 training rows per leaf. Random forest uses 300 trees, maximum depth 8, minimum leaf size 20, max_features=sqrt, bootstrap=True and class_weight=None. Boosting uses 100 iterations, learning rate 0.1, at most 15 leaves per tree, minimum leaf size 20 and L2 regularisation 1.0. Early stopping is disabled. Full settings are saved in comparison_metadata.json.

Average precision is the primary ranking measure for this comparison, with ROC-AUC also reported. Average precision and trapezoidal PR-AUC are different summaries. The earlier 0.04 'PR-AUC' tolerance has not been applied because its measure still needs clarification. These results do not automatically pass or fail a model-selection rule.

## Cross-validation scores

Values are means ± sample standard deviations across folds. The spread is descriptive, not a confidence interval. Lower false-positive rate and Brier score are better; the remaining metrics are interpreted alongside their error trade-offs. Threshold-based metrics use the provisional cutoff 0.5.

| Metric | Dummy | Logistic regression | Shallow decision tree | Random forest | Histogram gradient boosting |
| --- | --- | --- | --- | --- | --- |
| ROC-AUC | 0.5000 ± 0.0000 | 0.8257 ± 0.0187 | 0.7802 ± 0.0134 | 0.8336 ± 0.0151 | 0.8377 ± 0.0199 |
| Average precision | 0.2554 ± 0.0005 | 0.6526 ± 0.0246 | 0.5401 ± 0.0228 | 0.6611 ± 0.0164 | 0.6767 ± 0.0254 |
| Default recall | 0.0000 ± 0.0000 | 0.4600 ± 0.0057 | 0.4543 ± 0.0528 | 0.3287 ± 0.0192 | 0.5269 ± 0.0349 |
| Default precision | 0.0000 ± 0.0000 | 0.6975 ± 0.0292 | 0.6344 ± 0.0238 | 0.7791 ± 0.0219 | 0.7017 ± 0.0251 |
| False-positive rate | 0.0000 ± 0.0000 | 0.0688 ± 0.0100 | 0.0907 ± 0.0182 | 0.0319 ± 0.0027 | 0.0767 ± 0.0055 |
| Brier score | 0.1902 ± 0.0002 | 0.1358 ± 0.0057 | 0.1491 ± 0.0044 | 0.1390 ± 0.0029 | 0.1298 ± 0.0073 |
| Accuracy | 0.7446 ± 0.0005 | 0.8108 ± 0.0066 | 0.7931 ± 0.0052 | 0.8048 ± 0.0061 | 0.8221 ± 0.0113 |

## Errors at the starting threshold

These counts pool held-out predictions, counting each training applicant once per model. A false flag concerns an applicant labelled non-defaulting within 24 months; that label does not establish repayment across the whole loan term.

| Model | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |
| --- | --- | --- | --- | --- |
| Dummy | 3574 | 0 | 1226 | 0 |
| Logistic regression | 3328 | 246 | 662 | 564 |
| Shallow decision tree | 3250 | 324 | 669 | 557 |
| Random forest | 3460 | 114 | 823 | 403 |
| Histogram gradient boosting | 3300 | 274 | 580 | 646 |

## Interpretable candidates against the ensemble benchmarks

Each difference is candidate minus the named benchmark on the same fold. A negative value means a lower ranking score for the candidate. These are paired descriptive differences across the same 5 folds, not confidence intervals or a significance test.

| Benchmark | Candidate | ROC-AUC difference | Average-precision difference |
| --- | --- | --- | --- |
| Random forest | Logistic regression | -0.0079 ± 0.0061 | -0.0085 ± 0.0098 |
| Random forest | Shallow decision tree | -0.0533 ± 0.0077 | -0.1210 ± 0.0066 |
| Histogram gradient boosting | Logistic regression | -0.0120 ± 0.0067 | -0.0241 ± 0.0136 |
| Histogram gradient boosting | Shallow decision tree | -0.0575 ± 0.0131 | -0.1367 ± 0.0128 |

## What I can conclude at this stage

Mean average precision is 0.6526 for logistic regression, 0.5401 for the shallow tree, 0.6611 for random forest and 0.6767 for boosting. At the provisional cutoff, random forest minus logistic regression gives -161 detected defaults and -132 false default flags. Boosting minus logistic regression gives +82 detected defaults and +28 false default flags. I consider changes in detected defaults and false flags together.

Logistic regression and the shallow tree are candidates under the intrinsic-interpretability constraint. Random forest and conventional histogram-based boosting are performance benchmarks. Their ranking scores alone do not make them eligible as the final model under that constraint.

The comparison shows the starting performance and error trade-offs for these settings. It does not establish the best possible model in each family. The threshold is provisional. At this stage, I had not assessed fairness, calibration or applicant explanations. Brier score describes overall probability error; the calibration-bin CSV is also available for inspection.

The tree refitted on all training rows has depth 3 and 8 leaves. Its complete rules are in decision_tree_rules.txt. Those leaf probabilities describe the training rows in the refitted tree, not its validation performance. The saved tree is a comparison artifact, not a selected lending model.

## My plan after this comparison

- I planned to compare class weighting and a version without the two income ratios.
- If I tune settings while estimating performance with outer folds, I will use inner cross-validation.
- I planned to assess group errors and calibration, build individual explanations and applicant notices, and justify the threshold.
- I will freeze the final choices before evaluating the reserved test split.

**Update on 16 November:** I have since completed the [ratio comparison](../03_income_ratios/ratio_ablation.md), [class-weighting comparison](../04_class_weighting/class_weighting.md), [calibration and group-error review](../05_calibration_cutoffs/calibration_and_cutoffs.md) and local applicant explanations. The final model, cutoff, fairness response and reserved evaluation remain open.

## Reproduce

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_models
```

The command saves fold scores, summaries, held-out predictions, calibration bins, metadata, the tree rules and a refitted tree pipeline. The original baseline files are kept separately.

## Method references

- [Decision trees, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/tree.html)
- [Random forest classifier, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Histogram-based gradient boosting, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/ensemble.html#histogram-based-gradient-boosting)
