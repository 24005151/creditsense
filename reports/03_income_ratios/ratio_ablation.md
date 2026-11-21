# Income-ratio comparison

I compared logistic regression with both income ratios against the same model without them, using 4,800 training applications (1,226 defaults). The final test set was not loaded.

## What changed

The two ratios are existing debt divided by annual gross income, and monthly expenses divided by monthly gross income (annual income divided by 12). Raw income, debt and expenses remain in both variants. The ratios give logistic regression an additional way to represent their relationships.

Both variants use the existing input validation and feature generator. The generator still constructs the ratios, but the without-ratios variant excludes those two columns before numeric imputation, scaling and the logistic estimator. Binary and one-hot category columns are unchanged.

There are 47 transformed inputs with the ratios and 45 without them. The raw applicant inputs, protected-attribute exclusions and category reference levels are the same.

Both variants use L2-regularised logistic regression with C=1.0, solver=lbfgs, max_iter=2000, tol=1e-06 and class_weight=None. These settings were kept fixed. There was no hyperparameter, class-weight or threshold search in this experiment.

## Validation

Both variants use the same 5 shuffled, stratified training-data folds and seed 42, matching the earlier model comparison. Each fold fits its own account-holder savings imputation, address-history imputation and scaling. IDs, labels and the five marked protected attributes stay outside the prediction inputs. The held-out prediction CSV retains separate audit columns.

Average precision is the primary ranking measure. The table shows fold means ± sample standard deviations, not confidence intervals. Lower Brier score and false-positive rate are better. Threshold-based metrics use the provisional cutoff 0.5.

| Metric | With both ratios | Without the ratios |
| --- | --- | --- |
| ROC-AUC | 0.8257 ± 0.0187 | 0.8242 ± 0.0191 |
| Average precision | 0.6526 ± 0.0246 | 0.6430 ± 0.0250 |
| Default recall | 0.4600 ± 0.0057 | 0.4551 ± 0.0108 |
| Default precision | 0.6975 ± 0.0292 | 0.6868 ± 0.0314 |
| False-positive rate | 0.0688 ± 0.0100 | 0.0716 ± 0.0112 |
| Brier score | 0.1358 ± 0.0057 | 0.1371 ± 0.0056 |
| Accuracy | 0.8108 ± 0.0066 | 0.8075 ± 0.0077 |

## Paired fold differences

Each difference is with-ratios minus without-ratios on the same fold. Positive ROC-AUC and average-precision differences favour including the ratios; negative Brier differences favour them. I consider changes in recall, precision and false flags together. The spread across the paired folds is descriptive and is not a significance test.

| Metric | Mean difference | Standard deviation of differences |
| --- | --- | --- |
| ROC-AUC | +0.0015 | 0.0004 |
| Average precision | +0.0096 | 0.0017 |
| Default recall | +0.0049 | 0.0079 |
| Default precision | +0.0107 | 0.0096 |
| False-positive rate | -0.0028 | 0.0034 |
| Brier score | -0.0013 | 0.0002 |
| Accuracy | +0.0033 | 0.0028 |

## Errors at the starting cutoff

These counts pool held-out predictions, with one prediction per training applicant per variant. A false default flag concerns someone labelled non-defaulting within 24 months, which does not establish repayment across the full loan term.

| Variant | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |
| --- | --- | --- | --- | --- |
| With both ratios | 3328 | 246 | 662 | 564 |
| Without the ratios | 3318 | 256 | 668 | 558 |

## What the comparison shows

Mean average precision is 0.6526 with the ratios and 0.6430 without them (difference +0.0096). Including them gives a higher average precision in 5 of 5 folds. At the starting cutoff, with-ratios minus without-ratios gives +6 detected defaults and -10 false default flags.

This tests the joint contribution of the two ratios for the current logistic model. It does not identify which ratio contributes more, establish their value for another model family, or show performance on real applicants. It is development evidence from the existing training data, not an independent final test evaluation.

The cutoff and model settings remain provisional. At this stage, I had not assessed fairness, calibration or applicant explanations. Brier score measures overall probability error; the saved calibration-bin CSV supports further inspection. This command does not replace any saved model or earlier comparison output.

**Update on 16 November:** I have since completed the [class-weighting comparison](../04_class_weighting/class_weighting.md), [calibration and group-error review](../05_calibration_cutoffs/calibration_and_cutoffs.md) and local applicant explanations. The final model, cutoff, fairness response and reserved evaluation remain open.

## Reproduce

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_ratios
```

The command saves fold scores, score summaries, held-out predictions, calibration bins and metadata. No full-training refit or saved-model selection is performed by this comparison.

## Method references

- [Pipelines and leakage, scikit-learn 1.7](https://scikit-learn.org/1.7/common_pitfalls.html#data-leakage)
- [ColumnTransformer, scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.compose.ColumnTransformer.html)
