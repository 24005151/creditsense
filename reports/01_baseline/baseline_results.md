# Baseline validation results

For this first comparison, I used 4,800 training applications (1,226 defaults, 25.54%). The test set was not loaded by the training command.

The target is default within 24 months: 1 means default and 0 means no default recorded in that period. A zero label does not establish repayment over the full loan term.

## Method

I used the same 5 shuffled, stratified folds for both models, with random_state=42. Each applicant gets a validation prediction from a model that didn't fit on their row. Each fold also fits its own savings imputation, address imputation and scaling.

The logistic regression baseline uses L2 regularisation, C=1, lbfgs and no class weighting. The dummy predicts the default proportion in its training fold. Both use the same preprocessing.

I left the five attributes marked protected out of prediction inputs. They are kept separately with the validation predictions for the fairness audit.

The pipeline scales numeric inputs and the two income ratios. Yes/No inputs map to 1/0, and the other categories use one-hot encoding. No account and No credits taken stay separate. Unsupported categories raise an error. At this stage, I had not compared ordinal encoding, missingness indicators, class weighting or a version without the two ratios.

## Cross-validation scores

The table shows the mean ± sample standard deviation across folds. The standard deviation shows how much the folds vary; it isn't a confidence interval. Higher scores are better except for false-positive rate and Brier score, where lower is better.

| Metric | Dummy | Logistic regression |
| --- | --- | --- |
| ROC-AUC | 0.5000 ± 0.0000 | 0.8257 ± 0.0187 |
| Average precision | 0.2554 ± 0.0005 | 0.6526 ± 0.0246 |
| Default recall | 0.0000 ± 0.0000 | 0.4600 ± 0.0057 |
| Default precision | 0.0000 ± 0.0000 | 0.6975 ± 0.0292 |
| False-positive rate | 0.0000 ± 0.0000 | 0.0688 ± 0.0100 |
| Brier score | 0.1902 ± 0.0002 | 0.1358 ± 0.0057 |
| Accuracy | 0.7446 ± 0.0005 | 0.8108 ± 0.0066 |

I'm reporting average precision, which is calculated differently from trapezoidal PR-AUC.

I'm starting with a threshold of 0.5. I still need to justify the final cutoff. Precision is recorded as zero when a model predicts no defaults.

The dummy's pooled ROC-AUC can differ slightly from 0.5 because its training-fold class proportions vary; its within-fold ROC-AUC is 0.5. I use the fold means above for the main model comparison.

## Errors in the validation predictions

Each applicant is counted once, using the prediction from their validation fold.

| Model | Correctly unflagged non-defaults (TN) | False default flags (FP) | Missed defaults (FN) | Detected defaults (TP) |
| --- | --- | --- | --- | --- |
| Dummy | 3574 | 0 | 1226 | 0 |
| Logistic regression | 3328 | 246 | 662 | 564 |

## What the results show

The dummy achieves 74.46% accuracy while detecting 0.00% of defaults at 0.5. That shows why I need to look at default recall as well as accuracy.

Logistic regression has mean ROC-AUC 0.8257 (+0.3257 relative to the dummy) and mean average precision 0.6526. At the starting threshold it misses 662 of 1226 defaults. It also flags 246 applicants labelled non-defaulting within 24 months. If the app declined everyone flagged as a default, these applicants would be rejected despite their non-default labels.

Across all validation predictions, Brier scores are 0.1902 for the dummy and 0.1358 for logistic regression. Brier score measures overall probability error. At this stage, I had not checked calibration using the counts, predicted probabilities and observed rates in baseline_calibration.csv.

This was my first baseline on synthetic data. At this stage, I had not compared other models, chosen the final threshold or run the fairness audit. Leaving protected attributes out doesn't remove their proxies. These results don't show how the model would perform on real applicants or whether the system meets regulatory requirements.

## My plan after this baseline

- I planned to compare the two ratio features with a baseline without them.
- I planned to compare class weighting, other category encodings and a small decision tree using the same folds.
- I planned to check errors across groups, including the uncertainty in those estimates.
- I planned to build individual explanations and applicant notices.
- I planned to choose and justify the threshold using development data before the final test evaluation.

**Update on 16 November:** I have since completed the model-family, ratio and class-weighting comparisons, the calibration review, the initial group-error audit and the local explanations. These later findings are listed in [the report index](../README.md). Other category encodings and missingness indicators remain untested. The final model, cutoff, fairness response and reserved evaluation remain open.

The saved logistic_baseline.joblib is refitted on all training rows for the app. The scores above come from validation predictions.

## Run it again

```bash
python -m src.model.train_baseline
```

baseline_metadata.json records the training-file hash, source hashes, package versions, settings and fitted feature names. CSV outputs contain fold scores, score summaries, held-out predictions and calibration bins.
