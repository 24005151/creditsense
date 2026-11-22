# Ordinal encoding comparison

Study date: 2026-11-22

The brief asks me to justify how I encode two categories that are genuinely ordinal and one level that sits outside its own scale. The data dictionary describes credit history as ordinal and current-account status as ordinal with a No account level that is not on the scale. My baseline one-hot encodes both. Until now I had argued for one-hot without testing the ordinal alternative, so this study compares them. I kept the app, saved model, SHAP reference and provisional cutoff unchanged and did not use the reserved test split.

## The encodings

- One-hot (baseline): a separate indicator for every level except the reference, so each level has its own effect.
- Ordinal: each on-scale level gets its position on the scale (0, 1, 2, ...), so the model learns one effect per step and assumes the steps are equal. The off-scale level gets score 0 and its own 0/1 flag, so it is not forced onto the scale.

I took the order of each scale from the meaning of the categories in the data dictionary and fixed it in the protocol before fitting any variant. The table below describes the development default rate for each level; the order follows the category meanings rather than these rates.

| Category | Level | On the scale | Score | Applicants | Default rate |
| --- | --- | --- | ---: | ---: | ---: |
| checking_account_status | Overdrawn | Yes | 0 | 1007 | 32.4% |
| checking_account_status | 0 to 500 GBP | Yes | 1 | 1746 | 25.0% |
| checking_account_status | 500 GBP or more | Yes | 2 | 1572 | 23.2% |
| checking_account_status | No account | No (flagged) | 0 | 475 | 20.6% |
| credit_history | All paid on time | Yes | 0 | 1383 | 17.1% |
| credit_history | Existing credits paid | Yes | 1 | 1573 | 20.7% |
| credit_history | Past delays | Yes | 2 | 1075 | 39.3% |
| credit_history | Critical account | Yes | 3 | 79 | 69.6% |
| credit_history | No credits taken | No (flagged) | 0 | 690 | 27.0% |

Along the checking_account_status scale the default rates are 32.4%, 25.0%, 23.2%, so adjacent steps range from -7.3 to -1.8 points. The off-scale level, No account, has 20.6%. The ordinal encoding assumes equal steps, which is what this comparison tests.

Along the credit_history scale the default rates are 17.1%, 20.7%, 39.3%, 69.6%, so adjacent steps range from +3.7 to +30.3 points. The off-scale level, No credits taken, has 27.0%. The ordinal encoding assumes equal steps, which is what this comparison tests.

| Variant | Transformed model inputs |
| --- | ---: |
| One-hot (baseline) | 47 |
| Ordinal current account | 46 |
| Ordinal credit history | 45 |
| Both ordinal | 44 |

## Validation

I used 5 shuffled stratified outer folds with seed 42 and 3 inner folds with seed 42 plus the outer fold number, the same design as the savings study. Each inner fit learned its own imputation and scaling. For each variant, I used pooled inner held-out scores to choose a primary cutoff at a 5% false-positive allowance and a secondary cutoff at 2.5%, then applied both unchanged to the outer validation scores. I did not choose a winning variant inside the study.

## Outer held-out results

| Inner allowance | Variant | False flags | Detected defaults | Missed defaults | Precision | Recall | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0% | One-hot (baseline) | 175 | 474 | 752 | 73.04% | 38.66% | 0.6498 | 0.1358 |
| 5.0% | Ordinal current account | 174 | 477 | 749 | 73.27% | 38.91% | 0.6495 | 0.1358 |
| 5.0% | Ordinal credit history | 164 | 475 | 751 | 74.33% | 38.74% | 0.6494 | 0.1360 |
| 5.0% | Both ordinal | 164 | 478 | 748 | 74.45% | 38.99% | 0.6491 | 0.1360 |
| 2.5% | One-hot (baseline) | 83 | 340 | 886 | 80.38% | 27.73% | 0.6498 | 0.1358 |
| 2.5% | Ordinal current account | 84 | 342 | 884 | 80.28% | 27.90% | 0.6495 | 0.1358 |
| 2.5% | Ordinal credit history | 81 | 331 | 895 | 80.34% | 27.00% | 0.6494 | 0.1360 |
| 2.5% | Both ordinal | 84 | 334 | 892 | 79.90% | 27.24% | 0.6491 | 0.1360 |

## Changes against the baseline on the same outer folds

Each difference is variant minus baseline within the same outer fold. The spreads are standard deviations across folds, not confidence intervals.

| Inner allowance | Variant | Pooled FP change | Pooled detected-default change | Mean fold AP difference | Mean fold Brier difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 5.0% | Ordinal current account | -1 | +3 | -0.0005 ± 0.0025 | -0.0000 ± 0.0002 |
| 5.0% | Ordinal credit history | -11 | +1 | +0.0003 ± 0.0017 | +0.0002 ± 0.0003 |
| 5.0% | Both ordinal | -11 | +4 | -0.0005 ± 0.0026 | +0.0002 ± 0.0003 |
| 2.5% | Ordinal current account | +1 | +2 | -0.0005 ± 0.0025 | -0.0000 ± 0.0002 |
| 2.5% | Ordinal credit history | -2 | -9 | +0.0003 ± 0.0017 | +0.0002 ± 0.0003 |
| 2.5% | Both ordinal | +1 | -6 | -0.0005 ± 0.0026 | +0.0002 ± 0.0003 |

## What this shows

Ordinal current account: -1 false flags and +3 detected defaults at the primary allowance; +1 and +2 at the secondary allowance. Average precision changes by -0.0005 on average across folds.

Ordinal credit history: -11 false flags and +1 detected defaults at the primary allowance; -2 and -9 at the secondary allowance. Average precision changes by +0.0003 on average across folds.

Both ordinal: -11 false flags and +4 detected defaults at the primary allowance; +1 and -6 at the secondary allowance. Average precision changes by -0.0005 on average across folds.

I have not changed the live model. The comparison gives me evidence for the encoding decision the brief asks me to justify, rather than an argument alone. Small differences across four variants and two allowances do not prove that one encoding is best, and these are further development results from the same sample.

## Saved evidence

[Protocol](ordinal_study_protocol.json) · [Provenance](ordinal_metadata.json) · [Outer predictions](ordinal_oof_predictions.csv) · [Outer fold results](ordinal_cv_folds.csv) · [Inner cutoff results](ordinal_inner_results.csv) · [Pooled and paired summaries](ordinal_summary.csv) · [Group errors](ordinal_group_errors.csv) · [Calibration bins](ordinal_calibration.csv) · [Level default rates](ordinal_level_rates.csv)

```bash
python -m src.studies.compare_ordinal_encoding --review-date 2026-11-22
```
