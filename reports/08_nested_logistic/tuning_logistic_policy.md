# Nested logistic settings and cutoff study

Study date: 2026-11-20

I compared a small, declared set of logistic settings to see whether I could detect more defaults while controlling false flags. I used only the development split. I kept the live app, its saved model and its current cutoff unchanged.

## Method

I used 5 shuffled stratified outer folds with seed 42. Within each outer training set, I used 3 shuffled stratified inner folds with seed 42 plus the outer fold number. I fitted imputation, scaling and the logistic model separately on each fitting fold.

I compared C values of 0.1, 1 and 10, each with the original features or the original features plus log1p of the two income ratios. The extra terms allow a diminishing relationship with log-odds. I retained the original ratios and all other established inputs. Class weighting stayed off. IDs, labels and the five audit attributes were excluded from prediction inputs.

For each candidate, I chose its cutoff using pooled inner held-out scores, keeping tied scores together and allowing at most floor(5% of inner non-defaults) false flags. I selected the candidate that detected the most inner defaults; ties favoured fewer false flags, higher average precision, original features, then smaller C. The fixed comparator used C=1 and original features, with its own cutoff chosen on the same inner folds and allowance.

I refitted each selected candidate and comparator on the outer training rows, then applied their already chosen cutoffs to the outer validation rows. I did not retune using outer labels. Each application therefore has one outer held-out prediction per strategy. There is no full-development refit or saved tuned model.

## Outer held-out results

The pooled counts apply fold-specific cutoffs fixed by the inner studies. They are not results from one universal final cutoff.

| Result | Fixed logistic with inner cutoff | Selected settings with inner cutoff |
| --- | ---: | ---: |
| False flags | 175 | 176 |
| Detected defaults | 474 | 475 |
| Missed defaults | 752 | 751 |
| Correctly unflagged non-defaults | 3399 | 3398 |
| Precision | 0.7304 | 0.7296 |
| Default recall | 0.3866 | 0.3874 |
| False-positive rate | 0.0490 | 0.0492 |
| Average precision | 0.6498 | 0.6504 |
| Brier score | 0.1358 | 0.1358 |

Compared with the fixed logistic strategy, the selected strategy produced +1 false flags and +1 detected defaults. I consider these changes together rather than claiming an improvement from either count alone.

## Settings chosen inside each outer fold

| Outer fold | Feature variant | C | Inner-selected cutoff | Outer false flags | Outer detected defaults |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | original_ratios | 10 | 0.5623990036 | 43 | 95 |
| 2 | original_ratios | 10 | 0.5709780856 | 35 | 90 |
| 3 | original_ratios | 1 | 0.5751032330 | 29 | 90 |
| 4 | original_ratios | 1 | 0.5534580058 | 29 | 96 |
| 5 | original_ratios_plus_log1p_ratios | 1 | 0.5547189470 | 40 | 104 |

## Limits and next decision

The five per cent allowance remains a prototype discussion target, not an agreed lending cost, tutor requirement or guaranteed error rate on unseen applicants. An inner cap can be exceeded on outer validation rows. Earlier exploration used this same development sample, so these outer results are further development evidence, rather than a pristine final test or proof that the selected strategy will improve the app.

I retained separate group counts for all five audit attributes, including exact recorded ages. Some groups are small. These are descriptive counts, not causal findings or proof of fairness; lower overall false flags do not establish equal treatment. Calibration bins and Brier scores describe the outer scores; I have not fitted a probability calibrator. Human review remains a proposal without measured reviewer outcomes.

I still need to justify the acceptable error balance, final model and common app cutoff before evaluating the reserved 1,200-row test split. Any later model change would also need new explanation references and a review of the applicant notice. This study does not apply a new model or policy to the live app.

## Saved evidence

[Outer predictions](tuning_oof_predictions.csv) · [Outer fold results](tuning_cv_folds.csv) · [Inner candidates](tuning_inner_candidates.csv) · [Group errors](tuning_group_errors.csv) · [Calibration bins](tuning_calibration.csv) · [Protocol and provenance](tuning_metadata.json)

```bash
python -m src.studies.tune_logistic_policy
```
