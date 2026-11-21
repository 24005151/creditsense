# Savings features and false-flag comparison

Study date: 2026-11-20

I tested four savings treatments to see whether changes to the representation of savings or missing values could improve the error trade-off. I kept the current app, saved model, SHAP reference and provisional cutoff unchanged. I did not use the reserved test split.

## The four variants

- Baseline: the established raw savings term and existing imputation rules.
- Log savings: replace the raw numeric savings term with log1p(savings) after account-holder median imputation in original GBP units.
- Missingness flags: retain the baseline features and add separate 0/1 flags for missing savings and missing address tenure, captured before imputation.
- Log savings and flags: combine those two changes.

The log transform tests a diminishing relationship between savings and log-odds, rather than assuming that each extra pound has the same effect. Logistic regression does not require normally distributed inputs. The flags let the model distinguish an imputed value from a genuinely recorded value near the median. A recorded zero remains zero and is not marked missing. I retained the savings-account input, both income ratios and all other established prediction inputs. The raw application form still has the same 20 inputs. IDs, labels and all five audit attributes remain outside the model. Logistic C stayed at 1 and class weighting stayed off.

## Validation

I used 5 shuffled stratified outer folds with seed 42 and 3 inner folds with seed 42 plus the outer fold number. Each inner fit learned its own savings median, address median and scaling. For each variant, I used pooled inner held-out scores to choose two cutoffs: a primary 5% false-positive allowance and a secondary 2.5% allowance among inner non-defaults. Counts were rounded down and tied scores stayed together.

I refitted each variant once on the outer training rows, then applied both inner-selected cutoffs unchanged to its outer validation scores. I did not retune using outer labels or select a winning variant inside this study. Each applicant has one outer held-out probability per variant. Both cutoff scenarios reuse those same scores. There is no full-development refit or saved replacement model.

## Outer held-out results

These pooled counts combine fold-specific cutoffs chosen inside the inner studies. They do not describe a single final cutoff for the live app. A lower inner allowance is not a guarantee of the same FPR on outer rows or future applicants.

| Inner allowance | Variant | False flags | Detected defaults | Missed defaults | Precision | Recall | FPR | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0% | Baseline | 175 | 474 | 752 | 73.04% | 38.66% | 4.90% | 0.1358 |
| 5.0% | Log savings | 169 | 473 | 753 | 73.68% | 38.58% | 4.73% | 0.1360 |
| 5.0% | Missingness flags | 175 | 475 | 751 | 73.08% | 38.74% | 4.90% | 0.1362 |
| 5.0% | Log savings and flags | 170 | 469 | 757 | 73.40% | 38.25% | 4.76% | 0.1364 |
| 2.5% | Baseline | 83 | 340 | 886 | 80.38% | 27.73% | 2.32% | 0.1358 |
| 2.5% | Log savings | 84 | 339 | 887 | 80.14% | 27.65% | 2.35% | 0.1360 |
| 2.5% | Missingness flags | 84 | 337 | 889 | 80.05% | 27.49% | 2.35% | 0.1362 |
| 2.5% | Log savings and flags | 89 | 340 | 886 | 79.25% | 27.73% | 2.49% | 0.1364 |

![Outer development counts at the two inner false-positive allowances](figures/savings_tradeoff.png)

## Changes against the baseline on the same outer folds

Each difference is variant minus baseline within the same outer fold. The sample standard deviations describe the spread across the folds; they are not confidence intervals or significance tests. Counts pooled across all folds are shown separately from mean fold differences.

| Inner allowance | Variant | Pooled FP change | Pooled detected-default change | Mean fold FPR difference, pp | Mean fold recall difference, pp | Mean fold average-precision difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5.0% | Log savings | -6 | -1 | -0.168 ± 0.388 | -0.081 ± 0.341 | -0.0015 ± 0.0013 |
| 5.0% | Missingness flags | +0 | +1 | +0.000 ± 0.171 | +0.081 ± 0.785 | -0.0017 ± 0.0017 |
| 5.0% | Log savings and flags | -5 | -5 | -0.140 ± 0.370 | -0.408 ± 0.408 | -0.0032 ± 0.0025 |
| 2.5% | Log savings | +1 | -1 | +0.028 ± 0.207 | -0.083 ± 1.236 | -0.0015 ± 0.0013 |
| 2.5% | Missingness flags | +1 | -3 | +0.028 ± 0.117 | -0.245 ± 0.619 | -0.0017 ± 0.0017 |
| 2.5% | Log savings and flags | +6 | +0 | +0.168 ± 0.362 | -0.002 ± 1.704 | -0.0032 ± 0.0025 |

## Interpretation and limits

At the primary allowance, log savings changed the false-flag count by -6 and the detected-default count by -1 compared with the baseline strategy. I consider both errors together.

At the primary allowance, missingness flags changed the false-flag count by +0 and the detected-default count by +1 compared with the baseline strategy. I consider both errors together.

At the primary allowance, log savings and flags changed the false-flag count by -5 and the detected-default count by -5 compared with the baseline strategy. I consider both errors together.

I have not automatically applied a numerical winner to the app. The primary and secondary allowances are exploratory discussion targets, not tutor requirements, agreed business costs or guaranteed rates. Prior development exploration informed these four candidates. The outer results are further development evidence from the same sample, rather than a pristine final test. Comparing several variants and two allowances also limits claims from small differences.

The group table covers all five audit attributes. Age uses fixed bands: under 25, 25–34, 35–44, 45–54, 55–64 and 65 and over. Missing audit values have a separate group. A missingness flag may reflect a data-collection process that changes over time or acts as a proxy for an audit attribute. Some groups are small; descriptive differences do not establish causal fairness or legal compliance. I have not added confidence intervals or adjusted for multiple comparisons in these secondary group tables.

Calibration bins, average precision and Brier scores describe the outer probabilities. I have not fitted a probability calibrator. Fewer false flags alone do not establish a better model if more defaults are missed. Human review remains a proposal without measured reviewer outcomes.

I still need to justify the final model, acceptable error balance and common app cutoff before the reserved test evaluation. A future replacement would need its own matching SHAP reference, explanation grouping, applicant reasons and policy checks. This study leaves those artifacts unchanged.

## Saved evidence

[Protocol](savings_study_protocol.json) · [Provenance](savings_metadata.json) · [Outer predictions](savings_oof_predictions.csv) · [Outer fold results](savings_cv_folds.csv) · [Inner cutoff results](savings_inner_results.csv) · [Pooled and paired summaries](savings_summary.csv) · [Group errors](savings_group_errors.csv) · [Calibration bins](savings_calibration.csv)

```bash
python -m src.studies.compare_savings_features --review-date 2026-11-20
```
