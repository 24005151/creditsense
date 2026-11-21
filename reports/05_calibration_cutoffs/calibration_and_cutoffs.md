# Calibration, cutoffs and fairness

I pooled 4,800 held-out fold predictions from the class-weighting comparison. Each applicant has a score from a model fitted without that applicant. Both models use the same folds and keep the two income ratios.

## Calibration

The observed default rate is 25.54%. The chart groups scores into ten equal-width bins and compares each bin's mean prediction with its observed default rate. The bin counts show how much data each point represents.

![Calibration of unweighted and balanced logistic regression](figures/validation_calibration.png)

| Variant | Mean predicted probability | Observed default rate | Pooled Brier score |
| --- | ---: | ---: | ---: |
| Unweighted | 25.53% | 25.54% | 0.1358 |
| Balanced | 41.91% | 25.54% | 0.1711 |

In the 30–40% bin, the unweighted mean score is 34.79% with an observed default rate of 35.00%. The balanced mean is 34.95% with an observed rate of 14.86%.

## Comparison at a common false-flag budget

The reference budget comes from unweighted logistic regression at the provisional 0.5 cutoff. The 5% and 10% budgets are fractions of the observed non-defaults, rounded down to whole counts. A score at or above its cutoff triggers a default flag. The fitted cutoffs use the lowest observed score above the first excluded non-default score. Scores tied at that excluded value stay together, so an actual count can fall below the cap.

| Scenario | Variant | Cutoff | False-flag cap | False flags | Overall FPR | Detected defaults | Missed defaults | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% cap | Unweighted | 0.5575354620 | 178 | 178 | 4.98% | 476 | 750 | 38.83% |
| 5% cap | Balanced | 0.7761467565 | 178 | 178 | 4.98% | 474 | 752 | 38.66% |
| Reference cap | Unweighted | 0.5000000000 | 246 | 246 | 6.88% | 564 | 662 | 46.00% |
| Reference cap | Balanced | 0.7380552996 | 246 | 246 | 6.88% | 551 | 675 | 44.94% |
| 10% cap | Unweighted | 0.4429428080 | 357 | 357 | 9.99% | 645 | 581 | 52.61% |
| 10% cap | Balanced | 0.6943739753 | 357 | 357 | 9.99% | 631 | 595 | 51.47% |

## Group errors at the candidate cutoffs

I group predictions by sex for this audit. Each false-positive rate uses the group's observed non-defaults as its denominator. Each false-negative rate uses the group's observed defaults. The cutoffs apply to all applicants within each variant. The ranges in parentheses are 95% Wilson intervals. [Wilson score method](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

| Scenario | Variant | Sex | Applicants | False flags / non-defaults | FPR (95% interval) | Missed defaults / defaults | FNR (95% interval) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5% cap | Unweighted | Female | 2335 | 119 / 1700 | 7.00% (5.88% to 8.31%) | 381 / 635 | 60.00% (56.14% to 63.74%) |
| 5% cap | Unweighted | Male | 2465 | 59 / 1874 | 3.15% (2.45% to 4.04%) | 369 / 591 | 62.44% (58.46% to 66.25%) |
| 5% cap | Balanced | Female | 2335 | 115 / 1700 | 6.76% (5.67% to 8.06%) | 381 / 635 | 60.00% (56.14% to 63.74%) |
| 5% cap | Balanced | Male | 2465 | 63 / 1874 | 3.36% (2.64% to 4.28%) | 371 / 591 | 62.77% (58.81% to 66.58%) |
| Reference cap | Unweighted | Female | 2335 | 149 / 1700 | 8.76% (7.51% to 10.20%) | 337 / 635 | 53.07% (49.18% to 56.92%) |
| Reference cap | Unweighted | Male | 2465 | 97 / 1874 | 5.18% (4.26% to 6.27%) | 325 / 591 | 54.99% (50.96% to 58.96%) |
| Reference cap | Balanced | Female | 2335 | 153 / 1700 | 9.00% (7.73% to 10.45%) | 342 / 635 | 53.86% (49.97% to 57.70%) |
| Reference cap | Balanced | Male | 2465 | 93 / 1874 | 4.96% (4.07% to 6.04%) | 333 / 591 | 56.35% (52.32% to 60.29%) |
| 10% cap | Unweighted | Female | 2335 | 205 / 1700 | 12.06% (10.60% to 13.69%) | 296 / 635 | 46.61% (42.77% to 50.50%) |
| 10% cap | Unweighted | Male | 2465 | 152 / 1874 | 8.11% (6.96% to 9.43%) | 285 / 591 | 48.22% (44.22% to 52.25%) |
| 10% cap | Balanced | Female | 2335 | 206 / 1700 | 12.12% (10.65% to 13.75%) | 306 / 635 | 48.19% (44.33% to 52.07%) |
| 10% cap | Balanced | Male | 2465 | 151 / 1874 | 8.06% (6.91% to 9.38%) | 289 / 591 | 48.90% (44.89% to 52.92%) |

## Differences between groups

I calculate each gap as the Female rate minus the Male rate in percentage points. Positive values show a higher rate for Female applicants. The ranges use Newcombe's method 10 for differences between two proportions. [Newcombe (1998)](https://pubmed.ncbi.nlm.nih.gov/9595617/)

| Scenario | Variant | FPR gap (95% interval), pp | FNR gap (95% interval), pp |
| --- | --- | ---: | ---: |
| 5% cap | Unweighted | +3.85 (+2.42 to +5.34) | -2.44 (-7.86 to +3.02) |
| 5% cap | Balanced | +3.40 (+1.97 to +4.89) | -2.77 (-8.19 to +2.68) |
| Reference cap | Unweighted | +3.59 (+1.92 to +5.29) | -1.92 (-7.47 to +3.65) |
| Reference cap | Balanced | +4.04 (+2.37 to +5.74) | -2.49 (-8.03 to +3.08) |
| 10% cap | Unweighted | +3.95 (+1.97 to +5.95) | -1.61 (-7.18 to +3.97) |
| 10% cap | Balanced | +4.06 (+2.09 to +6.06) | -0.71 (-6.29 to +4.87) |

These are approximate intervals for individual comparisons, conditional on the saved validation scores and cutoffs. The folds share training rows, and the candidate cutoffs were chosen on these predictions. The intervals describe the variation suggested by the group counts under a binomial approximation. Refit and cutoff-selection uncertainty would need a separate evaluation. I am keeping the final test split reserved until I have fixed the model and cutoff.

## Reproduce

```bash
MPLBACKEND=Agg python -m src.studies.review_validation
```

The CSVs contain the calibration bins and the exact cutoffs with overall and group counts. [Calibration bins](validation_calibration.csv) · [Cutoff and fairness results](validation_cutoffs.csv)
