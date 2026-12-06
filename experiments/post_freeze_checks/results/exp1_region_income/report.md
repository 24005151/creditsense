# Experiment 1: region-adjusted income

Plan fixed before fitting: compare the selected model with two ways of adjusting income for region, plus an income-by-region pair model as a reference for how much signal exists.

Averages over the fold splits listed; changes are against the baseline on the same splits. 'better' counts the splits where the model beat the baseline (lower is better for Brier). Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). The two gaps are false-flag rate differences in percentage points on the project folds.

| model | auc | ap | brier | defaults caught | auc change | ap change | brier change | caught change | splits | auc better | ap better | brier better | gap female minus male project folds | gap renting minus mortgage project folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 0.0000 | 0.0 | 6 | 0 | 0 | 0 | 2.95 | 8.31 |
| add_relative_income | 0.8387 | 0.6810 | 0.1296 | 525.3 | 0.0010 | 0.0017 | -0.0004 | 5.7 | 6 | 6 | 6 | 6 | 3.18 | 8.16 |
| replace_income_with_relative | 0.8384 | 0.6804 | 0.1297 | 527.2 | 0.0007 | 0.0011 | -0.0002 | 7.5 | 6 | 6 | 6 | 6 | 3.29 | 8.23 |
| income_x_region_pairs | 0.8377 | 0.6795 | 0.1300 | 519.7 | 0.0000 | 0.0001 | -0.0000 | 0.0 | 6 | 4 | 3 | 3 | 3.07 | 8.31 |

- **baseline**: The selected model, unchanged.
- **add_relative_income**: Adds income / regional median as one extra input, constrained to lower risk as it rises.
- **replace_income_with_relative**: Income itself becomes income / regional median; the three ratios still use own income.
- **income_x_region_pairs**: Reference only: nine income-by-region pair terms. Breaks the one-input-per-term constraint.

## Regional median income in the development rows

| region | applicants | median_income |
|---|---|---|
| North East | 279 | 30430 |
| North West | 610 | 30990 |
| Yorkshire | 441 | 31920 |
| Midlands | 683 | 31950 |
| Northern Ireland | 98 | 32150 |
| South West | 425 | 32160 |
| Wales | 240 | 32790 |
| Scotland | 435 | 32910 |
| South East | 784 | 33985 |
| London | 805 | 40010 |

Northern Ireland has the fewest applicants, so its median is the least certain.

_Development data only. The reserved test set was not used._
