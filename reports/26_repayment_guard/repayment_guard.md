# Narrow repayment guard: before and after

6 December 2026. I compared three application policies on the same saved out-of-fold scores for the 4,800 development applications. Nothing was fitted or rescored and the reserved split was not opened. [Decision log Entry 57](../../DECISIONS.md) · [Rule protocol from Entry 48](../../experiments/decision_rules/results/report.md)

| Policy | Defaults caught | False flags | Missed defaults | Correct approvals | False-flag rate (95% interval) | Recall | Declines added by the rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen model only | 511 | 178 | 715 | 3396 | 4.98% (4.31% to 5.74%) | 41.68% | 0 |
| Model plus the broad 27 November cash-flow rule (replaced) | 810 | 704 | 416 | 2870 | 19.70% (18.43% to 21.03%) | 66.07% | 825 |
| Model plus the narrow repayment guard (current app) | 511 | 178 | 715 | 3396 | 4.98% (4.31% to 5.74%) | 41.68% | 0 |

## False-flag rate by group

Each rate is false flags over that group's recorded non-defaults.

| Group | Model only | Broad rule (27 Nov) | Narrow guard (now) |
| --- | ---: | ---: | ---: |
| Renting | 141 / 1443 (9.77%) | 561 / 1443 (38.88%) | 141 / 1443 (9.77%) |
| Mortgage | 18 / 1230 (1.46%) | 71 / 1230 (5.77%) | 18 / 1230 (1.46%) |
| Owner | 6 / 397 (1.51%) | 18 / 397 (4.53%) | 6 / 397 (1.51%) |
| Living with family | 13 / 504 (2.58%) | 54 / 504 (10.71%) | 13 / 504 (2.58%) |
| Female | 111 / 1700 (6.53%) | 367 / 1700 (21.59%) | 111 / 1700 (6.53%) |
| Male | 67 / 1874 (3.58%) | 337 / 1874 (17.98%) | 67 / 1874 (3.58%) |

| Gap in percentage points | Model only | Broad rule (27 Nov) | Narrow guard (now) |
| --- | ---: | ---: | ---: |
| Renting minus mortgage | +8.31 | +33.10 | +8.31 |
| Female minus male | +2.95 | +3.61 | +2.95 |

## The case the rule was added for

With the model approving (probability 0.10), £13,000 yearly income asking for £1,000,000 is declined at every term:

- 12 months: Declined (principal_reaches_income, outside_development_range)
- 24 months: Declined (principal_reaches_income, outside_development_range)
- 36 months: Declined (principal_reaches_income, outside_development_range)
- 48 months: Declined (principal_reaches_income, outside_development_range)
- 60 months: Declined (principal_reaches_income, outside_development_range)
- 72 months: Declined (principal_reaches_income, outside_development_range)

## What this check cannot show

On the development data the guard adds no declines, so the app's decisions there equal the model's. That is by construction: the range comes from these same applications, and none of them has principal alone at or above gross monthly income. I cannot measure how the guard behaves on requests outside the range, because there are none to test it on. The reserved results (130 defaults caught, 49 false flags) remain the model-only result; I did not open the reserved split to check whether any of its applications fall outside the range. Passing the guard does not establish affordability: it ignores tax, interest, fees and declared expenses. The renting minus mortgage gap that remains comes from the model and the data (Entry 48), not from the guard.
