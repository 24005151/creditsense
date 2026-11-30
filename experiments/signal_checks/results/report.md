# Separate housing rules and a scan for missed signal

Review date: 2026-11-27

Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed and the reserved split was not read. Cut-offs found here are chosen and scored on the same records, so they are development findings. The scans are diagnostics: I adopt nothing from them, and anything they point to needs its own declared test on fresh folds.

## Separate cut-offs for renters and everyone else

The false-flag cap is 5% of the development non-defaults. Housing status is one of the five attributes the data dictionary marks as protected, so a cut-off that depends on it would use a marked attribute directly in the decision.

| Option | Renters cut-off | Others cut-off | Defaults caught | False flags | Renters FPR | Others FPR | Renter defaults approved | Other defaults approved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one cut-off (frozen) | 0.5500 | 0.5500 | 511 | 178 | 9.77% | 1.74% | 384 | 331 |
| separate cut-offs, most defaults caught | 0.5271 | 0.6051 | 536 | 178 | 10.74% | 1.08% | 351 | 339 |
| separate cut-offs, equal false-positive rate | 0.6523 | 0.3947 | 470 | 178 | 4.99% | 4.97% | 487 | 269 |

## Cashflow rule threshold by housing group (frozen model cut-off)

The last two columns give what the model alone would do with the same budget: the defaults it catches at the same number of false flags, and the false flags it needs to catch the same number of defaults.

| Option | Defaults caught | False flags | FPR | Renters FPR | Others FPR | Model alone, same false flags: defaults caught | Model alone, same defaults caught: false flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rule at 1.0 for renters, 1.0 for others | 810 | 704 | 19.70% | 38.88% | 6.71% | 879 | 544 |
| rule at 1.5 for renters, 1.0 for others | 585 | 336 | 9.40% | 13.37% | 6.71% | 676 | 233 |
| rule at none for renters, 1.0 for others | 554 | 284 | 7.95% | 9.77% | 6.71% | 640 | 204 |
| rule at none for renters, none for others | 511 | 178 | 4.98% | 9.77% | 1.74% | 511 | 175 |

At the same 704 false flags, lowering the model's own cut-off catches 879 defaults against 810 for the model with the rule, and the model alone reaches 810 defaults with 544 false flags instead of 704. The rule is an affordability policy and not an accuracy gain. The model-alone cut-off is chosen on the same records it is scored on, so treat the gap as development evidence.

In the last row the model alone reaches its 511 defaults with 3 fewer false flags than the frozen cut-off uses, because that many non-defaults score between the last default it catches and the frozen cut-off.

## Is the model calibrated within each housing group?

Observed against predicted default rate by housing status and score band; z is the excess defaults divided by their standard deviation.

| Group and score band | Applicants | Observed | Predicted | z |
| --- | ---: | ---: | ---: | ---: |
| Living with family | [0.0, 0.2) | 409 | 10.0% | 9.5% | +0.37 |
| Living with family | [0.2, 0.4) | 153 | 35.9% | 28.7% | +1.99 |
| Living with family | [0.4, 0.55) | 54 | 53.7% | 46.4% | +1.09 |
| Living with family | [0.55, 0.7) | 19 | 42.1% | 61.6% | -1.75 |
| Living with family | [0.7, 1.0) | 26 | 92.3% | 80.4% | +1.55 |
| Mortgage | [0.0, 0.2) | 1099 | 6.6% | 7.9% | -1.56 |
| Mortgage | [0.2, 0.4) | 207 | 25.6% | 28.0% | -0.77 |
| Mortgage | [0.4, 0.55) | 56 | 42.9% | 46.7% | -0.58 |
| Mortgage | [0.55, 0.7) | 25 | 48.0% | 62.2% | -1.47 |
| Mortgage | [0.7, 1.0) | 25 | 80.0% | 80.7% | -0.09 |
| Owner | [0.0, 0.2) | 359 | 7.8% | 7.5% | +0.22 |
| Owner | [0.2, 0.4) | 75 | 30.7% | 28.0% | +0.52 |
| Owner | [0.4, 0.55) | 13 | 38.5% | 46.2% | -0.56 |
| Owner | [0.55, 0.7) | 8 | 25.0% | 61.0% | -2.10 |
| Owner | [0.7, 1.0) | 3 | 100.0% | 80.7% | +0.86 |
| Renting | [0.0, 0.2) | 874 | 10.3% | 10.3% | +0.04 |
| Renting | [0.2, 0.4) | 509 | 26.5% | 29.6% | -1.52 |
| Renting | [0.4, 0.55) | 304 | 52.3% | 47.1% | +1.84 |
| Renting | [0.55, 0.7) | 263 | 66.2% | 62.9% | +1.10 |
| Renting | [0.7, 1.0) | 319 | 84.0% | 81.4% | +1.24 |

## Residual scan, one input at a time

114 groups across 20 inputs. Groups with |z| of 3.5 or more: 0. By chance alone I would expect about 0.1.

| Input | Group | Applicants | Observed | Predicted | z |
| --- | --- | ---: | ---: | ---: | ---: |
| annual_income_gbp | (57341.25, 171520.0] | 600 | 5.7% | 8.1% | -2.32 |
| annual_income_gbp | (23387.5, 28406.25] | 600 | 34.8% | 31.4% | +2.11 |
| credit_history | All paid on time | 1383 | 17.1% | 18.8% | -1.90 |
| annual_income_gbp | (33350.0, 38820.0] | 597 | 24.0% | 21.3% | +1.76 |
| loan_amount_gbp | (799.999, 3200.0] | 610 | 28.2% | 30.8% | -1.67 |
| checking_account_status | No account | 475 | 20.6% | 23.2% | -1.58 |
| num_late_payments_24m | (3.0, 8.0] | 369 | 51.5% | 48.1% | +1.56 |
| loan_amount_gbp | (22400.0, 45000.0] | 597 | 14.6% | 16.6% | -1.50 |

## Residual scan, pairs of inputs and ratios

5088 cells of at least 80 applicants across 378 pairs. Cells with |z| of 4.5 or more: 2. By chance alone I would expect about 0.03.

| Pair | Cell | Applicants | Observed | Predicted | z |
| --- | --- | ---: | ---: | ---: | ---: |
| loan_amount_gbp x monthly_surplus_gbp | (9300.0, 16000.0] | (-2656.668, -130.0] | 306 | 68.6% | 56.8% | +4.62 |
| loan_amount_gbp x cost_ratio | (9300.0, 16000.0] | (1.064, 4.826] | 302 | 68.5% | 56.9% | +4.53 |
| annual_income_gbp x cost_ratio | (33350.0, 45842.5] | (1.064, 4.826] | 133 | 66.9% | 49.8% | +4.30 |
| employment_status x cost_ratio | Permanent | (1.064, 4.826] | 671 | 59.5% | 52.4% | +4.10 |
| loan_to_income x cost_ratio | (0.453, 0.823] | (1.064, 4.826] | 404 | 66.3% | 57.5% | +4.04 |
| employment_status x monthly_surplus_gbp | Permanent | (-2656.668, -130.0] | 691 | 58.3% | 51.4% | +4.04 |
| loan_to_income x monthly_surplus_gbp | (0.453, 0.823] | (-2656.668, -130.0] | 405 | 65.2% | 56.6% | +3.96 |
| monthly_expenses_gbp x num_late_payments_24m | (199.999, 1520.0] | (2.0, 8.0] | 274 | 50.0% | 40.6% | +3.77 |
| annual_income_gbp x monthly_surplus_gbp | (33350.0, 45842.5] | (-2656.668, -130.0] | 154 | 60.4% | 46.9% | +3.70 |
| num_late_payments_24m x loan_amount_gbp | (-0.001, 1.0] | (799.999, 5000.0] | 614 | 15.0% | 20.2% | -3.69 |

## Ratios built from existing inputs: correlation with the model's errors

A ratio the model had fully used would show no correlation with its out-of-fold errors. I flag |z| of 3.1 or more. The error is the observed outcome (1 for a default, 0 otherwise) minus the model's predicted probability, so a positive correlation means the model under-predicts defaults as the ratio rises and a negative one means it over-predicts.

- loan_to_income: loan amount divided by annual income
- cost_ratio: (monthly expenses plus the new monthly repayment) divided by monthly income; 1.0 or more means costs and the repayment use all of the income
- monthly_surplus_gbp: monthly income minus monthly expenses minus the new monthly repayment; negative means a monthly shortfall
- savings_to_loan: savings balance divided by loan amount
- debt_to_loan: existing debt divided by loan amount
- expenses_per_dependant: monthly expenses divided by one plus the number of dependants
- income_per_dependant: annual income divided by one plus the number of dependants
- late_payments_per_credit_line: late payments in 24 months divided by one plus the number of existing credit lines

| Ratio | Applicants | Spearman with residual | z |
| --- | ---: | ---: | ---: |
| loan_to_income | 4800 | -0.0416 | -2.88 |
| cost_ratio | 4800 | -0.0777 | -5.39 |
| monthly_surplus_gbp | 4800 | +0.0797 | +5.52 |
| savings_to_loan | 4589 | +0.0329 | +2.23 |
| debt_to_loan | 4800 | -0.0608 | -4.21 |
| expenses_per_dependant | 4800 | +0.0534 | +3.70 |
| income_per_dependant | 4800 | +0.0620 | +4.30 |
| late_payments_per_credit_line | 4800 | -0.0486 | -3.36 |

## Is the step at a cost ratio of 1.0 already in the model?

| Cost ratio band | Applicants | Observed | Predicted | z |
| --- | ---: | ---: | ---: | ---: |
| [0.0, 0.5) | 252 | 11.9% | 8.2% | +2.25 |
| [0.5, 0.7) | 1171 | 11.3% | 10.5% | +0.98 |
| [0.7, 0.85) | 1100 | 12.5% | 14.1% | -1.58 |
| [0.85, 1.0) | 817 | 18.0% | 20.9% | -2.19 |
| [1.0, 1.15) | 581 | 41.0% | 39.4% | +0.85 |
| [1.15, 1.5) | 593 | 62.2% | 56.3% | +3.22 |
| [1.5, inf) | 286 | 60.1% | 64.7% | -1.76 |

## What the missing signal would be worth

A small logistic correction on the model's own out-of-fold log-odds, fitted on four folds and scored on the fifth. It estimates the value of a signal; it is not a new model and nothing is adopted. Pooled average precision over all 4,800 out-of-fold scores. Caught at 5% and 1% are the defaults caught within those false-flag caps.

| Added to the model | Average precision | Change | Folds higher | ROC AUC | Brier | Log loss | Caught at 5% | Caught at 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| the model as it is | 0.6788 | +0.0000 | 0/5 | 0.8377 | 0.13002 | 0.4117 | 511 | 225 |
| cost ratio only | 0.6779 | -0.0009 | 1/5 | 0.8375 | 0.13017 | 0.4121 | 514 | 222 |
| cost ratio and monthly surplus | 0.6827 | +0.0038 | 4/5 | 0.8407 | 0.12875 | 0.4089 | 527 | 217 |
| the four other flagged ratios | 0.6769 | -0.0019 | 2/5 | 0.8371 | 0.13034 | 0.4125 | 521 | 216 |
| all eight ratios | 0.6817 | +0.0029 | 4/5 | 0.8403 | 0.12899 | 0.4095 | 533 | 229 |
| housing status (protected, counterfactual only) | 0.6790 | +0.0002 | 4/5 | 0.8377 | 0.12993 | 0.4116 | 521 | 217 |
| housing status and all eight ratios | 0.6821 | +0.0032 | 4/5 | 0.8403 | 0.12881 | 0.4094 | 537 | 218 |

How to read this table. The eight ratios were fixed before the scans ran, so 'all eight ratios' is not a selection from the scan results. 'Cost ratio and monthly surplus' and 'the four other flagged ratios' were picked because of how those ratios did in the ratio check, so their rows are not clean tests, and the whole stacked check was added after the first scan results (protocol.json records this). The counts caught at 5% and 1% move by chance: adding housing status changes average precision by +0.0002 yet moves the count caught at 5% from 511 to 521, so a change of that size in those two columns is not evidence of improvement.

## Data consistency checks

| Check | Records | Default rate | Default rate of everyone else | Flagged by the model at the frozen cut-off |
| --- | ---: | ---: | ---: | ---: |
| duplicate application ids | 0 | n/a | 25.5% | 0 |
| job tenure longer than working life from age 16 | 0 | n/a | 25.5% | 0 |
| years at address greater than age | 0 | n/a | 25.5% | 0 |
| no savings account but a positive balance | 0 | n/a | 25.5% | 0 |
| declared expenses above gross monthly income | 902 | 59.4% | 17.7% | 494 |
| loan above five times annual income | 0 | n/a | 25.5% | 0 |
| non-positive income, expenses or loan | 0 | n/a | 25.5% | 0 |
| missing years at address | 142 | 26.1% | 25.5% | 21 |
| missing savings balance | 211 | 24.2% | 25.6% | 23 |

902 records declare expenses above gross monthly income. 59.4% of them defaulted against 17.7% of everyone else, and the model flags 494 of them at the frozen cut-off. A default rate that far above the rest means these records carry information, so I treat them as genuine affordability stress and not as data errors.
