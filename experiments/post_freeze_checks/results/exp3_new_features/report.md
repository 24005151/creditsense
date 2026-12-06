# Experiment 3: new features from existing columns

Each feature is added to the selected model and fitted with the same settings and direction rules.

Averages over the fold splits listed; changes are against the baseline on the same splits. 'better' counts the splits where the model beat the baseline (lower is better for Brier). Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). The two gaps are false-flag rate differences in percentage points on the project folds.

| model | auc | ap | brier | defaults caught | auc change | ap change | brier change | caught change | splits | auc better | ap better | brier better | gap female minus male project folds | gap renting minus mortgage project folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 0.0000 | 0.0 | 6 | 0 | 0 | 0 | 2.95 | 8.31 |
| add residual_monthly_income | 0.8387 | 0.6761 | 0.1302 | 507.3 | 0.0010 | -0.0032 | 0.0002 | -12.3 | 6 | 5 | 0 | 1 | 2.39 | 8.82 |
| add total_debt_to_income | 0.8369 | 0.6779 | 0.1304 | 524.7 | -0.0008 | -0.0014 | 0.0004 | 5.0 | 6 | 0 | 1 | 0 | 2.95 | 8.38 |
| add loan_to_income | 0.8362 | 0.6774 | 0.1306 | 518.7 | -0.0015 | -0.0019 | 0.0006 | -1.0 | 6 | 0 | 0 | 0 | 2.95 | 8.01 |
| add savings_months_cover | 0.8375 | 0.6792 | 0.1301 | 519.8 | -0.0002 | -0.0002 | 0.0001 | 0.2 | 6 | 2 | 3 | 1 | 3.18 | 8.01 |
| add savings_to_loan | 0.8375 | 0.6793 | 0.1300 | 519.3 | -0.0002 | -0.0001 | 0.0000 | -0.3 | 6 | 1 | 3 | 1 | 3.18 | 8.16 |
| add late_per_credit_line | 0.8372 | 0.6788 | 0.1301 | 525.8 | -0.0005 | -0.0005 | 0.0001 | 6.2 | 6 | 0 | 1 | 0 | 2.62 | 7.94 |
| add all six | 0.8362 | 0.6733 | 0.1310 | 506.5 | -0.0015 | -0.0060 | 0.0010 | -13.2 | 6 | 0 | 0 | 0 | 2.62 | 8.45 |
| add outgoings_to_income | 0.8384 | 0.6807 | 0.1298 | 515.7 | 0.0007 | 0.0013 | -0.0001 | -4.0 | 6 | 6 | 6 | 5 | 2.39 | 8.39 |
| 10 automatic pairs (reference) | 0.8427 | 0.6907 | 0.1276 | 539.8 | 0.0049 | 0.0114 | -0.0024 | 20.2 | 6 | 6 | 6 | 6 | 2.73 | 7.93 |

- **baseline**: The selected model, unchanged.
- **add residual_monthly_income**: Monthly income minus expenses minus the new repayment (GBP left over).
- **add total_debt_to_income**: (Existing debt + new loan) / annual income.
- **add loan_to_income**: New loan / annual income.
- **add savings_months_cover**: Savings / monthly expenses (months of outgoings covered).
- **add savings_to_loan**: Savings / new loan.
- **add late_per_credit_line**: Late payments / open credit lines (at least 1).
- **add all six**: All six planned features together.
- **add outgoings_to_income**: (Expenses + new repayment) / monthly income. Added AFTER seeing the pair results.
- **10 automatic pairs (reference)**: Reference only: breaks the one-input-per-term constraint.

## Pairs chosen by the reference model (fitted on all 4,800 development rows)

- expenses_to_monthly_income x repayment_to_monthly_income (importance 0.094)
- loan_amount_gbp x expenses_to_monthly_income (importance 0.059)
- months_in_current_job x expenses_to_monthly_income (importance 0.046)
- monthly_expenses_gbp x credit_history_Past delays (importance 0.042)
- existing_debt_gbp x repayment_to_monthly_income (importance 0.040)
- annual_income_gbp x repayment_to_monthly_income (importance 0.039)
- monthly_expenses_gbp x num_late_payments_24m (importance 0.038)
- monthly_expenses_gbp x expenses_to_monthly_income (importance 0.035)
- annual_income_gbp x expenses_to_monthly_income (importance 0.032)
- years_at_current_address x loan_amount_gbp (importance 0.030)

_Development data only. The reserved test set was not used._
