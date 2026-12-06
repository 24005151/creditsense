# Experiment 2: feature removal

Part B, the fair test, is in the main table: the weakest inputs were chosen inside each fold from its training part, so the held-out rows never influenced which inputs were dropped. Counts in the notes are out of all fold fits.

Averages over the fold splits listed; changes are against the baseline on the same splits. 'better' counts the splits where the model beat the baseline (lower is better for Brier). Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). The two gaps are false-flag rate differences in percentage points on the project folds.

| model | auc | ap | brier | defaults caught | auc change | ap change | brier change | caught change | splits | auc better | ap better | brier better | gap female minus male project folds | gap renting minus mortgage project folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 0.0000 | 0.0 | 6 | 0 | 0 | 0 | 2.95 | 8.31 |
| drop_weakest_3 | 0.8381 | 0.6795 | 0.1299 | 519.5 | 0.0004 | 0.0002 | -0.0001 | -0.2 | 6 | 5 | 4 | 4 | 2.95 | 8.38 |
| drop_weakest_5 | 0.8374 | 0.6778 | 0.1302 | 518.7 | -0.0003 | -0.0015 | 0.0002 | -1.0 | 6 | 1 | 1 | 1 | 2.84 | 8.60 |
| drop_weakest_8 | 0.8370 | 0.6750 | 0.1307 | 508.0 | -0.0007 | -0.0043 | 0.0007 | -11.7 | 6 | 0 | 0 | 0 | 2.62 | 9.12 |

- **baseline**: The selected model, unchanged.
- **drop_weakest_3**: Most often dropped: num_existing_credit_lines (30), years_at_current_address (28), application_channel (12), monthly_expenses_gbp (8), num_dependents (7), has_guarantor (5)
- **drop_weakest_5**: Most often dropped: num_existing_credit_lines (30), years_at_current_address (30), num_dependents (23), application_channel (21), has_guarantor (19), monthly_expenses_gbp (14)
- **drop_weakest_8**: Most often dropped: num_existing_credit_lines (30), num_dependents (30), years_at_current_address (30), has_guarantor (30), application_channel (29), previous_application_declined (25)

## Part A: one input removed at a time (project folds only, descriptive)

| model | auc | ap | brier | auc_change | ap_change | brier_change | caught_change |
|---|---|---|---|---|---|---|---|
| without years_at_current_address | 0.8384 | 0.6795 | 0.1299 | 0.0007 | 0.0007 | -0.0002 | -1.0 |
| without existing_debt_gbp | 0.8382 | 0.6794 | 0.1298 | 0.0005 | 0.0006 | -0.0002 | 7.0 |
| without monthly_expenses_gbp | 0.8381 | 0.6780 | 0.1301 | 0.0004 | -0.0008 | 0.0001 | 7.0 |
| without application_channel | 0.8380 | 0.6795 | 0.1299 | 0.0003 | 0.0007 | -0.0002 | 0.0 |
| without region | 0.8380 | 0.6796 | 0.1298 | 0.0003 | 0.0008 | -0.0002 | 16.0 |
| without loan_purpose | 0.8379 | 0.6787 | 0.1299 | 0.0002 | -0.0001 | -0.0001 | 19.0 |
| without num_existing_credit_lines | 0.8379 | 0.6785 | 0.1300 | 0.0002 | -0.0003 | 0.0000 | -1.0 |
| without num_dependents | 0.8379 | 0.6792 | 0.1299 | 0.0002 | 0.0004 | -0.0001 | 25.0 |
| without savings_balance_gbp | 0.8379 | 0.6780 | 0.1300 | 0.0002 | -0.0008 | -0.0001 | 2.0 |
| without has_savings_account | 0.8378 | 0.6794 | 0.1299 | 0.0001 | 0.0006 | -0.0001 | 11.0 |
| baseline | 0.8377 | 0.6788 | 0.1300 | 0.0000 | 0.0000 | 0.0000 | 0.0 |
| without employment_status | 0.8376 | 0.6782 | 0.1300 | -0.0001 | -0.0006 | -0.0001 | -1.0 |
| without has_guarantor | 0.8374 | 0.6777 | 0.1303 | -0.0003 | -0.0011 | 0.0002 | 5.0 |
| without checking_account_status | 0.8373 | 0.6760 | 0.1304 | -0.0004 | -0.0028 | 0.0004 | 9.0 |
| without loan_amount_gbp | 0.8371 | 0.6754 | 0.1305 | -0.0006 | -0.0034 | 0.0005 | -5.0 |
| without loan_term_months | 0.8370 | 0.6771 | 0.1303 | -0.0006 | -0.0017 | 0.0003 | 8.0 |
| without previous_application_declined | 0.8370 | 0.6757 | 0.1304 | -0.0007 | -0.0031 | 0.0004 | -3.0 |
| without months_in_current_job | 0.8368 | 0.6777 | 0.1302 | -0.0009 | -0.0011 | 0.0002 | 6.0 |
| without debt_to_annual_income | 0.8363 | 0.6760 | 0.1307 | -0.0014 | -0.0028 | 0.0007 | 7.0 |
| without repayment_to_monthly_income | 0.8356 | 0.6761 | 0.1306 | -0.0021 | -0.0027 | 0.0006 | 17.0 |
| without num_late_payments_24m | 0.8346 | 0.6721 | 0.1314 | -0.0031 | -0.0067 | 0.0014 | 4.0 |
| without credit_history | 0.8341 | 0.6747 | 0.1312 | -0.0036 | -0.0041 | 0.0011 | 9.0 |
| without annual_income_gbp | 0.8339 | 0.6737 | 0.1312 | -0.0038 | -0.0051 | 0.0011 | 13.0 |
| without expenses_to_monthly_income | 0.8203 | 0.6466 | 0.1369 | -0.0174 | -0.0322 | 0.0069 | -25.0 |

The defaults-caught count moves a lot with small score changes, so judge by AUC, average precision and Brier score.

## Part C: removing weak proxy inputs, and what it does to the audited gaps

Both inputs add little to accuracy and partly reveal an audit attribute, so removing them might be expected to narrow the gaps. The main housing proxy is the expenses-to-income ratio, which is the model's most valuable input.

| model | auc | ap | brier | defaults_caught | auc_change | ap_change | gap_female_minus_male_project_folds | gap_renting_minus_mortgage_project_folds |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 2.95 | 8.31 |
| without years_at_current_address | 0.8383 | 0.6800 | 0.1298 | 518.2 | 0.0006 | 0.0007 | 3.18 | 8.23 |
| without num_dependents | 0.8380 | 0.6802 | 0.1298 | 529.0 | 0.0003 | 0.0008 | 2.84 | 8.52 |
| without both | 0.8384 | 0.6808 | 0.1297 | 524.2 | 0.0007 | 0.0015 | 2.73 | 8.67 |

_Development data only. The reserved test set was not used._
