# Experiment 5: self-declared fields

Plan fixed before fitting: compare the selected model with versions that leave out the fields the app takes on the applicant's word, one at a time, the three a lender would look up, and all five.

Averages over the fold splits listed; changes are against the baseline on the same splits. 'better' counts the splits where the model beat the baseline (lower is better for Brier). Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). The two gaps are false-flag rate differences in percentage points on the project folds.

| model | auc | ap | brier | defaults caught | auc change | ap change | brier change | caught change | splits | auc better | ap better | brier better | gap female minus male project folds | gap renting minus mortgage project folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 0.0000 | 0.0 | 6 | 0 | 0 | 0 | 2.95 | 8.31 |
| without credit_history | 0.8345 | 0.6759 | 0.1310 | 524.5 | -0.0032 | -0.0035 | 0.0010 | 4.8 | 6 | 0 | 0 | 0 | 2.39 | 8.91 |
| without checking_account_status | 0.8374 | 0.6768 | 0.1304 | 521.5 | -0.0003 | -0.0026 | 0.0004 | 1.8 | 6 | 0 | 0 | 0 | 3.07 | 8.09 |
| without loan_purpose | 0.8380 | 0.6789 | 0.1299 | 525.8 | 0.0003 | -0.0004 | -0.0001 | 6.2 | 6 | 5 | 1 | 4 | 2.73 | 8.31 |
| without has_guarantor | 0.8374 | 0.6783 | 0.1302 | 523.7 | -0.0003 | -0.0010 | 0.0002 | 4.0 | 6 | 0 | 0 | 0 | 2.73 | 8.17 |
| without previous_application_declined | 0.8374 | 0.6773 | 0.1303 | 510.2 | -0.0004 | -0.0020 | 0.0003 | -9.5 | 6 | 1 | 0 | 0 | 2.95 | 8.45 |
| without the 3 looked-up fields | 0.8337 | 0.6709 | 0.1318 | 527.2 | -0.0040 | -0.0084 | 0.0018 | 7.5 | 6 | 0 | 0 | 0 | 2.17 | 8.17 |
| without all 5 fields | 0.8333 | 0.6695 | 0.1319 | 520.0 | -0.0044 | -0.0099 | 0.0020 | 0.3 | 6 | 0 | 0 | 0 | 1.83 | 8.77 |

- **baseline**: The selected model, unchanged.
- **without the 3 looked-up fields**: Credit history, previous declined application and current account status removed together.
- **without all 5 fields**: All five self-declared fields removed together.

## Range across the fold splits

| model | ap_change_lowest | ap_change_highest | caught_change_lowest | caught_change_highest |
|---|---|---|---|---|
| without credit_history | -0.0042 | -0.0025 | -7 | 18 |
| without checking_account_status | -0.0028 | -0.0020 | -7 | 9 |
| without loan_purpose | -0.0014 | 0.0002 | -1 | 19 |
| without has_guarantor | -0.0012 | -0.0007 | -6 | 10 |
| without previous_application_declined | -0.0031 | -0.0015 | -20 | -3 |
| without the 3 looked-up fields | -0.0097 | -0.0071 | -5 | 23 |
| without all 5 fields | -0.0111 | -0.0085 | -26 | 15 |

## What this shows

Removing the three fields a lender would look up lowered average precision and AUC, and worsened the Brier score, on every fold split. The defaults caught at the 178-false-flag budget move both ways between splits because they depend on one threshold, so the threshold-free measures decide. Loan purpose on its own is within noise. Keeping all five fields is better; the concern that they are self-declared belongs in how the app's inputs would be sourced in real lending, not in removing them from the model.

_Development data only. The reserved test set was not used._
