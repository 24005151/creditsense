# Three checks against the assessment guidance

Review date: 2026-11-27

Saved development out-of-fold scores only. Nothing was refitted, the reserved split was not read and the frozen cut-off was not changed. I adopt nothing from these checks.

## Is the EBM's lead over logistic regression larger than fold-to-fold variation?

Guidance step 4 says to prefer the simpler model if the gap between models is within fold-to-fold variation. The EBM's average precision is 0.6820 with a spread of 0.0223 (sample SD) across the five folds. Each comparison below is paired: both models are scored on the same fold, and the difference is EBM minus the other model.

| Other model | Mean difference | SD of the differences | Folds the EBM is ahead | Difference in each fold |
| --- | ---: | ---: | ---: | --- |
| logistic regression (current features) | +0.0273 | 0.0136 | 5 of 5 | +0.0060 +0.0375 +0.0368 +0.0215 +0.0348 |
| gradient boosting, monotone, with cash-flow features | -0.0039 | 0.0070 | 2 of 5 | -0.0058 +0.0047 -0.0075 +0.0017 -0.0125 |
| random forest, with cash-flow features | -0.0020 | 0.0121 | 2 of 5 | -0.0178 +0.0027 -0.0018 +0.0147 -0.0077 |
| neural network, three-seed ensemble, with cash-flow features | -0.0107 | 0.0078 | 0 of 5 | -0.0165 -0.0145 -0.0179 -0.0014 -0.0030 |

The EBM is ahead of logistic regression by 0.0273 average precision and in 5 of 5 folds, so its lead is not within fold-to-fold variation and the rule to prefer the simpler model does not apply to this pair. The unconstrained models are ahead of the EBM by 0.0020 to 0.0107 average precision, which is the measured ranking cost of the interpretability constraint. The neural-network ensemble, the largest of these, beats the EBM in 5 of 5 folds, but by less than the 0.0223 spread between folds.

## What do the five audit attributes add on top of the EBM's score?

A small logistic correction on the model's own out-of-fold log-odds, fitted on four folds and scored on the fifth. It estimates what the attributes would add if they were allowed in; it is not a refit of the EBM with these inputs. Pooled over all 4,800 out-of-fold scores.

| Added on top of the score | Average precision | Change | Folds higher | ROC AUC change | Brier change | Log loss change | Caught at 5% | Caught at 1% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nothing (the model as it is) | 0.6788 | +0.0000 | 0/5 | +0.0000 | +0.00000 | +0.0000 | 511 | 225 |
| age | 0.6793 | +0.0005 | 3/5 | +0.0013 | -0.00036 | -0.0014 | 516 | 224 |
| sex | 0.6789 | +0.0001 | 1/5 | -0.0001 | +0.00000 | +0.0000 | 511 | 221 |
| marital status | 0.6775 | -0.0013 | 2/5 | -0.0002 | +0.00021 | +0.0004 | 515 | 218 |
| residency status | 0.6787 | -0.0001 | 2/5 | -0.0000 | -0.00007 | -0.0000 | 516 | 223 |
| housing status | 0.6790 | +0.0002 | 4/5 | -0.0000 | -0.00009 | -0.0001 | 521 | 217 |
| all five | 0.6776 | -0.0012 | 2/5 | +0.0002 | -0.00007 | -0.0003 | 520 | 221 |

Adding all five attributes changes average precision by -0.0012 and ROC AUC by +0.0002, and no single attribute changes average precision by more than 0.0013. The count caught at 5% moves by up to 10 defaults here without any matching change in average precision or AUC, so I do not read it as a gain. Leaving the attributes out costs no measurable accuracy on this evidence.

## Does a missing value tell you anything?

| Field | Missing | Default rate when missing | Default rate when present | z | p | Model's predicted rate for the missing group | Calibration z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| savings_balance_gbp | 211 (4.4%) | 24.2% | 25.6% | -0.47 | 0.64 | 22.7% | +0.60 |
| years_at_current_address | 142 (3.0%) | 26.1% | 25.5% | +0.14 | 0.89 | 25.8% | +0.09 |

Applicants with a missing value default at about the same rate as everyone else (p of 0.64 or more for both fields), and the model's predicted rate for each missing group is close to what happened, so the missingness itself carries no signal the model is missing. All 211 of the 211 missing savings balances belong to applicants who have a savings account, so a missing balance is a gap in the record and not the absence of an account.

## Limits

These are development-data checks. The attribute check is an estimate from a correction on the model's score, not a refit, and the paired folds overlap in their training rows, so the spreads describe variation between folds and are not confidence intervals.
