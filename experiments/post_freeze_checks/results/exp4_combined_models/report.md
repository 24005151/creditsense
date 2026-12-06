# Experiment 4: combined changes, each model type

Every model is compared with the selected EBM on the same fold splits.

Averages over the fold splits listed; changes are against the baseline on the same splits. 'better' counts the splits where the model beat the baseline (lower is better for Brier). Defaults caught are at the project's 5% false-flag budget (178 of 3,574 non-defaulters). The two gaps are false-flag rate differences in percentage points on the project folds.

| model | auc | ap | brier | defaults caught | auc change | ap change | brier change | caught change | splits | auc better | ap better | brier better | gap female minus male project folds | gap renting minus mortgage project folds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.8377 | 0.6793 | 0.1300 | 519.7 | 0.0000 | 0.0000 | 0.0000 | 0.0 | 6 | 0 | 0 | 0 | 2.95 | 8.31 |
| EBM, combined features | 0.8399 | 0.6830 | 0.1293 | 518.3 | 0.0022 | 0.0037 | -0.0007 | -1.3 | 6 | 6 | 6 | 6 | 2.51 | 8.39 |
| EBM + 10 pairs, current features | 0.8427 | 0.6907 | 0.1276 | 539.8 | 0.0049 | 0.0114 | -0.0024 | 20.2 | 6 | 6 | 6 | 6 | 2.73 | 7.93 |
| EBM + 10 pairs, combined features | 0.8439 | 0.6927 | 0.1272 | 541.2 | 0.0062 | 0.0134 | -0.0028 | 21.5 | 6 | 6 | 6 | 6 | 2.17 | 8.89 |
| logistic, current features | 0.8283 | 0.6515 | 0.1347 | 490.8 | -0.0094 | -0.0278 | 0.0047 | -28.8 | 6 | 0 | 0 | 0 | 3.40 | 7.64 |
| logistic, combined features | 0.8287 | 0.6524 | 0.1345 | 491.8 | -0.0091 | -0.0269 | 0.0046 | -27.8 | 6 | 0 | 0 | 0 | 3.29 | 7.76 |
| boosting, current features | 0.8292 | 0.6679 | 0.1345 | 518.7 | -0.0085 | -0.0115 | 0.0045 | -1.0 | 6 | 0 | 0 | 0 | 1.27 | 7.64 |
| boosting, combined features | 0.8278 | 0.6656 | 0.1350 | 505.3 | -0.0099 | -0.0137 | 0.0050 | -14.3 | 6 | 0 | 0 | 0 | 1.16 | 8.56 |

- **baseline**: The selected EBM (old), current features.
- **EBM, combined features**: New EBM; keeps the one-input-per-term constraint.
- **EBM + 10 pairs, current features**: Breaks the constraint.
- **EBM + 10 pairs, combined features**: Breaks the constraint.
- **logistic, current features**: The project's original logistic settings.
- **boosting, current features**: scikit-learn defaults, not the project's tuned version.

## Interpretability test for the new EBM (fitted on all 4,800 development rows)

- Terms: 48; single-input terms only: True; direction rules followed: True; passed: True.

_Development data only. The reserved test set was not used._
