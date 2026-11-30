# Follow-up evidence

27 November 2026. The experiment is separate from the live application. The app, predictor, cut-off, data and explanation references were preserved.

| Evidence | What it establishes |
| --- | --- |
| [Focused test log](../../../experiments/income_loan_followup/results/software-tests.txt) | Focused run of the 18 new experiment tests, 35 application-policy tests and two policy-audit tests. All 55 passed in 1.74 seconds. |
| [Training log](../../../experiments/income_loan_followup/results/training-log.txt) | The original completed run: five outer folds, three inner folds, all procedure summaries, 260 base fits and 137.1 seconds elapsed. The models were not refitted solely to produce a screenshot. |
| [Verification receipt](../../../experiments/income_loan_followup/results/verification.json) | Reconstruction of fitting memberships, saved predictions, pooled/fold/group arithmetic and stress outcomes; no fitting or reserved evaluation. |
| [Primary operating-point figure](../figures/primary_operating_points.png) | All procedures using the same primary allowance and fixed repayment rule; 681-FP policy floor shown explicitly. |
| [Fold figure](../figures/outer_fold_comparison.png) | Variation across the five outer folds for logistic, EBM control and neural ensemble. |
| [Current cut-off figure](../figures/current_cutoff_tradeoff.png) | Post-run exploratory changes on the current saved EBM development scores. This is not independent validation or a deployed change. |

The three figures use saved experimental results. The test log records software checks, and the saved CSVs contain the predictions and metrics used for the figures.

The selected current failure is in [current_bad_case.md](../../../experiments/income_loan_followup/results/current_bad_case.md). Its current app score was produced by a model trained on that development record; its out-of-fold error evidence is labelled separately.
