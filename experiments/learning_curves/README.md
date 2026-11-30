# Would more training rows improve the models?

A learning-curve study on the development split. Each model family I tested is refitted on nested, class-stratified slices of
every training fold (about 480, 960, 1,920, 2,880 and 3,840 rows, with five random draws of every slice below the full fold),
with its data preparation fitted on the slice alone, and scored on the held-out fold. The models and settings are the ones in
`experiments/income_loan_followup/models.py`: the selected EBM, logistic regression, gradient boosting, random forest, the
three-seed neural network and the depth-3 tree.

It answers three questions for the report and the presentation's "more data" point:

1. How much does each doubling of training rows add, and is that gain shrinking?
2. Does more data change which model is best, or the cost of the interpretability constraint?
3. Roughly what would 4,800 rows (the saved model's size) or 6,000 rows (adding the reserved rows) give? These are extrapolations.

The protocol is written to `results/protocol.json` before any fitting. Before any slice is fitted, each fold's full-fold fits
must reproduce the saved out-of-fold scores from the 27 November comparison to 1e-10, and the full-fold EBM must give the saved
pooled average precision of 0.6788 and 511 defaults caught within 178 false flags; the run stops otherwise. The reserved split is
not read, the saved model, cut-off and app are not changed, and nothing is adopted.

The brief supplies one dataset and asks for the test set to be held back until the final evaluation, so the study stays inside
the development training folds. Training on the 1,200 reserved rows would leave the deployed model with no untouched test result.

Run from the project root in the project's environment (the EBM needs interpret-core). It makes 840 fits; expect about
five minutes:

```
python -m pytest tests/test_learning_curves_experiment.py -q
python -m experiments.learning_curves.run
```

The run refuses to overwrite existing results; pass `--results-dir` for a new folder. Start with `results/report.md`.
