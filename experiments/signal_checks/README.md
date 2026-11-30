# Separate housing rules and a scan for missed signal

This study asks three things of the frozen EBM, using only saved development out-of-fold scores. It fits no model, does not read the
reserved split and does not change the frozen cut-off.

1. Would a separate rule for renters and everyone else help? I test separate cut-offs (the most defaults caught within the 5%
   false-flag cap, and equal false-positive rates), separate cashflow-rule thresholds, and whether the model is calibrated
   within each housing group.
2. Is there signal in the data and features that the model has not used? I scan the model's errors one input at a time and in
   pairs (including eight ratios I built from existing inputs), check whether the step in default rate at a cost ratio of 1.0
   is already in the model, run basic data consistency checks, and estimate what any missing signal would be worth with a small
   cross-validated correction on the model's own log-odds.
3. Does the cashflow rule beat simply lowering the model's own cut-off? For each rule variant I give the model alone the same budget
   (the defaults it catches at the same number of false flags, and the false flags it needs for the same defaults).

The thresholds for each scan were declared before running (see `protocol.json`). The scans are diagnostics: I adopt nothing from
them, and anything they point to would need its own declared test on fresh folds before it could change the model. The stacked
check, the model-alone comparison and the default rates on the consistency checks were added after the first scan results, and
`protocol.json` says so. Two of the stacked variants were picked because of how their ratios did in the ratio check, so they are not
clean tests. An earlier test that put cashflow features into the EBM itself
(`experiments/income_loan_followup/results/summary.csv`) moved pooled average precision from 0.6788 to 0.6752, the other way from
the small gain the correction shows here.

Housing status is one of the five attributes the data dictionary marks as protected, so the housing results describe what a rule
using it would do and are not a proposal to use it.

Run from the project root:

```
python -m experiments.signal_checks.run
python -m pytest tests/test_signal_checks_experiment.py -q
```

The run refuses to overwrite existing results. Start with `results/report.md`.
