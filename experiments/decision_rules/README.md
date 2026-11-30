# Cashflow rule alternatives

This study asks whether a different rule from the cashflow check in Entry 46 would improve the application's decisions.
It reads only the development split and saved out-of-fold scores. It fits nothing, does not read the reserved split
and does not change the frozen model or its cut-off.

I declared five rules before computing anything (see `rules.py` and `results/protocol.json`): no rule, the current rule,
a repayment-only rule, a guard for requests outside the development range, and the range guard with the repayment-only
rule. The primary comparison uses the selected EBM at its frozen cut-off. The same rules are also applied to the other
model families' saved scores, each at the cut-off the earlier follow-up chose for a 5% model-only allowance.

The rules are policy statements, not fitted values, so I do not pick one because it has the fewest false flags. The report
shows false flags, defaults caught, the default rate among the applications each rule adds, group false-positive rates for
sex and housing status, and the default rate by cashflow ratio.

Run from the project root:

```
python -m experiments.decision_rules.run
python -m pytest tests/test_decision_rules_experiment.py -q
```

The run refuses to overwrite existing results. Results are in `results/`; start with `results/report.md`.
