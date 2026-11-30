# Operating points for the selected EBM

This study answers four questions about the frozen model and the application's cashflow rule, using only saved development
out-of-fold scores. It fits nothing, does not read the reserved split and does not change the frozen cut-off.

1. Where do the false flags sit by housing status, with and without the cashflow rule?
2. What would a stricter false-flag allowance (4% down to 1%) need from the cut-off, and what does it cost in defaults caught?
3. Can a rule sit on top of the model if the cut-off is re-set so the whole policy stays inside the 5% allowance?
4. How many defaults does any saved model variant catch within 1% false flags, and how many false flags does catching over 500 need?

The cut-offs are chosen and scored on the same development records, so the tables are trade-offs to choose from, not independent
estimates. No monetary cost model was supplied, so I do not use them to pick an allowance.

Run from the project root:

```
python -m experiments.operating_points.run
python -m pytest tests/test_operating_points_experiment.py -q
```

The run refuses to overwrite existing results. Start with `results/report.md`.
