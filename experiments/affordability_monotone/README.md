# Affordability ratio and monotone EBM

This experiment tests two changes I identified after comparing the models on 21 and 22 November:

- a repayment-to-income ratio, which brings the loan being applied for into the affordability features the brief asks for
- monotone shape constraints for the EBM, so its learned effects move in one direction where that direction is clear from the input's meaning

I fixed the plan in [the protocol](protocol.json) before fitting. The six series use the same five outer and three inner folds, EBM settings and cutoff rule as the [21 November follow-up](../neural_followup/README.md), so the two baselines reproduce its results. The monotone series apply interpret's `monotonize` to a copy of the matching unconstrained fit, as the library recommends. The experiment leaves the live app, saved model, SHAP reference and cutoff policy unchanged and does not read the reserved test split.

```bash
python -m pip install -r requirements-experiments.txt
OMP_NUM_THREADS=1 python -m experiments.affordability_monotone.run
```

[Results](results/report.md)
