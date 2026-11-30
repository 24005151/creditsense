# EBM settings: one change at a time

This is a narrow development experiment. It asks whether changing a single EBM setting improves the final model's
ranking, using the development data only. It does not replace the saved model, its cutoff, the SHAP and LIME
references, the repayment rule or any report, and it never reads the reserved test split.

## What it compares

The control is the final model: the additive EBM with the repayment-to-income ratio, `interactions=0`, 8 outer bags,
learning rate 0.02, and the monotone directions applied after fitting. Each variant changes exactly one setting:

| Variant | Change |
| --- | --- |
| `more_bags` | `outer_bags` 8 to 32 |
| `slower_learning` | `learning_rate` 0.02 to 0.01 |
| `coarser_bins` | `max_bins` 64 |
| `larger_leaves` | `min_samples_leaf` 20 |

All variants use the same five stratified outer folds (project seed) as the other studies. The control must reproduce
the saved final-model scores in `experiments/affordability_monotone/results/oof_predictions.csv` to within 1e-6. It is
checked after the first fit, and the run stops if it does not.

## Decision rule (declared before fitting)

A variant counts as an improvement only if its mean average precision is at least 0.005 above the control, it is higher
in at least 4 of 5 folds, and its mean Brier score is no worse. Otherwise the existing model stays. The rule is in
`analysis.py` and is saved in `results/protocol.json` before any model is fitted. No cutoff is chosen here.

## Run

```bash
OMP_NUM_THREADS=1 python -m experiments.ebm_settings.run
```

The run refuses to overwrite existing results; use `--output-dir` for a second run. Outputs are `protocol.json`,
`metadata.json`, `fold_metrics.csv`, `summary.csv` and `report.md` in `results/`.

## If a variant wins

A winner would still need cutoffs chosen on inner folds, new SHAP and LIME references, seed refits and fresh validation
evidence before replacing the frozen model. It could not be presented as an untouched final test, because the reserved
split has already been used.
