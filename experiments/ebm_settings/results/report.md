# EBM settings: one change at a time

Review date: 2026-11-27

Development data only, five outer folds (seed 42), final-model pipeline with monotone directions. Ranking and calibration only: no cutoff was chosen and the reserved split was not read.

The control reproduced the saved final-model scores to within 2.22e-16.

| Variant | Setting changed | Average precision (mean ± sd) | Change vs control | Folds higher | Brier change | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| control | none (final model) | 0.6820 ± 0.0223 | +0.0000 | 0/5 | +0.00000 | control |
| more_bags | outer_bags=32 | 0.6817 ± 0.0215 | -0.0003 | 3/5 | -0.00007 | no improvement |
| slower_learning | learning_rate=0.01 | 0.6815 ± 0.0222 | -0.0004 | 1/5 | -0.00006 | no improvement |
| coarser_bins | max_bins=64 | 0.6812 ± 0.0227 | -0.0008 | 3/5 | -0.00008 | no improvement |
| larger_leaves | min_samples_leaf=20 | 0.6814 ± 0.0217 | -0.0006 | 2/5 | +0.00013 | no improvement |

Declared rule: mean average-precision gain of at least 0.005, higher in at least 4 of 5 folds, and no worse mean Brier score. Otherwise the existing model stays.

A variant that met the rule would still need cutoffs chosen on inner folds, new SHAP and LIME references, seed refits and fresh validation evidence before it could replace the frozen model. It could not be presented as an untouched final test, because the reserved split has already been used.
