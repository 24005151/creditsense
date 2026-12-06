# Would more training rows improve the models?

Run date: 2026-12-06

Development split only. Each model was refitted on nested, class-stratified slices of every training fold and scored on the held-out fold, with its data preparation fitted on the slice alone. The reserved split was not read, the saved model, cut-off and app were not changed, and nothing here is adopted.

## What I ran

The same five folds as every earlier study. Slices of 481, 961, 1,921, 2,881, 3,840 training rows (fractions 0.125, 0.25, 0.5, 0.75, 1 of each training fold), with 5 random draws of every slice below the full fold. 840 model fits took 3.7 minutes. For each draw the five fold models together score every development row once, so pooled results use all 4,800 held-out scores.

Before fitting any slice, each fold's full-fold fits were checked against the saved out-of-fold scores from the 27 November comparison. The largest difference was 2.2e-16, so these are the same models with the same settings and folds.

| Model | Settings |
| --- | --- |
| EBM (selected) | The frozen final model's settings: additive, 48 single-input terms, nine monotone directions |
| Logistic regression | L2 logistic regression, C = 1, scaled inputs, the EBM's inputs |
| Gradient boosting | Histogram gradient boosting, 100 rounds, 15 leaves, with the two cash-flow features |
| Random forest | Random forest, 300 trees, depth 8, with the two cash-flow features |
| Neural network (3 seeds) | Four tanh units, alpha 10, seeds 42 to 44 averaged, with the two cash-flow features |
| Decision tree (depth 3) | Depth 3, at least 50 rows per leaf, with the two cash-flow features |

## Held-out average precision by training rows

Pooled average precision, averaged over the draws. Always approving everyone scores the default rate, about 0.255, at every size.

| Training rows | EBM (selected) | Logistic regression | Gradient boosting | Random forest | Neural network (3 seeds) | Decision tree (depth 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 481 | 0.6194 | 0.5847 | 0.6128 | 0.6461 | 0.6250 | 0.5471 |
| 961 | 0.6541 | 0.6189 | 0.6374 | 0.6644 | 0.6555 | 0.5754 |
| 1,921 | 0.6688 | 0.6395 | 0.6588 | 0.6763 | 0.6725 | 0.5920 |
| 2,881 | 0.6753 | 0.6466 | 0.6728 | 0.6817 | 0.6844 | 0.5920 |
| 3,840 | 0.6788 | 0.6509 | 0.6843 | 0.6823 | 0.6905 | 0.6055 |

The largest standard deviation between draws at any one size was 0.0134.

## What each doubling of rows adds

Change in pooled average precision across each doubling of the training rows. The last column counts the folds whose own held-out average precision rose across the last doubling.

| Model | 481 to 961 | 961 to 1,921 | 1,921 to 3,840 | Folds higher, last doubling |
| --- | ---: | ---: | ---: | ---: |
| EBM (selected) | +0.0347 | +0.0147 | +0.0100 | 5 of 5 |
| Logistic regression | +0.0343 | +0.0205 | +0.0114 | 5 of 5 |
| Gradient boosting | +0.0246 | +0.0214 | +0.0255 | 5 of 5 |
| Random forest | +0.0183 | +0.0119 | +0.0060 | 5 of 5 |
| Neural network (3 seeds) | +0.0304 | +0.0171 | +0.0180 | 5 of 5 |
| Decision tree (depth 3) | +0.0283 | +0.0166 | +0.0136 | 5 of 5 |

For the EBM (selected), the last doubling (1,921 to 3,840 rows) changed pooled average precision by +0.0100 and the defaults caught within 178 false flags by -6.4. Fold by fold the change in average precision was +0.0058 +0.0065 +0.0166 +0.0134 +0.0110.

## Defaults caught within 178 false flags (5%)

Pooled held-out scores, averaged over the draws; 178 is 5% of the 3,574 development non-defaults. The frozen EBM catches 511 at its full size.

| Training rows | EBM (selected) | Logistic regression | Gradient boosting | Random forest | Neural network (3 seeds) | Decision tree (depth 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 481 | 444.2 | 390.4 | 431.6 | 478.8 | 448.8 | 319.4 |
| 961 | 489.4 | 435.0 | 463.0 | 502.4 | 488.6 | 362.6 |
| 1,921 | 517.4 | 479.6 | 500.2 | 516.8 | 515.6 | 381.0 |
| 2,881 | 525.6 | 484.8 | 523.0 | 520.2 | 534.0 | 377.2 |
| 3,840 | 511.0 | 499.0 | 516.0 | 520.0 | 544.0 | 398.0 |

## Defaults caught within 35 false flags (1%)

| Training rows | EBM (selected) | Logistic regression | Gradient boosting | Random forest | Neural network (3 seeds) | Decision tree (depth 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 481 | 163.4 | 137.0 | 170.2 | 197.8 | 168.6 | 29.2 |
| 961 | 200.0 | 163.8 | 197.6 | 219.8 | 209.4 | 85.8 |
| 1,921 | 203.8 | 182.6 | 215.6 | 239.6 | 234.2 | 124.6 |
| 2,881 | 217.2 | 178.6 | 231.2 | 244.2 | 240.0 | 124.4 |
| 3,840 | 225.0 | 195.0 | 247.0 | 233.0 | 262.0 | 149.0 |

## Training against held-out average precision

Average precision on the rows each model was fitted on minus its held-out average precision, fold by fold and averaged. A gap that shrinks as rows are added means the model was fitting noise in the smaller slices.

| Training rows | EBM (selected) | Logistic regression | Gradient boosting | Random forest | Neural network (3 seeds) | Decision tree (depth 3) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 481 | 0.1650 | 0.1428 | 0.3853 | 0.1148 | 0.1453 | 0.0676 |
| 961 | 0.0929 | 0.0777 | 0.3600 | 0.1101 | 0.1176 | 0.0658 |
| 1,921 | 0.0547 | 0.0415 | 0.3135 | 0.0983 | 0.0934 | 0.0405 |
| 2,881 | 0.0382 | 0.0260 | 0.2597 | 0.0907 | 0.0702 | 0.0345 |
| 3,840 | 0.0302 | 0.0189 | 0.2147 | 0.0855 | 0.0606 | 0.0167 |

## Difference from the EBM (selected) at each size

Pooled average precision of each model minus the EBM (selected), paired by draw; above zero means ahead of it. The last row counts the folds where the model is ahead at the full size.

| Training rows | Logistic regression | Gradient boosting | Random forest | Neural network (3 seeds) | Decision tree (depth 3) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 481 | -0.0347 | -0.0066 | +0.0267 | +0.0057 | -0.0723 |
| 961 | -0.0352 | -0.0167 | +0.0103 | +0.0014 | -0.0787 |
| 1,921 | -0.0293 | -0.0100 | +0.0075 | +0.0037 | -0.0768 |
| 2,881 | -0.0287 | -0.0025 | +0.0064 | +0.0091 | -0.0832 |
| 3,840 | -0.0279 | +0.0055 | +0.0035 | +0.0117 | -0.0733 |
| Folds ahead at full size | 0 of 5 | 4 of 5 | 3 of 5 | 5 of 5 | 0 of 5 |

## Estimates beyond the largest slice

4,800 rows is what the saved model was trained on; 6,000 would add the 1,200 reserved rows; 7,680 is twice the training fold. The power law (score = a - b x rows^-c, fitted to the 5 sizes) lets each doubling add less than the one before; the other estimate repeats the last doubling's gain. Both are extrapolations: they assume the curve keeps its shape beyond the data.

Average precision:

| Model | At 3,840 | Power law at 4,800 | Power law at 6,000 | Power law at 7,680 | Same gain per doubling at 6,000 | Exponent c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EBM (selected) | 0.6788 | 0.6797 | 0.6810 | 0.6821 | 0.6852 | 1.03 |
| Logistic regression | 0.6509 | 0.6535 | 0.6557 | 0.6577 | 0.6582 | 0.78 |
| Gradient boosting | 0.6843 | 0.6900 | 0.6970 | 0.7047 | 0.7007 | 0.05 (edge of search) |
| Random forest | 0.6823 | 0.6847 | 0.6861 | 0.6874 | 0.6862 | 0.72 |
| Neural network (3 seeds) | 0.6905 | 0.6939 | 0.6975 | 0.7011 | 0.7021 | 0.45 |
| Decision tree (depth 3) | 0.6055 | 0.6041 | 0.6062 | 0.6082 | 0.6143 | 0.67 |

Defaults caught within 178 false flags:

| Model | At 3,840 | Power law at 4,800 | Power law at 6,000 | Power law at 7,680 | Same gain per doubling at 6,000 | Exponent c |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EBM (selected) | 511.0 | 521.4 | 522.3 | 523.1 | 506.9 | 1.37 |
| Logistic regression | 499.0 | 504.9 | 510.7 | 516.4 | 511.5 | 0.48 |
| Gradient boosting | 516.0 | 530.1 | 536.5 | 543.0 | 526.2 | 0.32 |
| Random forest | 520.0 | 522.5 | 523.4 | 524.2 | 522.1 | 1.04 |
| Neural network (3 seeds) | 544.0 | 550.7 | 557.5 | 564.5 | 562.3 | 0.28 |
| Decision tree (depth 3) | 398.0 | 392.3 | 393.8 | 395.2 | 408.9 | 1.02 |

## What the brief allows

The brief supplies one dataset of 6,000 synthetic applications and asks for the test set to be held back until the final evaluation, which I ran once on 26 November; the guidance adds that resampling happens only inside training folds. This study stays inside the development training folds. Training on the 1,200 reserved rows would leave the deployed model with no untouched test result, so the 6,000-row figures are estimates of what that would add, not a plan to do it.

## Limits

- The development data have been used by many earlier studies, so these are further development evidence.
- Draws of one size share many rows and the folds share training rows, so the spreads describe variation and are not confidence intervals.
- More rows from the same synthetic generator are not the same as more varied real applicants; a real lender's extra data would also bring new kinds of applicant and drift.
- The estimates beyond the largest slice are extrapolations from five sizes.

## Files

`fit_metrics.csv` (every fit, both partitions) · `pooled_metrics.csv` · `curve_summary.csv` · `doubling_gains.csv` · `model_differences.csv` · `extrapolation.csv` · `figures/learning_curves.png` · `protocol.json` · `metadata.json`
