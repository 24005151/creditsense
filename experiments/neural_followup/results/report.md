# Neural tuning, calibration and additive boosting

Study date: 2026-11-21

I followed up the fixed neural-network benchmark with a limited architecture and regularisation search, a separate probability-calibration comparison, an additive Explainable Boosting Machine and fixed-model learning curves. These choices followed the earlier development results. I kept the live logistic app, provisional app cutoff and SHAP explanation route unchanged.

## Method and boundaries

I used the same 4,800 development applicants and 5 shuffled stratified outer folds with seed 42. I used 3 inner folds within each outer training fold. The reserved test split was not used for performance evaluation. Previous work used this development sample, so these results are further development evidence rather than an untouched final evaluation.

I compared four neural settings: one hidden layer with 4 or 8 tanh units, each with alpha=1 or alpha=10. I retained L-BFGS, scaling, tol=0.00001 and no early stopping. Before fitting this follow-up, I set max_iter=5000 and max_fun=100000 for all neural configurations, compared with the earlier benchmark's limits of 3000 and 50000. These numerical stopping limits were not selected using outer results. Within each outer training fold, I chose one common configuration across seeds 42, 43 and 44 using mean detected defaults at the primary 5% inner false-positive allowance. Ties were broken by fewer mean false flags, higher mean average precision, fewer hidden units and then stronger regularisation. I retained this primary-selected configuration for the secondary 2.5% assessment and reported every seed.

For calibration, I kept the original eight-unit, alpha=1 network fixed. A sigmoid CalibratedClassifierCV with ensemble=False and three stratified calibration folds wrapped the entire preprocessing and model pipeline. I fitted this procedure inside each inner fitting partition to obtain held-out calibrated scores for cutoff selection. I refitted the same procedure only on outer training rows before scoring outer validation. Each wrapper fit includes three calibration-validation base fits and a full-fitting-subset base refit; these are counted as actual model fits.

For every series, I selected separate tie-preserving cutoffs from inner held-out scores for the 5% and 2.5% allowances, then applied them unchanged after outer refitting. Budgets were rounded down. These inner allowances are discussion targets and do not guarantee outer or future false-positive rates. Pooled counts combine fold-specific cutoffs; they are not results at one final app cutoff.

The EBM used interactions=0 and fixed bounded training settings recorded in the protocol. It received the same imputed, encoded inputs and two income ratios, without numeric scaling. Its additivity applies to the transformed inputs; the ratios combine original variables. ID, target and the five audit attributes were excluded from prediction inputs. Learned preprocessing remained within each fitting partition.

The fixed-model learning curves used nested stratified 25%, 50% and 100% subsets of each outer training fold, with the same outer validation rows at every size. I compared logistic regression and the original eight-unit network across all three seeds. The training and validation losses exclude the model's regularisation penalty. These curves were diagnostics, not a further architecture-selection step.

## Outer development results

For neural methods, cells show the mean across three seeds followed by the minimum–maximum range. These are repeated training runs on the same applicants, not extra independent applicants, a prediction ensemble or confidence intervals. The individual seed counts are saved in summary.csv.

### 5.0% inner allowance

| Method | False flags | Detected defaults | Missed defaults | Average precision | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | 175 | 474 | 752 | 0.6498 | 0.1358 |
| Gradient boosting | 161 | 505 | 721 | 0.6748 | 0.1298 |
| Additive EBM | 179 | 524 | 702 | 0.6786 | 0.1300 |
| Fixed MLP | 98.3 [94.0–106.0] | 265.3 [250.0–286.0] | 960.7 [940.0–976.0] | 0.5716 [0.5646–0.5780] | 0.1680 [0.1659–0.1703] |
| Tuned MLP | 171.0 [167.0–177.0] | 519.7 [510.0–525.0] | 706.3 [701.0–716.0] | 0.6797 [0.6751–0.6826] | 0.1296 [0.1289–0.1307] |
| Calibrated fixed MLP | 168.0 [159.0–183.0] | 365.3 [362.0–370.0] | 860.7 [856.0–864.0] | 0.5609 [0.5500–0.5721] | 0.1543 [0.1533–0.1559] |

### 2.5% inner allowance

| Method | False flags | Detected defaults | Missed defaults | Average precision | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic | 83 | 340 | 886 | 0.6498 | 0.1358 |
| Gradient boosting | 74 | 338 | 888 | 0.6748 | 0.1298 |
| Additive EBM | 86 | 402 | 824 | 0.6786 | 0.1300 |
| Fixed MLP | 39.3 [38.0–40.0] | 149.0 [143.0–155.0] | 1077.0 [1071.0–1083.0] | 0.5716 [0.5646–0.5780] | 0.1680 [0.1659–0.1703] |
| Tuned MLP | 86.3 [83.0–89.0] | 383.0 [374.0–391.0] | 843.0 [835.0–852.0] | 0.6797 [0.6751–0.6826] | 0.1296 [0.1289–0.1307] |
| Calibrated fixed MLP | 122.7 [111.0–132.0] | 296.7 [283.0–307.0] | 929.3 [919.0–943.0] | 0.5609 [0.5500–0.5721] | 0.1543 [0.1533–0.1559] |

![False flags and detected defaults](tradeoff.png)

## What changed

At the primary allowance, tuning changed the mean neural false-flag count from 98.3 to 171.0, and the mean number of detected defaults from 265.3 to 519.7. I consider both changes together. Fewer false flags alone would not establish an improvement if more defaults were missed.

Calibration changed the fixed network's mean Brier score from 0.1680 to 0.1543; lower is better. Its mean detected-default count was 365.3, with 168.0 false flags. Better probability calibration does not by itself establish better ranking or a better error trade-off. The comparison is fixed-network calibration, not calibration of the tuned architecture.

The additive EBM produced 179 false flags and detected 524 defaults, with average precision 0.6786 and Brier score 0.1300. These results do not automatically justify replacing the live model or claiming regulatory compliance.

## Settings selected within outer training folds

The selection used inner outcomes only. The candidate table retains all settings, including those not selected.

| Outer fold | Common selected setting | Mean inner detected defaults | Mean inner false flags | Mean inner average precision |
| --- | --- | ---: | ---: | ---: |
| 1 | h4_a10 | 402.67 | 142.00 | 0.6677 |
| 2 | h4_a10 | 387.67 | 142.00 | 0.6533 |
| 3 | h4_a10 | 391.33 | 142.00 | 0.6546 |
| 4 | h4_a10 | 387.67 | 142.00 | 0.6505 |
| 5 | h4_a10 | 412.67 | 143.00 | 0.6695 |

## Learning and probability checks

At the full outer-training size, the fixed network's mean training average precision was 0.8492, compared with 0.5761 on validation. Its Brier scores were 0.0860 and 0.1680. This substantial training–validation gap is evidence of overfitting for the fixed eight-unit, alpha=1 configuration on these partitions. Logistic regression's corresponding AP values were 0.6720 and 0.6526. The curves diagnose the fixed network; they do not measure a training–validation gap for the tuned version.

![Fixed-model learning curves](learning_curves.png)

The shaded ranges describe differences across folds and seeds. They are not confidence intervals. Training–validation gaps describe performance on these partitions; I have not inferred overfitting or underfitting from the estimator's penalised loss alone.

![Outer probability calibration](calibration.png)

Calibration plots use ten fixed probability bins and show each neural seed separately. Empty bins are omitted from the plot; all bin counts remain in calibration.csv. Sparse high-risk bins need cautious interpretation.

## Fit audit and limits

I recorded 570 actual base-model fits and 570 preprocessing fits. Model-fit counts by stage were calibration_inner: 180, calibration_outer: 60, comparator_inner: 45, comparator_outer: 15, grid_inner: 180, learning: 60, mlp_outer: 30. Calibration's internal fits are included. Fit diagnostics record convergence and fitting context; preprocessing events record fitting-row fingerprints.

I retained group outcomes for all five audit attributes, using fixed age bands and a separate missing group. Small groups and descriptive error-rate differences do not establish causal fairness. Paired fold differences are descriptive; I have not treated them as significance tests or independent repeated samples.

The four-configuration search is deliberately limited. It does not establish the best possible neural architecture, and the three seeds do not prove stability. I did not select the best seed, form a neural ensemble or repeatedly expand the search after inspecting outer scores. I still need to justify the final model and error allowance before freezing the app and evaluating the reserved test split.

The live SHAP helper is specific to logistic regression. Deploying another model would require a justified design change, compatible explanations, new references, applicant reasons and app tests. This study saves result evidence rather than a replacement fitted credit model.

## Evidence files

[Protocol](../protocol.json) · [Run metadata](metadata.json) · [Outer prediction records](oof_predictions.csv) · [Pooled results](summary.csv) · [Fold results](cv_folds.csv) · [Paired fold differences](paired_fold_differences.csv) · [Inner results](inner_results.csv) · [Configuration selection](selection.csv) · [Seed summaries](seed_summary.csv) · [Group errors](group_errors.csv) · [Calibration bins](calibration.csv) · [Learning curves](learning_curves.csv) · [Fit events](fit_events.csv) · [EBM term contributions](ebm_terms.csv)
