# Separate neural-network benchmark

Study date: 2026-11-20

I tested a small neural network as a separate offline benchmark, alongside the original logistic regression and histogram gradient boosting. I kept the live app, saved model, provisional cutoff and SHAP reference unchanged. I did not load the reserved test split.

## Fixed plan and model

The neural network has one hidden layer with eight tanh units and a binary output. With 47 transformed inputs it has 393 learned weights and biases. I used L-BFGS, alpha=1, max_iter=3000, max_fun=50000, tol=0.00001 and no early stopping. This is a deliberately small fixed architecture, not a claim that it is optimal. I ran the prespecified training seeds 42, 43 and 44 separately, without selecting the best seed or averaging them into an ensemble.

I used the established preprocessing: validated raw inputs, account-holder savings imputation, address imputation, both income ratios and one-hot categories. Numeric inputs were scaled for logistic regression and the neural networks. Boosting kept the existing unscaled configuration. IDs, labels and the five audit attributes were excluded from prediction inputs. Every learned transformation was fitted within the relevant fitting fold.

## Nested development assessment

I used 5 shuffled stratified outer folds with seed 42. Within each outer training set, I used 3 stratified inner folds with seed 42 plus the outer fold number. All five model series used the same partitions. For each model and seed, pooled inner held-out scores determined separate cutoffs for primary 5% and secondary 2.5% false-positive allowances among observed non-defaults. Count budgets were rounded down and ties stayed together.

I refitted each model once on the outer training rows, then applied both inner-selected cutoffs unchanged to its outer validation scores. I did not retune using outer labels. Each seed therefore has one outer held-out probability per applicant. The seed runs share the same applicants; they are not three independent datasets. The experiment performs no architecture search, model selection, full-development refit or saved replacement model.

## Outer held-out results

The pooled counts combine fold-specific inner-selected cutoffs. They do not correspond to one final app cutoff. Inner allowances can be exceeded on outer rows or future applicants.

| Inner allowance | Model series | False flags | Detected defaults | Missed defaults | Precision | Recall | FPR | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0% | Logistic | 175 | 474 | 752 | 73.04% | 38.66% | 4.90% | 0.6498 | 0.1358 |
| 5.0% | Gradient boosting | 161 | 505 | 721 | 75.83% | 41.19% | 4.50% | 0.6748 | 0.1298 |
| 5.0% | MLP seed 42 | 106 | 260 | 966 | 71.04% | 21.21% | 2.97% | 0.5646 | 0.1703 |
| 5.0% | MLP seed 43 | 95 | 250 | 976 | 72.46% | 20.39% | 2.66% | 0.5722 | 0.1659 |
| 5.0% | MLP seed 44 | 94 | 286 | 940 | 75.26% | 23.33% | 2.63% | 0.5780 | 0.1676 |
| 2.5% | Logistic | 83 | 340 | 886 | 80.38% | 27.73% | 2.32% | 0.6498 | 0.1358 |
| 2.5% | Gradient boosting | 74 | 338 | 888 | 82.04% | 27.57% | 2.07% | 0.6748 | 0.1298 |
| 2.5% | MLP seed 42 | 40 | 149 | 1077 | 78.84% | 12.15% | 1.12% | 0.5646 | 0.1703 |
| 2.5% | MLP seed 43 | 40 | 143 | 1083 | 78.14% | 11.66% | 1.12% | 0.5722 | 0.1659 |
| 2.5% | MLP seed 44 | 38 | 155 | 1071 | 80.31% | 12.64% | 1.06% | 0.5780 | 0.1676 |

![Outer error counts for all three MLP seeds and both comparators](tradeoff.png)

## Paired outer-fold changes against logistic regression

Each difference is the named series minus logistic regression on the same fold. The sample standard deviations describe spread across the folds, not confidence intervals or significance tests.

| Inner allowance | Model series | Pooled FP change | Pooled detected-default change | Mean fold FPR difference, pp | Mean fold recall difference, pp | Mean fold AP difference |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 5.0% | Gradient boosting | -14 | +31 | -0.392 ± 0.859 | +2.526 ± 2.326 | +0.0241 ± 0.0136 |
| 5.0% | MLP seed 42 | -69 | -214 | -1.931 ± 0.605 | -17.458 ± 2.393 | -0.0827 ± 0.0379 |
| 5.0% | MLP seed 43 | -80 | -224 | -2.239 ± 0.857 | -18.272 ± 3.488 | -0.0778 ± 0.0278 |
| 5.0% | MLP seed 44 | -81 | -188 | -2.266 ± 0.424 | -15.332 ± 1.457 | -0.0690 ± 0.0259 |
| 2.5% | Gradient boosting | -9 | -2 | -0.252 ± 0.518 | -0.165 ± 1.671 | +0.0241 ± 0.0136 |
| 2.5% | MLP seed 42 | -43 | -191 | -1.203 ± 0.530 | -15.581 ± 1.658 | -0.0827 ± 0.0379 |
| 2.5% | MLP seed 43 | -43 | -197 | -1.203 ± 0.427 | -16.069 ± 4.192 | -0.0778 ± 0.0278 |
| 2.5% | MLP seed 44 | -45 | -185 | -1.259 ± 0.797 | -15.087 ± 2.445 | -0.0690 ± 0.0259 |

## Variation between the three neural-network seeds

I report all three seeds. Their mean, sample standard deviation and range describe a limited training-seed sensitivity check on the same applicants. They do not quantify independent applicant sampling uncertainty. I have not pooled the three confusion matrices into a larger dataset.

| Inner allowance | Metric | Mean across seeds | Sample standard deviation | Range |
| --- | --- | ---: | ---: | --- |
| 5.0% | tp | 265.3333 | 18.5831 | 250.0000 to 286.0000 |
| 5.0% | fp | 98.3333 | 6.6583 | 94.0000 to 106.0000 |
| 5.0% | recall | 21.64% | 1.52% | 20.39% to 23.33% |
| 5.0% | false_positive_rate | 2.75% | 0.19% | 2.63% to 2.97% |
| 5.0% | average_precision | 0.5716 | 0.0068 | 0.5646 to 0.5780 |
| 5.0% | brier_score | 0.1680 | 0.0022 | 0.1659 to 0.1703 |
| 2.5% | tp | 149.0000 | 6.0000 | 143.0000 to 155.0000 |
| 2.5% | fp | 39.3333 | 1.1547 | 38.0000 to 40.0000 |
| 2.5% | recall | 12.15% | 0.49% | 11.66% to 12.64% |
| 2.5% | false_positive_rate | 1.10% | 0.03% | 1.06% to 1.12% |
| 2.5% | average_precision | 0.5716 | 0.0068 | 0.5646 to 0.5780 |
| 2.5% | brier_score | 0.1680 | 0.0022 | 0.1659 to 0.1703 |

## Limits and implications for the project

These are further development findings. Earlier exploration used this same development sample. The two false-positive allowances are discussion targets, not agreed business costs, tutor requirements or guaranteed error rates. Multiple model and seed comparisons limit claims based on small numerical differences. I consider fewer false flags, detected defaults, calibration and group errors together rather than treating accuracy or the lowest false-flag count as the only objective.

The group table covers all five audit attributes using fixed age bands: under 25, 25–34, 35–44, 45–54, 55–64 and 65 and over. Missing audit values have a separate group. Some groups are small; descriptive differences do not establish causal fairness or regulatory compliance. Calibration bins assess the outer probability estimates. I did not fit a probability calibrator.

A conventional neural network remains a benchmark under my chosen intrinsic-interpretability constraint. This is a design choice, not a claim that the assignment bans neural networks. The current app's exact coefficient calculation and linear SHAP helper are specific to logistic regression. Using a neural network live would need a separately justified model choice, a compatible SHAP method, new explanation references, applicant reasons and app tests. This experiment does not make those changes.

I have not selected a winning training seed or automatically replaced the live model. I still need to justify the final model and acceptable error balance before freezing a common cutoff and evaluating the reserved test split. Convergence warnings stop the experiment as incomplete and record the failed fitting context; they are not silently ignored or followed by altered settings.

## Saved evidence

[Protocol](../protocol.json) · [Provenance](metadata.json) · [Outer probabilities and flags](oof_predictions.csv) · [Outer fold metrics](cv_folds.csv) · [Inner cutoffs](inner_results.csv) · [Pooled and paired summaries](summary.csv) · [Seed variation](seed_summary.csv) · [Group errors](group_errors.csv) · [Calibration bins](calibration.csv) · [Fit diagnostics](fit_diagnostics.csv)

```bash
python -m experiments.neural_network.run --review-date 2026-11-20
```
