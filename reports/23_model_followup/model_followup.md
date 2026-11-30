# Income, loan size and false flags: development follow-up

27 November 2026. The live application, saved predictor, cut-off, explanation references and GitHub were left unchanged. This is subsequent development after the earlier frozen-model reserved evaluation, not another independent final test.

## What the results mean

The repayment rule is now the main source of default-label false flags. It declines **681 recorded non-defaults** before any classifier is considered. The current combined application declines 704 non-defaults, so replacing or retuning only the predictor could remove **at most 23** of those false flags while preserving this rule. That upper bound says nothing about how many defaults would then be missed.

In the primary controlled comparison, logistic regression with the existing inputs detected **829 defaults with 706 false flags**, compared with **822 / 711** for the EBM control. This is a useful candidate for further assessment, not a confirmed replacement. The result depends on the operating point; individual decisions and group errors still change. The neural ensemble ranked records best by pooled average precision (**0.6905**), but did not give the best primary detection/false-flag trade-off and falls outside the current intrinsic-interpretability constraint.

Adding the two cashflow features did not improve the EBM's ranking: pooled AP changed from **0.6788 to 0.6752**. The more regularised EBM and inner-selected EBM procedure also gave no primary improvement. These negative results are retained.

## Repayment rule and error definitions

The current rule declines when `monthly_expenses + loan_amount / term >= annual_income / 12`, including equality. It is a necessary arithmetic lower bound, not a complete affordability assessment. Income is gross and repayment is principal only; tax, interest, fees and incomplete debt-service information remain missing. Passing it does not establish that a loan is affordable. A synthetic `default_within_24m = 0` label does not establish full repayment or genuine affordability either.

Of the 4,800 development records, 1,226 have a default label and 3,574 do not. The rule alone declines 1,460: **779 defaults and 681 non-defaults**. The combined policy therefore has a minimum possible default-label FPR of **681 / 3,574 = 19.05%**, regardless of classifier. A 5% overall false-positive allowance is impossible with this fixed rule. This is a policy/data mismatch to explain, not a reason to quietly relax the rule to fit the labels.

The current saved EBM at its fixed cut-off gives **810 TP, 704 FP, 416 FN and 2,870 TN** when combined with the rule. Its model-only development result remains **511 TP / 178 FP**. Only 23 non-default declines are model additions among rule passers, alongside 31 additional detected defaults. These are different questions from the model-only reserved result; the later combined policy has no independent final-test estimate.

## Comparison design

The same stratified five outer folds (seed 42) were used for every procedure. Every preprocessing median, scale, fitted estimator, EBM configuration choice and cut-off was learned within each outer training partition. Three inner folds (seed 42 + outer fold) supplied training-only predictions for selection. There were **260 base fits**, with no fitting warnings. The EBM control reproduced the earlier outer-fold probabilities to a maximum absolute difference of **2.22e-16**.

The 13 fixed candidates cover logistic regression, a depth-three tree, random forest, histogram boosting with and without directional constraints/interactions, three EBM configurations and three fixed neural seeds. Three additional procedures use a fixed equal-weight neural ensemble, an EBM choice made in inner folds, and an always-approve predictor. Full estimator settings are in [models.py](../../experiments/income_loan_followup/models.py); the protocol and training-source hashes were recorded before fitting in [run_started.json](../../experiments/income_loan_followup/results/run_started.json).

Existing variants have 48 transformed inputs. Cashflow variants have 50, adding `(expenses + principal/term) / (annual income/12)` and `annual income/12 - expenses - principal/term`. They use information available at application time; no missing APR, tax or verified net-income value was invented. Comparisons between a current variant and its cashflow counterpart isolate those additions. Comparisons between estimator families are complete procedure benchmarks, not single-parameter causal experiments.

The **primary** inner allowance is at most 1% extra non-default flags among records passing the rule. Secondary checks use 0.5% among passers, or the earlier 5% model-only allowance over all non-defaults. An inner allowance is a training selection rule, not a guaranteed rate in outer folds or future use. Fold-specific cut-offs are experimental and do not replace the app's single frozen cut-off. Ties can make a no-model-declines cut-off necessary for the shallow tree.

The 1% and 0.5% values are deliberately restrictive development scenarios for additional model declines, not validated lender risk limits. No monetary false-decline/default cost model, verified affordability outcome or agreed operational allowance was supplied. Selecting a final allowance would require those priorities to be justified rather than treating the best observed total as the business objective.

All five audit attributes and the ID are excluded from fitting. Audit columns are retained for group analysis. Preprocessing is fitted afresh in every partition. Saved inner-budget records, fit-row hashes, outer predictions, fold metrics and group metrics are retained. The verifier reconstructs the fold memberships and metrics without fitting; reproducing every inner probability requires rerunning the study.

## Primary results

Every row below uses the same rule and threshold-selection regime. TP means labelled defaults declined; FP means recorded non-defaults declined. The naive predictor alone would decline nobody; its combined row is therefore the rule alone. AP describes the predictor's ranking, not a probability produced by the combined binary rule. The AP in the final column is pooled outer-fold AP; the parenthesis is the SD of the five fold APs, not a confidence interval.

| Procedure | Defaults detected | False flags | Defaults missed | Recall | FPR | Pooled AP (fold SD) |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic: existing inputs | 829 | 706 | 397 | 67.62% | 19.75% | 0.6509 (0.0215) |
| Logistic: + cashflow | 828 | 708 | 398 | 67.54% | 19.81% | 0.6503 (0.0211) |
| Shallow tree: + cashflow | 779 | 681 | 447 | 63.54% | 19.05% | 0.6055 (0.0130) |
| Random forest: + cashflow | 817 | 714 | 409 | 66.64% | 19.98% | 0.6823 (0.0110) |
| Histogram boosting: + cashflow | 812 | 698 | 414 | 66.23% | 19.53% | 0.6843 (0.0319) |
| Monotone histogram boosting | 815 | 701 | 411 | 66.48% | 19.61% | 0.6851 (0.0182) |
| Additive monotone histogram boosting | 807 | 705 | 419 | 65.82% | 19.73% | 0.6711 (0.0169) |
| EBM control: existing inputs | 822 | 711 | 404 | 67.05% | 19.89% | 0.6788 (0.0223) |
| EBM: + cashflow | 821 | 709 | 405 | 66.97% | 19.84% | 0.6752 (0.0208) |
| Regularised EBM: + cashflow | 820 | 712 | 406 | 66.88% | 19.92% | 0.6766 (0.0208) |
| Neural network: seed 42 | 823 | 713 | 403 | 67.13% | 19.95% | 0.6866 (0.0235) |
| Neural network: seed 43 | 825 | 716 | 401 | 67.29% | 20.03% | 0.6816 (0.0251) |
| Neural network: seed 44 | 821 | 706 | 405 | 66.97% | 19.75% | 0.6792 (0.0131) |
| Neural network: mean of three seeds | 826 | 713 | 400 | 67.37% | 19.95% | 0.6905 (0.0188) |
| EBM configuration selected in inner folds | 821 | 713 | 405 | 66.97% | 19.95% | 0.6753 (0.0214) |
| Always approve predictor + repayment rule | 779 | 681 | 447 | 63.54% | 19.05% | 0.2553 (0.0005) |

Each outer fold contains 960 held-out records. The corresponding fold means and sample SDs are below. Mean fold AP and pooled AP are different summaries; each is labelled. The CSV also records fold recall/FPR/Brier means and SDs, plus paired differences from the EBM control.

| Procedure | TP fold mean ± SD | FP fold mean ± SD | AP fold mean ± SD |
| --- | --- | --- | --- |
| Logistic: existing inputs | 165.8 ± 3.96 | 141.2 ± 3.83 | 0.6546 ± 0.0215 |
| Logistic: + cashflow | 165.6 ± 4.22 | 141.6 ± 3.21 | 0.6543 ± 0.0211 |
| Shallow tree: + cashflow | 155.8 ± 3.83 | 136.2 ± 3.03 | 0.5759 ± 0.0130 |
| Random forest: + cashflow | 163.4 ± 4.56 | 142.8 ± 3.90 | 0.6839 ± 0.0110 |
| Histogram boosting: + cashflow | 162.4 ± 4.93 | 139.6 ± 3.51 | 0.6868 ± 0.0319 |
| Monotone histogram boosting | 163.0 ± 3.39 | 140.2 ± 3.63 | 0.6859 ± 0.0182 |
| Additive monotone histogram boosting | 161.4 ± 4.34 | 141.0 ± 3.67 | 0.6730 ± 0.0169 |
| EBM control: existing inputs | 164.4 ± 3.65 | 142.2 ± 4.09 | 0.6820 ± 0.0223 |
| EBM: + cashflow | 164.2 ± 3.70 | 141.8 ± 3.77 | 0.6785 ± 0.0208 |
| Regularised EBM: + cashflow | 164.0 ± 3.94 | 142.4 ± 4.51 | 0.6799 ± 0.0208 |
| Neural network: seed 42 | 164.6 ± 3.05 | 142.6 ± 4.62 | 0.6895 ± 0.0235 |
| Neural network: seed 43 | 165.0 ± 4.42 | 143.2 ± 5.81 | 0.6844 ± 0.0251 |
| Neural network: seed 44 | 164.2 ± 3.56 | 141.2 ± 3.49 | 0.6805 ± 0.0131 |
| Neural network: mean of three seeds | 165.2 ± 3.96 | 142.6 ± 4.39 | 0.6926 ± 0.0188 |
| EBM configuration selected in inner folds | 164.2 ± 3.90 | 142.6 ± 4.51 | 0.6790 ± 0.0214 |
| Always approve predictor + repayment rule | 155.8 ± 3.83 | 136.2 ± 3.03 | 0.2554 ± 0.0005 |

These are descriptive measures: outer training sets overlap, the data is reused for development, and many candidates were examined. They do not establish a statistically certain or future improvement.

![Primary operating points](figures/primary_operating_points.png)

## Does logistic regression improve every applicant's outcome?

No. Compared with the EBM control under the primary procedure, logistic removes 17 EBM false flags but introduces 12 different ones. It detects 15 defaults missed by EBM, while missing eight defaults that EBM detected. Net totals improve by seven detections and five false flags, but **52 applicant decisions change**. Reducing false flags cannot mean that no applicant decisions change.

| Outer fold | Logistic TP | EBM TP | TP difference | Logistic FP | EBM FP | FP difference |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 169 | 167 | 2 | 143 | 147 | -4 |
| 2 | 168 | 164 | 4 | 142 | 143 | -1 |
| 3 | 161 | 160 | 1 | 146 | 145 | 1 |
| 4 | 169 | 169 | 0 | 136 | 138 | -2 |
| 5 | 162 | 162 | 0 | 139 | 138 | 1 |

The paired per-fold TP difference has mean +1.4 and SD 1.67; the FP difference has mean -1.0 and SD 2.12. In two folds logistic creates an extra false flag. Neither model dominates for every group or every individual. The simpler model deserves discussion under the assessment guidance, but the small effects and changed development procedure do not justify silently swapping the final application.

![Fold variation](figures/outer_fold_comparison.png)

## Sensitivity to the inner allowance

`model_5pct` limits model-only inner false flags over all non-defaults. `passer_1pct` and `passer_0_5pct` limit extra inner flags only among rule passers. Their combined rates must not be described as 5%, 1% or 0.5% overall.

| Procedure | Inner threshold rule | Detected defaults | False flags |
| --- | --- | --- | --- |
| Logistic: existing inputs | model_5pct | 838 | 725 |
| Logistic: existing inputs | passer_1pct | 829 | 706 |
| Logistic: existing inputs | passer_0_5pct | 811 | 692 |
| EBM control: existing inputs | model_5pct | 813 | 705 |
| EBM control: existing inputs | passer_1pct | 822 | 711 |
| EBM control: existing inputs | passer_0_5pct | 804 | 691 |
| Neural network: mean of three seeds | model_5pct | 827 | 710 |
| Neural network: mean of three seeds | passer_1pct | 826 | 713 |
| Neural network: mean of three seeds | passer_0_5pct | 808 | 694 |

The current app's **810 / 704** uses one previously selected pooled-development cut-off. It is a descriptive reference, not an identically nested comparison with these rows. The primary EBM control is **822 / 711**, rather than 810 / 704. This scope difference must remain visible when discussing a prospective replacement.

## Can the current EBM cut-off remove false flags without losing detections?

An additional **post-run exploratory** check held the saved current EBM probabilities and repayment rule fixed, then inspected higher cut-offs. On these reused development predictions, **0.56204862844652348** gives **810 TP / 703 FP**: one fewer false flag with the same 810 detections. The live cut-off remains **0.5499752098111433**.

This one-record gap was found after looking at outcomes. It is not independently validated and does not guarantee no additional missed defaults on future applications. More substantial reductions lose detections: around 0.575742 there are 808 detections and 700 false flags. Removing all 23 model-added false flags would leave the rule alone at 779 / 681. Raising the cut-off cannot recover the 681 non-defaults already declined by the rule.

![Current cut-off trade-off](figures/current_cutoff_tradeoff.png)

## Low-income / very-large-loan behaviour

The stress set includes £13,000 annual income with a £1,000,000 loan at all six supported terms, an exact repayment boundary, a £1 annual-income change across that boundary, expenses exhausting income, and loan-size sweeps at two incomes. There are 21 fictional records per outer model. These have no outcome labels and are behaviour checks, not measures of accuracy. The count of 30 below is six terms across five fitted outer models, not 30 independent applicants.

| Procedure | Model-only approvals / 30 | Combined approvals / 30 |
| --- | --- | --- |
| EBM: + cashflow | 30 | 0 |
| EBM control: existing inputs | 30 | 0 |
| EBM configuration selected in inner folds | 30 | 0 |
| Regularised EBM: + cashflow | 30 | 0 |
| Random forest: + cashflow | 0 | 0 |
| Additive monotone histogram boosting | 30 | 0 |
| Histogram boosting: + cashflow | 30 | 0 |
| Monotone histogram boosting | 20 | 0 |
| Logistic: + cashflow | 0 | 0 |
| Logistic: existing inputs | 0 | 0 |
| Always approve predictor + repayment rule | 30 | 0 |
| Neural network: seed 42 | 3 | 0 |
| Neural network: seed 43 | 7 | 0 |
| Neural network: seed 44 | 9 | 0 |
| Neural network: mean of three seeds | 1 | 0 |
| Shallow tree: + cashflow | 24 | 0 |

All 5,040 stress procedure/regime combinations obey the unchanged gate; no rule failure is approved. The equality case declines and the £1 extra-income case passes the gate. Its eventual model decision may still be a decline. Some standalone models, including the EBM, still approve all 30 very-large-loan configurations under the primary cut-off. Their probabilities must not be treated as validated extrapolations. Directional terms and more engineered features do not remove this limitation; the deterministic rule remains separate and its reason needs explaining separately from SHAP.

## Group consequences

The complete [group CSV](../../experiments/income_loan_followup/results/group_metrics.csv) includes all five audit attributes: age bands, sex, marital status, residency status and housing status. It records group sizes, class denominators, default and decline rates, FPR, FNR, fixed-prediction Wilson FPR intervals and a warning when either class has fewer than 50 records. Selected primary comparisons follow.

| Procedure | Group | Applicants | Defaults | Non-defaults | FP | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic: existing inputs | Female | 2335 | 635 | 1700 | 370 | 21.76% | 30.24% |
| Logistic: existing inputs | Male | 2465 | 591 | 1874 | 336 | 17.93% | 34.69% |
| Logistic: existing inputs | Living with family | 661 | 157 | 504 | 54 | 10.71% | 63.69% |
| Logistic: existing inputs | Mortgage | 1412 | 182 | 1230 | 70 | 5.69% | 70.33% |
| Logistic: existing inputs | Owner | 458 | 61 | 397 | 16 | 4.03% | 83.61% |
| Logistic: existing inputs | Renting | 2269 | 826 | 1443 | 566 | 39.22% | 14.29% |
| EBM control: existing inputs | Female | 2335 | 635 | 1700 | 371 | 21.82% | 30.87% |
| EBM control: existing inputs | Male | 2465 | 591 | 1874 | 340 | 18.14% | 35.19% |
| EBM control: existing inputs | Living with family | 661 | 157 | 504 | 54 | 10.71% | 63.06% |
| EBM control: existing inputs | Mortgage | 1412 | 182 | 1230 | 74 | 6.02% | 70.88% |
| EBM control: existing inputs | Owner | 458 | 61 | 397 | 19 | 4.79% | 85.25% |
| EBM control: existing inputs | Renting | 2269 | 826 | 1443 | 564 | 39.09% | 15.01% |

For renters, logistic's FPR is slightly higher than the EBM control despite the better overall total. Large housing differences remain under both models. The rule alone already declines 551 / 1,443 renting non-defaults (38.18%), compared with 63 / 1,230 for mortgage holders (5.12%). Excluding audit attributes does not eliminate proxy effects or make the policy fair. This study provides no new intersectional analysis; the current-policy sex-by-housing analysis remains in [study 22](../22_feedback/application_policy_intersections.csv). Group comparisons are exploratory, small classes are uncertain, labels are synthetic, and the intervals omit fitting/selection uncertainty. These findings do not establish legal compliance.

## A current failure to demonstrate

[APP-005602](../../experiments/income_loan_followup/results/current_bad_case.md) is a development non-default that passes the repayment rule but is declined by both its outer model and the current saved full-development model. Its 20 inputs, current notice and technical explanation are saved separately. The outer prediction and full-development app score differ and must be labelled honestly. This supplies a current failure example; the previously fixed million-pound approval should be shown as a resolved boundary problem, not as the only remaining error.

## Conclusion and next decision

Retain the current application while reviewing the evidence. The EBM cashflow and regularisation changes did not improve the primary results. Logistic is the strongest simple alternative for the new primary operating point; the neural ensemble is a ranking benchmark. No replacement can solve the dominant rule-imposed false flags by itself, and none has a new independent final evaluation.

A justified next release would need an explicit choice of what default risk and affordability each mean, an agreed operating objective, a frozen candidate and cut-off, matching model/SHAP/LIME references, renewed group and input checks, and a transparent validation plan acknowledging that the original reserved sample has already been used. It must not re-use that sample and describe the result as a new untouched final test. The experiment is evidence for this decision, not authority to weaken repayment protection or deploy a new model.

## Files and reproduction

See the [experiment README](../../experiments/income_loan_followup/README.md) for commands and file purposes. [Verification](../../experiments/income_loan_followup/results/verification.json) checks 260 fit memberships, 76,800 predictions, 96 summaries, 480 fold rows, 1,824 group rows and 5,040 stress rows. These are checks of experiment implementation and arithmetic, not predictive successes.

The estimator options follow the [scikit-learn 1.7 histogram-boosting documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html) and [InterpretML EBM API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html). Intrinsic interpretability here concerns readability of the fitted function in transformed inputs; monotonic terms alone do not prove every raw-input behaviour or legal compliance.
