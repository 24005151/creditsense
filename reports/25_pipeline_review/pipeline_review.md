# Whole-pipeline development review

27 November 2026. The live app, saved predictor, cut-off and explanation references remain unchanged. The original reserved evaluation was not repeated. An offline training-output protection fix was implemented separately; it does not change predictions.

## Results and decision

Observed primary improvements against the corresponding family control: EBM: passer weights 4:1 (+1 detections, -6 false flags versus EBM control).

None of those comparisons retained a no-worse detection/false-flag trade-off against its own family control under both allowances.

The most promising new EBM candidate gives passing applicants more fitting weight: **823 detected defaults / 705 false flags**, versus **822 / 711** for the EBM control. Passer AP rises from **0.3608 to 0.3727**, and passer Brier falls from **0.10165 to 0.10062**. At the stricter allowance it gives **807 / 692**, compared with **804 / 691**: three extra detections and one extra false flag. The primary gain is useful evidence, but not a consistent false-flag reduction at both operating points.

Those net primary improvements remove ten old false flags but introduce four others, and gain eight detections while losing seven earlier detections. The weighted logistic candidate gives 823/704, but its own unweighted control gives 829/706; two fewer false flags cost six detections. Counting false flags alone would hide that trade-off.

All results below are further development after prior model searches and the completed frozen-model reserved evaluation. They do not establish a new independently validated winner. The fixed repayment rule imposes **681 non-default declines** before any risk-stage contribution; none of these training changes can remove that floor while preserving the rule.

The full [pipeline audit](pipeline_audit.md) covers input validation, preprocessing, training, selection, explanations, customer notices and reproduction. The results here test the most useful remaining model hypotheses, rather than repeating the negative preprocessing trials.

## Why change the training objective?

The repayment rule already determines 1,460 of 4,800 development decisions. Of the remaining **3,340 passers**, 447 default and 2,893 do not: a **13.38%** recorded default rate, compared with 25.54% over all development records. The classifier can add decisions only among passers. Earlier studies selected cut-offs for that population, but fitted models on everyone.

This study tests focusing fitting on that population, changing only regularisation, and reducing overlapping raw/ratio inputs. It does not discard failed-rule records from the final outcome counts or alter their labels. Their decisions still count in every combined confusion matrix and group analysis.

## Fixed candidates and controls

- **EBM 2×2:** original 48-input model; lambda 5 alone; passer weights alone; both changes. All other settings and nine financial directions remain fixed.
- **Weights:** raw 4:1 for passing versus failing training inputs, normalised to mean 1 separately within each fitting subset. This keeps total weight fixed and avoids changing regularisation merely through a larger total. Preprocessing medians are unweighted and remain fitting-only. The estimator may use weights in its binning/fitting; this is a complete training treatment, not a causal claim about one internal mechanism. Four is an experimental probe, not an agreed lender cost.
- **Conditional EBM/logistic:** fit the entire pipeline only on passers in each inner/outer fitting partition. Medians and logistic scaling use those fitting passers only.
- **EBM financial ablation:** retain income, savings, term and all three ratios; remove raw existing debt, monthly expenses and loan amount from the predictor columns. The original 20 inputs still validate the record, derive ratios and operate the rule. There are 45 fitted terms and six retained constrained directions, compared with 48 and nine for other EBMs.
- **Logistic controls:** original 48-input C=1 pipeline, its weighted counterpart and its conditional counterpart. They remain additive, but their coefficients are not constrained to reproduce the EBM's nine directions.
- **Naive control:** the repayment rule alone, with a risk stage that always approves.

Every EBM retains no interactions and passes its stated retained-direction checks. No new model or explanation reference is saved as a deployment artifact.

## Validation and probability scope

Five stratified outer folds use seed 42; three inner folds use seed 42 + outer-fold number. Actual fitting populations and weights are chosen from fitting inputs only. Every preprocessor, model and threshold is fitted/selected without the corresponding outer validation row. There were **180 base fits in 213.8 seconds**. Fit warnings: **0**.

The primary threshold allows at most 1% additional inner non-default flags among passers; the secondary allowance is 0.5%. These are experimental selection scenarios, not guaranteed future FPRs or agreed lending costs. The rule-alone cutoff is infinity and generates no risk-stage declines.

For every procedure, this experiment requests a risk score **only after the rule passes**. Failed-rule records have `riskstage_scored=False` and a missing probability, not an invented zero. Thus AP, AUC and Brier below refer **only to rule passers**, while TP/FP/FN/TN describe all 4,800 combined decisions. A conditional expert has no validated risk estimate for rule failures. The narrower scope is an important limitation against the brief's all-applicant risk/explanation requirement; it is not an automatic replacement for the current application.

Passer AP must not be compared directly with the earlier whole-population AP of about 0.68–0.69: the populations and default rates differ. The earlier EBM and logistic control probabilities/decisions reproduce on the common scored domain to maximum absolute errors 0 and 0. Their combined primary totals remain **822/711** and **829/706**. The current app's one saved pooled-development cut-off still gives **810/704**; that is a different threshold-selection scope.

## Primary outer results

| Procedure | Defaults detected | False flags | Defaults missed | Extra TP after rule | Extra FP after rule | Passer AP | Passer Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EBM control | 822 | 711 | 404 | 43 | 30 | 0.3608 | 0.1016 |
| EBM: lambda 5 | 817 | 708 | 409 | 38 | 27 | 0.3606 | 0.1016 |
| EBM: passer weights 4:1 | 823 | 705 | 403 | 44 | 24 | 0.3727 | 0.1006 |
| EBM: lambda 5 + weights | 828 | 712 | 398 | 49 | 31 | 0.3733 | 0.1007 |
| EBM: trained on passers | 821 | 706 | 405 | 42 | 25 | 0.3683 | 0.1011 |
| EBM: remove three raw burdens | 818 | 708 | 408 | 39 | 27 | 0.3651 | 0.1012 |
| Logistic control | 829 | 706 | 397 | 50 | 25 | 0.3738 | 0.1030 |
| Logistic: passer weights 4:1 | 823 | 704 | 403 | 44 | 23 | 0.3777 | 0.1009 |
| Logistic: trained on passers | 819 | 710 | 407 | 40 | 29 | 0.3763 | 0.1004 |
| Repayment rule alone | 779 | 681 | 447 | 0 | 0 | 0.1306 | 0.1159 |

The rule contributes 779 detected defaults and 681 false flags. Extra TP/FP columns show only the additional classifier decisions among passers. A non-default label means no recorded default within 24 months; it does not prove full repayment or actual affordability.

![Pipeline changes](figures/pipeline_comparison.png)

Each outer fold has 960 held-out records. Fold means and sample SDs follow; these describe spread and are not confidence intervals.

| Procedure | TP fold mean ± SD | FP fold mean ± SD | Passer AP fold mean ± SD |
| --- | --- | --- | --- |
| EBM control | 164.4 ± 3.65 | 142.2 ± 4.09 | 0.3695 ± 0.0377 |
| EBM: lambda 5 | 163.4 ± 5.03 | 141.6 ± 4.04 | 0.3712 ± 0.0390 |
| EBM: passer weights 4:1 | 164.6 ± 2.51 | 141.0 ± 3.74 | 0.3825 ± 0.0516 |
| EBM: lambda 5 + weights | 165.6 ± 3.51 | 142.4 ± 4.16 | 0.3857 ± 0.0472 |
| EBM: trained on passers | 164.2 ± 2.59 | 141.2 ± 3.11 | 0.3764 ± 0.0476 |
| EBM: remove three raw burdens | 163.6 ± 2.88 | 141.6 ± 4.88 | 0.3744 ± 0.0422 |
| Logistic control | 165.8 ± 3.96 | 141.2 ± 3.83 | 0.3845 ± 0.0422 |
| Logistic: passer weights 4:1 | 164.6 ± 3.58 | 140.8 ± 4.32 | 0.3941 ± 0.0491 |
| Logistic: trained on passers | 163.8 ± 2.95 | 142.0 ± 6.20 | 0.3929 ± 0.0554 |
| Repayment rule alone | 155.8 ± 3.83 | 136.2 ± 3.03 | 0.1338 ± 0.0056 |

## Stricter secondary allowance

| Procedure | Defaults detected | False flags | Extra TP | Extra FP |
| --- | --- | --- | --- | --- |
| EBM control | 804 | 691 | 25 | 10 |
| EBM: lambda 5 | 804 | 692 | 25 | 11 |
| EBM: passer weights 4:1 | 807 | 692 | 28 | 11 |
| EBM: lambda 5 + weights | 805 | 690 | 26 | 9 |
| EBM: trained on passers | 808 | 697 | 29 | 16 |
| EBM: remove three raw burdens | 804 | 692 | 25 | 11 |
| Logistic control | 811 | 692 | 32 | 11 |
| Logistic: passer weights 4:1 | 807 | 693 | 28 | 12 |
| Logistic: trained on passers | 804 | 697 | 25 | 16 |
| Repayment rule alone | 779 | 681 | 0 | 0 |

## Compare each change with its own family

| Procedure | Family control | Primary TP change | Primary FP change | Stricter TP change | Stricter FP change |
| --- | --- | --- | --- | --- | --- |
| EBM: lambda 5 | EBM control | -5 | -3 | 0 | 1 |
| EBM: passer weights 4:1 | EBM control | 1 | -6 | 3 | 1 |
| EBM: lambda 5 + weights | EBM control | 6 | 1 | 1 | -1 |
| EBM: trained on passers | EBM control | -1 | -5 | 4 | 6 |
| EBM: remove three raw burdens | EBM control | -4 | -3 | 0 | 1 |
| Logistic: passer weights 4:1 | Logistic control | -6 | -2 | -4 | 1 |
| Logistic: trained on passers | Logistic control | -10 | 4 | -7 | 5 |

None of those comparisons retained a no-worse detection/false-flag trade-off against its own family control under both allowances.

The [summary CSV](../../experiments/pipeline_followup/results/summary.csv) additionally records paired fold differences from the EBM control. Because training partitions overlap, many related development candidates have been examined, and settings were informed by prior exploration, small differences are not evidence of a universally better model. Selecting a candidate after these results requires acknowledging selection uncertainty.

## Individual consequences

Compared with the EBM control at the primary allowance:

| Procedure | Old FP removed | New FP | New detections | Old detections lost | Changed decisions |
| --- | --- | --- | --- | --- | --- |
| EBM: lambda 5 | 5 | 2 | 2 | 7 | 16 |
| EBM: passer weights 4:1 | 10 | 4 | 8 | 7 | 29 |
| EBM: lambda 5 + weights | 6 | 7 | 11 | 5 | 29 |
| EBM: trained on passers | 16 | 11 | 14 | 15 | 56 |
| EBM: remove three raw burdens | 5 | 2 | 1 | 5 | 13 |
| Logistic control | 17 | 12 | 15 | 8 | 52 |
| Logistic: passer weights 4:1 | 15 | 8 | 9 | 8 | 40 |
| Logistic: trained on passers | 17 | 16 | 11 | 14 | 58 |
| Repayment rule alone | 30 | 0 | 0 | 43 | 73 |

Net improvements can move errors between applicants. More total detections do not mean every previously detected default remains detected. Removing a false flag changes a decision; no experiment establishes a future improvement without affecting any applicant.

## Group consequences

Selected primary rates follow. Female/Male FPR denominators are 1,700/1,874; Renting/Mortgage FPR denominators are 1,443/1,230. Renting/Mortgage FNR denominators are 826/182. All are complete-policy rates, including rule declines.

| Procedure | Female FPR | Male FPR | Renting FPR | Mortgage FPR | Renting FNR | Mortgage FNR |
| --- | --- | --- | --- | --- | --- | --- |
| EBM control | 21.82% | 18.14% | 39.09% | 6.02% | 15.01% | 70.88% |
| EBM: lambda 5 | 21.82% | 17.98% | 39.15% | 5.85% | 15.25% | 71.98% |
| EBM: passer weights 4:1 | 21.65% | 17.98% | 38.95% | 5.77% | 15.01% | 70.33% |
| EBM: lambda 5 + weights | 21.88% | 18.14% | 39.15% | 6.18% | 15.01% | 69.23% |
| EBM: trained on passers | 21.47% | 18.20% | 38.67% | 6.02% | 15.38% | 69.78% |
| EBM: remove three raw burdens | 21.82% | 17.98% | 39.09% | 5.85% | 15.25% | 71.43% |
| Logistic control | 21.76% | 17.93% | 39.22% | 5.69% | 14.29% | 70.33% |
| Logistic: passer weights 4:1 | 21.59% | 17.98% | 39.09% | 5.61% | 14.89% | 71.43% |
| Logistic: trained on passers | 21.76% | 18.14% | 39.02% | 5.85% | 15.25% | 69.78% |
| Repayment rule alone | 20.88% | 17.40% | 38.18% | 5.12% | 17.43% | 75.27% |

The [complete group CSV](../../experiments/pipeline_followup/results/group_metrics.csv) gives all five audit attributes, group sizes/default/decline rates, class denominators, FPR/FNR intervals and small-class warnings, plus conditional-stage metrics where defined. Improved pooled counts do not establish improved fairness. Conditioning on the gate may expose additional selection differences between groups. The rule's housing disparities remain, and synthetic labels and small groups limit conclusions. No new intersectional analysis or legal-compliance claim is made here.

## Behaviour checks

There are 2,100 procedure/fold/allowance outcomes for the same 21 fictional boundary and loan-sweep records. All failed-rule cases decline, including the £13,000 income/£1 million loan examples and exact equality. Failed-rule risk estimates are deliberately not requested by this experimental workflow. The £1 higher-income boundary case passes the rule but can still be declined by a classifier. These cases have no outcome labels and are not accuracy measurements.

## Software improvements and pending application work

The offline training utility now refuses existing model, seed and report outputs before fitting, supports fresh version paths, dates new runs in Europe/London and avoids regenerating claims that the original reserved sample is untouched. The existing frozen reports were not regenerated. Forty-five focused tests passed: 16 new experiment checks, 20 output-protection tests and nine existing final-model tests, including training a small invented development version into temporary paths. These are software checks, not predictive successes.

After integration into the actual project, **58 tests passed**, including the same 45 checks and 13 existing reserved-evaluation infrastructure tests using invented cohorts. The real reserved sample was not evaluated again. The [evidence index](evidence.md) distinguishes the focused, terminal and integrated logs and records the default-training refusal check.

The application audit identified separate improvements: make LIME run on request, display its surrogate intercept and full reconstruction, show unsupported-input limitations plainly to customers, and add a person-review request route while retaining binary outcomes. Those UI changes remain pending. The 26 November fresh-install report remains historical; the final selected release needs its own clean-install/startup/notice check.

## Conclusion

Observed primary improvements against the corresponding family control: EBM: passer weights 4:1 (+1 detections, -6 false flags versus EBM control).

None of those comparisons retained a no-worse detection/false-flag trade-off against its own family control under both allowances.

Retain the current live artifacts while reviewing this evidence. Any replacement needs a declared risk domain, final operating objective, matching model/policy/explanation references, renewed group checks and a validation plan that does not reuse the already-seen reserved sample as a new untouched test. No model improvement should be claimed by deleting rule declines from the totals, weakening the repayment rule silently, or reporting the software-test pass rate as predictive accuracy.

## Evidence and reproduction

[Experiment README](../../experiments/pipeline_followup/README.md) · [Before-fit receipt](../../experiments/pipeline_followup/results/run_started.json) · [Metadata](../../experiments/pipeline_followup/results/metadata.json) · [Independent verification](../../experiments/pipeline_followup/results/verification.json) · [Software tests](../../experiments/pipeline_followup/results/software-tests.txt) · [Training log](../../experiments/pipeline_followup/results/training-log.txt).

Estimator interfaces were checked against the primary [InterpretML EBM API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) and [scikit-learn 1.7 LogisticRegression API](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html). The result tables and figures come from this development run, not those sources.
