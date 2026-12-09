# CreditSense model card

Implementation review: 27 November 2026; application policy updated 6 December 2026

Frozen predictor assessment: 26 November 2026

This card describes the saved additive Explainable Boosting Machine used by the local CreditSense application. It is an educational prototype using synthetic UK loan applications. It supports assessment and discussion of credit-risk modelling, explanations and the consequences of application rules. It is not approved for decisions about real borrowers.

## Intended use and affected people

The model estimates the probability of a recorded default within 24 months from the application inputs. Its recommendation is separate from the customer application's binary result: the latter can also decline because of a separate narrow repayment guard. The current customer interface has no pending-review status or staff-outcome controls. The intended users are the student developer and assessor; a hypothetical lender, its applicants and its reviewers are the audiences used to evaluate the design.

An applicant wrongly flagged as high risk could lose access to credit. An applicant whose default is missed could be offered debt they cannot manage, while the lender could suffer a loss. A non-default label establishes no recorded default in the first 24 months, not repayment of the entire loan. Requested principal is not a measured financial loss.

## Data and preparation

The course supplies 6,000 synthetic applications with 25 candidate inputs, an application identifier and the binary target `default_within_24m`. The original files are retained unchanged. A stratified 80/20 split with seed 42 gives 4,800 development and 1,200 reserved test records. The reserved sample is from the same synthetic dataset; it is not an external, temporal or real-population validation.

Twenty application inputs are used for prediction. The identifier, target and five course-marked audit attributes are excluded from the predictor. Age, sex, marital status, residency status and housing status are retained separately for auditing. A course audit label does not itself define a legally protected characteristic. Excluding these columns cannot remove information carried by proxies.

The saved pipeline includes all preparation. It preserves genuine structural zeros, uses the development median among account holders for missing savings and the development median for missing address tenure, encodes binary answers and categorical levels, and adds debt-to-income, expenses-to-monthly-income and principal-repayment-to-monthly-income ratios. Unsupported categories and invalid inputs fail clearly. The EBM uses unscaled numeric inputs. Twenty raw inputs become 48 transformed inputs. The principal-only repayment ratio excludes interest and fees.

## Current application policy — narrow repayment guard from 6 December

The saved predictor and cut-off are unchanged. `src/model/application_policy.py` declines a request if the model reaches its cut-off, if the monthly principal alone (loan amount divided by term) reaches gross monthly income, or if income or the loan amount is outside the development data (income £6,500 to £171,520, loan up to £45,000), overall or for the applicant's employment status. An out-of-range decline says that a real lender would pass the case to a person, because the demonstration has no review stage. Equality counts as reaching income. Model reasons and the guard's reason are kept separate, and the customer receives Approved or Declined with plain-English reasons for either result.

The guard is not an affordability or creditworthiness assessment. It ignores tax, interest, fees and declared expenses, and passing it does not establish affordability. It stops two failures: a loan that could not be repaid even with no other spending, and a request where the model's estimate is unsupported. A £1 million request on £13,000 income is declined at every term, although the fixed EBM gives it an approving score because its end-bin effects plateau.

From 27 November to 6 December the app used a broader rule that also counted declared expenses. I replaced it because of its cost on development data, set out in the [before-and-after audit](../26_repayment_guard/repayment_guard.md), which joins saved out-of-fold scores to development inputs without fitting, rescoring or opening the reserved split:

| Development policy | Defaults caught | False flags | Defaults missed | Correct non-default decisions | FPR | Recall | Renting minus mortgage FPR gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed predictor only | 511 | 178 | 715 | 3,396 | 4.98% | 41.68% | 8.31 points |
| Predictor plus broad rule (27 November, replaced) | 810 | 704 | 416 | 2,870 | 19.70% | 66.07% | 33.10 points |
| Predictor plus narrow guard (current) | 511 | 178 | 715 | 3,396 | 4.98% | 41.68% | 8.31 points |

The broad rule's 825 extra declines included 299 recorded defaults and 526 recorded non-defaults, and it declined 54.3% of renters. The narrow guard adds no development declines, by construction: the range comes from the same applications and none has principal alone at or above gross monthly income. Its behaviour on out-of-range requests cannot be measured on this data, and the reserved results remain model-only. These are development consequences, not independent validation.

## Frozen model and explanation

The selected EBM has no interaction terms, eight outer bags, a learning rate of 0.02, up to 5,000 rounds, early stopping after 50 rounds, and seed 42. Seven selected effects are constrained to increase and two to decrease. The saved constraint checks establish 48 single-input terms and the stated directions; the native contributions reconstruct the log-odds.

The decision cut-off is fixed at **0.5499752098111433**. A score at or above it produces a model recommendation to decline. It was chosen to keep development false flags within 5% of recorded non-defaults. That development rule is not a guarantee about the reserved sample or future applications.

The live explanation uses SHAP's AdditiveExplainer with all 4,800 transformed development records as the background. Its baseline is the mean fitted development log-odds, approximately -1.477069. The 48 SHAP contributions plus that baseline reconstruct the model log-odds; the logistic function converts that score to probability. Independent masking of transformed categories and ratios does not preserve all dependencies. The explanation describes this predictor and is not a causal account of default.

Four additional saved seed refits support the earlier decline-reason stability check. The range across five fits is sensitivity to seeds, not a confidence interval. The applicant notice uses everyday reasons and next steps without model scores or probabilities. Suggested single changes are recalculated through the saved pipeline and checked against the application rule, hold other inputs fixed and do not guarantee affordability, a real approval or an achievable personal action.

Optional LIME in `src/explain/explain_ebm_lime.py` uses 5,000 generated neighbours based on the 20 raw inputs, projected into supported application values before the saved pipeline is called. Its local probability surrogate and diagram are approximate. Neighbourhood fit and held-out-neighbourhood error concern the surrogate, not credit-risk performance on real applicants. SHAP remains the exact model-score explanation on the stated log-odds scale; LIME uses probability units and a different baseline. Neither explains the separate arithmetic veto, which is displayed as its own calculation.

Global SHAP in `src/explain/global_ebm_shap.py` aggregates signed transformed effects into reason groups for each of all 4,800 development records, then reports mean absolute group contributions. This describes the fitted predictor across that reference population, not an individual decision, causal effects or an independent predictive evaluation.

## Frozen predictor evaluation — 26 November

All three choices below were declared before this final predictive evaluation. Earlier split-integrity checks had inspected the reserved file structurally. Neither pipeline was refitted, no cut-off was changed, and the comparison was not used to select a replacement after seeing test results. The majority reference always recommends approval and uses the development default prevalence as its constant probability. It misses every recorded default.

| Frozen choice | Cut-off | Defaults caught | False flags | Defaults missed | Correct non-default decisions | Precision | Recall | FPR | ROC-AUC | Average precision | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Selected EBM | 0.549975 | 130 | 49 | 177 | 844 | 72.63% | 42.35% | 5.49% | 0.8251 | 0.6568 | 0.1352 |
| Saved logistic comparator | 0.557535 | 116 | 54 | 191 | 839 | 68.24% | 37.79% | 6.05% | 0.8120 | 0.6150 | 0.1425 |
| Majority reference | 0.500000 | 0 | 0 | 307 | 893 | undefined | 0.00% | 0.00% | 0.5000 | 0.2558 | 0.1904 |

The final reserved sample has 1,200 records: 307 defaults and 893 recorded non-defaults. These counts describe the frozen model recommendation alone. They do not measure the 27 November combined application policy. The selected EBM's accuracy is 81.17%, but the 42.35% recall means it still misses 177 of 307 defaults. It caught 14 more defaults with five fewer false flags than the frozen logistic comparator on this sample. This is a descriptive comparison, not a significance test or evidence against the unavailable incumbent rules.

The selected FPR is 5.49% (95% Wilson interval 4.18% to 7.18%); recall is 42.35% (36.95% to 47.93%); precision is 72.63% (65.67% to 78.63%). The observed reserved FPR exceeds the 5% development allowance. The cut-off remains unchanged; the interval is conditional on this frozen model and excludes fitting or data-generation uncertainty.

Development out-of-fold evidence remains separate: 511 detected defaults, 178 false flags, 715 missed defaults and 3,396 correct non-default decisions across 4,800 records. The common cut-off was selected on those same pooled development scores.

The frozen model SHA-256 is `f9bd3f9737cfcef92983c89f5cd6bc40ac91fee8c5655f210d98ae0be708fb9d`. The freeze was recorded at `2026-11-26T11:29:45.318441+00:00`; the evaluation completion time and full artefact, source and data hashes are retained in study 19.

## Fairness and historical review evidence

On the reserved sample, the historical 26 November review rule would have referred 105 of 179 model declines, including 33 of 49 false flags and 72 recorded defaults. No reviewer outcome was measured. It would be incorrect to report those 33 referrals as corrected errors.

| Reserved group | Applicants | Defaults | Non-defaults | False flags / non-defaults | FPR | Missed defaults / defaults | FNR | Class-count warning |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| Female | 586 | 163 | 423 | 25/423 | 5.91% | 92/163 | 56.44% | At least 50 in each class |
| Male | 614 | 144 | 470 | 24/470 | 5.11% | 85/144 | 59.03% | At least 50 in each class |
| Living with family | 179 | 38 | 141 | 5/141 | 3.55% | 26/38 | 68.42% | Small class: inconclusive |
| Mortgage | 337 | 44 | 293 | 6/293 | 2.05% | 36/44 | 81.82% | Small class: inconclusive |
| Owner | 105 | 15 | 90 | 0/90 | 0.00% | 11/15 | 73.33% | Small class: inconclusive |
| Renting | 579 | 210 | 369 | 38/369 | 10.30% | 104/210 | 49.52% | At least 50 in each class |

The reserved Female minus Male FPR gap is +0.80 percentage points (95% Newcombe interval -2.23 to +3.94); its uncertainty is not proof that disadvantage is absent. The Renting minus Mortgage gap is +8.25 points (+4.67 to +11.94). The mortgage group has fewer than 50 recorded defaults, so that comparison carries a small-class warning. The full tables cover all five audit attributes and give intervals and denominators. These audit findings do not establish fairness for a real population. On development data the FPR also fell with age, from 5.59% (48/859) at 25–34 to 2.86% (10/350) at 55–64, alongside lower recorded default rates; under-25s and those aged 65 and over are too few to judge. The false-negative rate runs the other way to the FPR by housing: the model missed 82.42% (150/182) of mortgage holders' development defaults against 46.49% (384/826) of renters'.

The former route covered model declines from the cut-off to, but excluding, ten percentage points above it, plus declined applications with unemployed or zero-hours employment. Its session-only demonstration did not establish meaningful operational oversight. Those controls were removed from the customer interface on 27 November; the historical policy and coverage studies remain available. No authenticated reviewer, durable decision record, external notification or operational challenge service is implemented. Removing the form does not remove safeguards that would need assessing before real use.

The reserved group table above and its intervals concern the frozen predictor only. On development data the current guard adds no declines, so its [group results](../26_repayment_guard/repayment_guard_groups.csv) and [sex-by-housing intersections](../26_repayment_guard/repayment_guard_intersections.csv) equal the model's; study 22 keeps the [broad 27 November rule's group results](../22_feedback/application_policy_groups.csv) as history. The guard was introduced after the reserved assessment; these tables are descriptive development evidence, not independent policy validation. The fairness tab distinguishes those scopes.

The audit reports sizes, recorded default rates, model-decline rates and both class-specific error rates for all five audit attributes, with denominators and 95% intervals. Class counts below 50 are marked inconclusive. The intervals condition on the frozen model and cut-off and omit fitting and selection uncertainty. Multiple group comparisons are exploratory and have no multiplicity correction. Sex-by-housing and band-calibration development checks are retained in study 17. Group averages alone do not establish calibration throughout the score range.

## Limits and unsuitable uses

- Do not use the prototype to approve or refuse a real loan, assess legal compliance or infer an applicant's character or causal responsibility.
- The app takes credit history, previous declined applications and current account status on the applicant's word. A real lender would take them from a credit reference agency and bank data. Removing them lowered average precision on every fold split ([experiment 5](../../experiments/post_freeze_checks/results/exp5_self_declared_fields/report.md)), so the model keeps them.
- Synthetic labels and unknown generation assumptions limit transfer to a real lending population. Random splitting does not measure future economic change or policy shift.
- Real default labels depend on who was lent to before and on what terms, so they can carry past lending choices (historical bias). In use, applicants the model declines would build no repayment record with Meridian, so later training data would hold fewer outcomes for the groups it already flags most, such as renters (feedback bias). Running in shadow mode and treating declined applicants' outcomes as unobserved (see Governance below) limit this; retraining on approved loans alone would not.
- The development data were reused across exploratory comparisons. The final common cut-off was chosen on pooled development out-of-fold scores; those development errors are not independent final-test evidence.
- False negatives, false positives and subgroup disparities remain. Small reserved-test groups can produce wide intervals or undefined rates.
- The 55% cut-off favours not wrongly declining people who would repay. On development data a 30% cut-off would catch about 71% of defaults but decline about 31% of renters who would repay; controlling for housing in training reduced renters' false flags at the same budget but has no independent test (Entry 62). Meridian should set the cut-off from its own loss figures.
- The model lacks a complete lending affordability assessment, verified income/outgoings, interest/fees, prospective economic validation and the actual 2011 rules-system benchmark. The project does not establish superiority over Meridian's real incumbent process.
- Input explanations, a fairness table, an arithmetic veto or a binary decision screen do not establish lawful processing, non-discrimination or effective human involvement.
- The narrow repayment guard has no development evidence of its own beyond adding no declines; how it treats out-of-range requests is untested. The broad 27 November rule it replaced substantially increased development false flags, especially for renters.

## Governance and maintenance

In real lending, declined applicants do not receive the refused loan, so their counterfactual default outcomes are not observed. Mature approved-loan outcomes alone cannot establish whole-applicant false-positive rates or the impact of refusals. The monitoring plan keeps this selective-label limitation explicit.

The [regulatory assessment](regulatory_assessment.md) separates the current UK scenario from the EU framework used in the assignment. It identifies implemented evidence and controls still required for real use. The [monitoring plan](monitoring_plan.md) defines proposed pre-outcome and mature-outcome signals, owners, review triggers and actions. These are documented controls; the current app does not implement a production monitoring service.

Before real lending use, the lender would need accountable model-risk, credit-risk, compliance, data-protection, operational and review owners. No such operational approval or independent validation has been obtained here.

The frozen evaluation record identifies the exact model, preprocessing, policies and data used. Once the reserved sample has been evaluated, it remains held-out evidence for this frozen version. Changing the model, preparation, cut-off or application-decision rule requires genuinely new validation evidence and must be labelled as subsequent development.

## Evidence

- [Final reserved evaluation](../19_final_test/final_evaluation.md) and its frozen protocol and output metadata.
- [Development selection and constraint](../14_final_model/final_model.md).
- [Seed reason stability](../15_explanation_stability/explanation_stability.md).
- [Proxy and mitigation comparisons](../16_proxy_fairness/proxy_fairness.md).
- [Intersectional and calibration development audit](../17_fairness_extensions/fairness_extensions.md).
- [Actual live SHAP execution check](../18_app_improvements/live_explanation_check.json).

- [27 November application changes](../22_feedback/feedback_changes.md), [synthetic regressions](../22_feedback/affordability_examples/regression_examples.md) and [separate policy development audit](../22_feedback/application_policy_development.md).
