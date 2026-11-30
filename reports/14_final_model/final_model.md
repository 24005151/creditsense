# Final model and cutoff

Model selection date: 2026-11-23

Application-policy note updated: 2026-11-27

I selected an additive Explainable Boosting Machine (EBM) with the repayment-to-income ratio and monotone shape constraints. This report records the constraint test, the cutoff, the held-out errors, what those errors mean and the group results for this model. The figures in this report are development results. The reserved split was excluded from fitting and selection. After freezing this version on 26 November, I completed its once-only predictive assessment separately in [the final reserved evaluation](../19_final_test/final_evaluation.md).

## 27 November application policy

The saved predictor and its cut-off below remain unchanged. The customer app now returns Approved or Declined without staff-review controls. It combines this model recommendation with a separate lower-bound rule: declared monthly expenses plus principal divided by term must leave some gross monthly income. Equality fails. This catches the synthetic £13,000-income/£1 million-loan approval even when the model score is below its cut-off.

This rule does not establish full affordability: tax, interest, fees and any debt servicing or dependant costs absent from declared expenses are not supplied. No product maximum or tuned income multiple has been imposed. The development loan range is £800–£45,000, so model probabilities for a £1 million request are unsupported extrapolation. Monotone model effects can plateau and do not themselves guarantee an affordable decision. [Regression evidence](../22_feedback/affordability_examples/regression_examples.md) · [Application changes and separate development audit](../22_feedback/feedback_changes.md)

All development counts and group tables below describe the predictor at its fixed cut-off. The 26 November reserved result of 130 caught defaults and 49 false flags is also model-only. Neither validates the new application rule. Earlier review bands remain historical proposals, not the current customer workflow; operational human-intervention and challenge safeguards would still need designing before any real use.

The [27 November combined-policy development audit](../22_feedback/application_policy_development.md) reports 810 detected defaults and 704 false flags, compared with 511 and 178 for the fixed predictor alone. FPR rises from 4.98% to 19.70% while recall rises from 41.68% to 66.07%. The 825 extra declines include 299 recorded defaults and 526 recorded non-defaults. This is a material trade-off, not an overall performance improvement, and the combined policy does not inherit the model-only 5% allowance. The audit uses saved development predictions and is not independent validation of the new rule.

## The model and the constraint it must pass

My design constraint is intrinsic interpretability, stated as a test of the saved model:

1. Every prediction is an intercept plus one contribution per transformed input, with no interaction terms.
2. Risk can only rise with late payments, existing debt, the two existing ratios, monthly expenses, the loan amount and the repayment ratio, and can only fall with income and savings.
3. The intercept plus the contributions reproduce the model's log-odds exactly, so the explanation is the calculation.

Result for the saved model: 48 terms, all single-input: yes. Each of the 9 constrained terms follows its direction with 0 changes of direction. Test passed: yes. Loan term, tenure and the categories are left free because their direction is not clear from their meaning alone. The EBM uses the shared preparation with unscaled numbers, because it groups each input into ranges.

## Why the constrained version rather than the unconstrained one

In the nested study, the unconstrained EBM with the ratio made 176 false flags and caught 523 defaults at the 5% allowance; the constrained version made 181 and caught 523. At 2.5% the figures were 86 and 404 against 85 and 404. Fold by fold, the constrained version's false flags differed by -1 to +3 at 5% and by -4 to +4 at 2.5%, so the pooled difference is within the variation between folds and changes direction between allowances.

The constraint has a small but consistent cost in ranking: average precision was lower in 5 of 5 folds, by 0.0044 on average. In return, every constrained effect moves in one defensible direction. Without the constraint, the curves changed direction on average 74 times for monthly_expenses_gbp, 32 times for loan_amount_gbp, 26 times for expenses_to_monthly_income, 19 times for savings_balance_gbp. An applicant could then be told that borrowing less, or having lower expenses, raised their risk, and the suggested changes in the notice could point the wrong way. Where the difference between models is within fold-to-fold variation, I prefer the one whose logic can be stated as rules.

## The cutoff

I kept the rule used for the earlier candidate: flag no more than 5% of development applicants labelled as non-defaulting. With 3,574 non-defaulters that allows 178 false flags, which gives a cutoff of 0.5500 (55.00%) on the held-out scores. The scores come from five-fold cross-validation with the project's seed, each record scored by a model fitted without it. They match the nested study's saved outer predictions to within 2.2e-16.

| Held-out result at the cutoff | Recorded default | Recorded no default | Total |
| --- | ---: | ---: | ---: |
| Declined (flagged) | 511 caught defaults | 178 false flags | 689 |
| Approved | 715 missed defaults | 3,396 correctly approved | 4,111 |
| Total | 1,226 | 3,574 | 4,800 |

Precision is 74.17%, recall 41.68% and the false-positive rate 4.98%. Logistic regression's candidate cutoff, chosen by the same rule, caught 476 defaults with 178 false flags and missed 750. At the same number of false flags the EBM catches 35 more defaults.

## What the errors mean in practice

A false flag is a record labelled as having no default within 24 months that the model recommends declining. At this cutoff that is 178 of 3,574 non-defaulters, about 37 in every 1,000 applicants. Together they asked to borrow £1,403,400. For them the decision means losing access to this credit, possibly turning to a more expensive lender, and a declined application that some lenders ask about. For the lender it is lost lending to good customers.

A missed default is an applicant who is approved and then defaults within two years: 715 of 1,226 defaulters, about 149 in every 1,000 applicants. They asked for £7,741,600 in total. The lender loses part of that money, and the applicant takes on debt they cannot manage, with arrears and a damaged credit file.

Moving the cutoff changes the balance. At 50% this model would make 230 false flags and catch 579 defaults, so my cutoff turns away 52 fewer people who would repay but misses 68 more defaults. I put more weight on false flags because a wrongful decline falls on an applicant who did nothing wrong and is the decision the FCA asks the firm to explain. At the 23 November design stage I proposed human review for close declines. The 27 November customer demonstration instead gives binary outcomes; it does not implement an operational challenge or review service. The uncertainty around close scores remains.

## Results by group for this model

Rates use the held-out predictions at the final cutoff. The decline rate is the share of the whole group flagged. False-positive rates are out of each group's non-defaulters and false-negative rates out of its defaulters; ranges are 95% Wilson intervals. Groups with fewer than 50 defaults or non-defaults are marked with an asterisk.

| Attribute | Group | Size | Default rate | Decline rate | False flags | False-positive rate | Missed defaults | False-negative rate |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| age_years | 25–34 | 1,250 | 31.3% | 16.1% | 48/859 | 5.6% (4.2%–7.3%) | 238/391 | 60.9% (55.9%–65.6%) |
| age_years | 35–44 | 1,825 | 26.7% | 15.7% | 71/1338 | 5.3% (4.2%–6.6%) | 272/487 | 55.9% (51.4%–60.2%) |
| age_years | 45–54 | 1,089 | 21.3% | 13.0% | 42/857 | 4.9% (3.6%–6.6%) | 132/232 | 56.9% (50.5%–63.1%) |
| age_years | 55–64 | 422 | 17.1% | 7.8% | 10/350 | 2.9% (1.6%–5.2%) | 49/72 | 68.1% (56.6%–77.7%) |
| age_years | 65 and over* | 167 | 15.0% | 8.4% | 3/142 | 2.1% (0.7%–6.0%) | 14/25 | 56.0% (37.1%–73.3%) |
| age_years | Under 25* | 47 | 40.4% | 27.7% | 4/28 | 14.3% (5.7%–31.5%) | 10/19 | 52.6% (31.7%–72.7%) |
| sex | Female | 2,335 | 27.2% | 16.4% | 111/1700 | 6.5% (5.5%–7.8%) | 364/635 | 57.3% (53.4%–61.1%) |
| sex | Male | 2,465 | 24.0% | 12.5% | 67/1874 | 3.6% (2.8%–4.5%) | 351/591 | 59.4% (55.4%–63.3%) |
| marital_status | Divorced | 665 | 24.7% | 13.8% | 24/501 | 4.8% (3.2%–7.0%) | 96/164 | 58.5% (50.9%–65.8%) |
| marital_status | Married | 2,565 | 26.7% | 15.4% | 99/1881 | 5.3% (4.3%–6.4%) | 388/684 | 56.7% (53.0%–60.4%) |
| marital_status | Single | 1,462 | 24.7% | 13.3% | 54/1101 | 4.9% (3.8%–6.3%) | 220/361 | 60.9% (55.8%–65.8%) |
| marital_status | Widowed* | 108 | 15.7% | 6.5% | 1/91 | 1.1% (0.2%–6.0%) | 11/17 | 64.7% (41.3%–82.7%) |
| residency_status | Settled Status | 627 | 25.4% | 15.0% | 24/468 | 5.1% (3.5%–7.5%) | 89/159 | 56.0% (48.2%–63.5%) |
| residency_status | UK Citizen | 3,803 | 25.1% | 14.1% | 141/2847 | 5.0% (4.2%–5.8%) | 560/956 | 58.6% (55.4%–61.7%) |
| residency_status | Visa Holder | 370 | 30.0% | 15.7% | 13/259 | 5.0% (3.0%–8.4%) | 66/111 | 59.5% (50.2%–68.1%) |
| housing_status | Living with family | 661 | 23.8% | 6.8% | 13/504 | 2.6% (1.5%–4.4%) | 125/157 | 79.6% (72.6%–85.2%) |
| housing_status | Mortgage | 1,412 | 12.9% | 3.5% | 18/1230 | 1.5% (0.9%–2.3%) | 150/182 | 82.4% (76.2%–87.3%) |
| housing_status | Owner | 458 | 13.3% | 2.4% | 6/397 | 1.5% (0.7%–3.3%) | 56/61 | 91.8% (82.2%–96.4%) |
| housing_status | Renting | 2,269 | 36.4% | 25.7% | 141/1443 | 9.8% (8.3%–11.4%) | 384/826 | 46.5% (43.1%–49.9%) |

The Female minus Male false-positive-rate gap is +2.95 points (+1.52 to +4.43). The Renting minus Mortgage gap is +8.31 points (+6.65 to +10.03). I prioritise the false-positive rate because a false flag is a wrongful decline. The groups also differ in recorded default rate, and when that happens equal error rates and equally calibrated scores cannot generally hold together, so these gaps need a decided response rather than an expectation that they disappear.

Limits: the small groups (65 and over, Under 25, Widowed) have uncertain rates; the intervals hold the scores and cutoff fixed and are not adjusted for the number of comparisons; the cutoff was chosen on these same predictions; the data are synthetic, so they may carry bias from how they were generated; and leaving the audit attributes out of the model does not stop other inputs acting as proxies for them. The proxy check and my fairness response are in [the proxy check report](../16_proxy_fairness/proxy_fairness.md).

## Final evaluation record

- The frozen 1,200-record assessment is complete in [study 19](../19_final_test/final_evaluation.md). The saved model and cut-off are unchanged. Its reserved FPR is 5.49%; the development allowance was not a guaranteed new-sample cap.
- The demonstration now includes APP-002578, a development false flag. Its full-fit app score is illustrative and differs from its out-of-fold score.

## Saved evidence

[Policy](final_model_policy.json) · [Held-out predictions](final_model_oof_predictions.csv) · [Results by group](final_model_groups.csv) · [Provenance](final_model_metadata.json)

```bash
OMP_NUM_THREADS=1 python -m src.model.train_final_model
```
