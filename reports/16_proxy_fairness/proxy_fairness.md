# Proxy check and fairness response

Review date: 2026-11-23

My tutor asked me to base the fairness analysis on the selected model and to state its limits. The guidance also asks me to check for proxy features and, if I mitigate, to show fairness and performance before and after. I fixed the plan in [the protocol](proxy_fairness_protocol.json) before refitting anything. Before writing it I looked once, informally, at how strongly single inputs were associated with sex and with renting. Only development records are used and the reserved test split has not been read. The saved model, its cutoff and the app are unchanged.

## How much the inputs reveal about each audit attribute

Each figure is a held-out AUC: how well the inputs can tell which group an applicant belongs to. 0.5 means they reveal nothing and 1.0 means they reveal it exactly. The model's own preparation is refitted inside each fold.

| Audit attribute | Groups | All inputs, logistic | All inputs, boosting | Strength | Strongest single input |
| --- | ---: | ---: | ---: | --- | --- |
| Age | 6 | 0.782 | 0.757 | strong | months_in_current_job (0.748) |
| Sex | 2 | 0.562 | 0.551 | weak | annual_income_gbp (0.563) |
| Marital status | 4 | 0.641 | 0.598 | moderate | num_dependents (0.610) |
| Residency status | 3 | 0.747 | 0.710 | strong | months_in_current_job (0.680) |
| Housing status | 4 | 0.876 | 0.866 | strong | expenses_to_monthly_income (0.755) |

Leaving the five attributes out of the model does not hide them. Housing status (0.88), age (0.78) and residency status (0.75) can be inferred strongly from the inputs together, marital status moderately (0.64) and sex only weakly (0.56).

## Which inputs carry the information

| Audit attribute | Four strongest single inputs (AUC) |
| --- | --- |
| Housing status | expenses_to_monthly_income (0.755), years_at_current_address (0.690), annual_income_gbp (0.648), monthly_expenses_gbp (0.622) |
| Age | months_in_current_job (0.748), employment_status (0.548), has_savings_account (0.534), years_at_current_address (0.534) |
| Residency status | months_in_current_job (0.680), years_at_current_address (0.644), region (0.520), savings_balance_gbp (0.519) |
| Marital status | num_dependents (0.610), months_in_current_job (0.554), expenses_to_monthly_income (0.543), monthly_expenses_gbp (0.521) |
| Sex | annual_income_gbp (0.563), monthly_expenses_gbp (0.544), existing_debt_gbp (0.537), expenses_to_monthly_income (0.526) |

For housing, the strongest single proxy is expenses compared with income, followed by years at the current address, income and monthly expenses. For age and residency it is time in the current job. For sex, no single input is more than weakly associated; the strongest is income. Results for all 23 inputs are in [proxy_single_inputs.csv](proxy_single_inputs.csv).

The held-out risk score itself separates renters from other applicants with an AUC of 0.74, and women from men with 0.54. So the model's scores differ far more by housing status than by sex.

## Where the score gaps come from

The model is additive, so the gap in average score between two groups splits exactly into the contribution of each reason group. I used applicants who repaid, because they are the denominator of the false-positive rate.

| Reason group | Renting minus Mortgage (log-odds) | Share of gap | Female minus Male (log-odds) | Share of gap |
| --- | ---: | ---: | ---: | ---: |
| Expenses compared with income | +0.798 | 88% | +0.072 | 39% |
| Income | +0.139 | 15% | +0.079 | 43% |
| Loan repayment compared with income | -0.046 | -5% | -0.005 | -3% |
| Time in current job | +0.046 | 5% | -0.004 | -2% |
| Repayment history | +0.005 | 1% | +0.028 | 15% |
| All reasons | +0.906 | 100% | +0.184 | 100% |

Among records labelled as having no default within 24 months, renters score 0.91 log-odds higher than mortgage holders on average. 88% of that gap comes from expenses compared with income and 15% from income; the other reasons roughly cancel out. Renters with no recorded default within 24 months declared outgoings at a median of 82% of their monthly income, against 57% for mortgage holders. The dictionary describes these as self-declared monthly outgoings and does not say what they include. For women and men the gap is much smaller, 0.18 log-odds, and comes from income (43%), expenses compared with income (39%) and repayment history (15%). These are the model's figures for the saved model fitted on all development records.

## Is the model overstating any group's risk?

These use held-out development predictions. Comparing group averages is a broad check; agreement of averages does not establish calibration within score bands or explain away unequal error rates.

| Group | Applicants | Mean predicted risk | Observed default rate |
| --- | ---: | ---: | ---: |
| Female | 2,335 | 27.0% | 27.2% |
| Male | 2,465 | 23.8% | 24.0% |
| Renting | 2,269 | 35.6% | 36.4% |
| Mortgage | 1,412 | 14.6% | 12.9% |
| Owner | 458 | 13.4% | 13.3% |
| Living with family | 661 | 21.2% | 23.8% |
| Female, cutoff to 10 points above | 120 | 60.1% | 54.2% |
| Male, cutoff to 10 points above | 85 | 59.9% | 61.2% |

The overall averages are close for renters (35.6% predicted against 36.4% observed) and women (27.0% against 27.2%). This does not establish calibration throughout either group or determine why their false-positive rates differ. Near the cut-off, the 120 women in the illustrated band have a 54.2% observed rate against 60.1% predicted; the small count makes that comparison uncertain. The 26 November extension adds score-band results and fixed-score intervals for all five attributes. Differences in base rates, calibration and error rates need to be considered together, without treating these descriptive findings as proof of fairness.

## Responses I tested: before and after

All four rows use the same five folds and the same rule: flag no more than 178 of the 3,574 development non-defaulters. Gaps are false-positive-rate differences in percentage points, with 95% ranges. Refitting the selected model reproduced its saved held-out predictions to within 2.2e-16.

| Response | Defaults caught | False flags | Missed defaults | Average precision | Renting minus Mortgage | Female minus Male |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Selected model (before) | 511 | 178 | 715 | 0.6788 | +8.31 (+6.65 to +10.03) | +2.95 (+1.52 to +4.43) |
| Without years_at_current_address | 513 | 178 | 713 | 0.6797 | +8.16 (+6.50 to +9.88) | +3.29 (+1.86 to +4.77) |
| Separate cutoffs by sex (rejected) | 524 | 178 | 702 | 0.6788 | +8.32 (+6.68 to +10.04) | +0.04 (-1.39 to +1.49) |
| Separate cutoffs by housing (rejected) | 465 | 177 | 761 | 0.6788 | +0.03 (-1.66 to +1.68) | +2.11 (+0.68 to +3.58) |

**Removing a proxy input.** Following the plan, I removed the strongest housing proxy among inputs that describe circumstances rather than money or credit record: years_at_current_address (AUC 0.69). The housing gap fell by only 0.15 points, from 8.31 to 8.16 points. The sex gap widened from 2.95 to 3.29 points, and 2 more defaults were caught. This fails my adoption test, which needed a fall of at least 1 point, so I keep the selected model. The housing information reaches the model mainly through expenses and income. I cannot remove those without dropping the affordability assessment a lender must make, and the other inputs together would still reveal housing.

**Separate cutoffs by sex.** A cutoff of 59.2% for women and 49.5% for men closes the sex gap (2.95 to 0.04 points) and catches 13 more defaults for the same false flags. But it would decline a man at a lower score than a woman because of his sex, which is direct discrimination under the Equality Act 2010, and the cutoffs are chosen and measured on the same predictions, which flatters them. I rejected it in the plan and do not use it.

**Separate cutoffs by housing.** Cutoffs of 65.2% for renters and 36.9% for mortgage holders close the housing gap (8.31 to 0.03 points) but catch 46 fewer defaults. 103 more renters who go on to default would be approved, and false flags among mortgage holders would rise from 18 to 61. It moves harm from renters who would repay onto renters who would not, and onto mortgage holders. I reject it.

## Human review of close declines

This is a change to the process, not the model. Declines scoring within 10 points above the cutoff, and every decline of an unemployed or zero-hours applicant, would go to a person before the notice is sent.

| Group | Declines | Sent to a person | False flags | False flags sent to a person |
| --- | ---: | ---: | ---: | ---: |
| All applicants | 689 | 351 | 178 | 119 (67%) |
| Female | 382 | 201 | 111 | 73 (66%) |
| Male | 307 | 150 | 67 | 46 (69%) |
| Renting | 583 | 287 | 141 | 91 (65%) |
| Mortgage | 50 | 27 | 18 | 13 (72%) |
| Owner | 11 | 7 | 6 | 4 (67%) |
| Living with family | 45 | 30 | 13 | 11 (85%) |

351 of the 689 development declines (51%) would reach a person. They include 119 of the 178 false flags (67%): 91 of renters' 141 and 73 of women's 111. They also include 232 applicants who did default, so a reviewer who simply approved everyone sent to them would add missed defaults. I have no reviewer outcomes, so I do not claim error rates after review.

## My fairness response

- Keep one model and one cutoff for everyone. Expenses and income remain in the selected predictor; agreement of group-average predictions with outcomes does not by itself justify fairness.
- Send close declines, and declines of unemployed and zero-hours applicants, to a person before the applicant is told. The reviewer sees the technical explanation and records the decision and the reason.
- Ask the reviewer to confirm declared outgoings with the applicant, because that one self-declared input drives most of the housing gap.
- Monitor decline rates by sex and housing status every month, and false-positive rates as outcomes arrive. Review the model if the Female minus Male gap rises above 4.4 points or the Renting minus Mortgage gap above 10.0 points, the top of their development ranges.
- The applicant notice already says how to ask for a person to review the decision and how to correct wrong information.

This proposed response would route the specified declines to review before a final notice. The application itself now gives a plain Approved or Declined result, so this review route is a proposal for a real deployment rather than part of the demonstration, and no real reviewer outcomes establish a reduction in false flags. The predictive model and its measured development gaps are unchanged.

## Limits

- All results are development results on synthetic data, which may carry bias from how it was generated.
- An association with an audit attribute does not by itself make an input unfair; income and outgoings are needed for an affordability assessment.
- Housing status is not a protected characteristic under the Equality Act 2010, but the data dictionary asks me to treat it as protected, and it may be linked with characteristics that are, such as age.
- The single-input method can miss relationships that only appear in combination; the all-inputs check covers that.
- The ranges hold the scores and cutoffs fixed and are not adjusted for the number of comparisons. The separate cutoffs were chosen and measured on the same predictions.

## Saved evidence

[Protocol](proxy_fairness_protocol.json) · [Single inputs](proxy_single_inputs.csv) · [All inputs](proxy_combined.csv) · [Risk score by group](risk_score_group_auc.csv) · [Score gaps](score_gap_decomposition.csv) · [Calibration by group](calibration_by_group.csv) · [Responses](mitigation_summary.csv) · [Responses by group](mitigation_groups.csv) · [Review workload](review_workload.csv) · [Provenance](proxy_fairness_metadata.json)

```bash
OMP_NUM_THREADS=1 python -m src.studies.review_proxy_fairness
```


## Clarification on 26 November

I clarified the calibration and review wording without changing the saved numeric results or refitting a model. The new [intersection and calibration evidence](../17_fairness_extensions/fairness_extensions.md) keeps sampling uncertainty separate from fitting uncertainty. The source fingerprints in the original metadata describe the code used for that historical run.

## Clarification on 30 November

I moved these clarifications into this study's script, so re-running it reproduces this report, and corrected the review paragraph: since 27 November the application gives a plain Approved or Declined result and has no staff-review form (Entry 46). No numbers changed.
