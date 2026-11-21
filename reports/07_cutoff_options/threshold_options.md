# Cutoff options and a proposed review route

Study date: 2026-11-20

I compared the saved five-fold development predictions to assess alternatives to the current cutoff. I have not fitted a model in this study or read the reserved test set. The live app still uses the same provisional 55.75% candidate and the 50% comparison reference.

## What happens when I raise the cutoff

A model probability at or above the cutoff triggers a flag. Raising the cutoff can only remove flags on the same saved scores. It can therefore reduce false flags, but it also removes some correct default flags. It changes the decision rule, not the model's ranking or estimated risk. SHAP explains the score and does not alter either the probability or the flag.

I specified the following cutoffs before this analysis. These are development illustrations, not a recommendation that the highest cutoff is best.

| Cutoff | False flags | Detected defaults | Missed defaults | Correctly unflagged | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50.000000% | 246 | 564 | 662 | 3328 | 69.63% | 46.00% | 6.88% |
| 55.753546% | 178 | 476 | 750 | 3396 | 72.78% | 38.83% | 4.98% |
| 60.000000% | 123 | 424 | 802 | 3451 | 77.51% | 34.58% | 3.44% |
| 65.000000% | 84 | 347 | 879 | 3490 | 80.51% | 28.30% | 2.35% |
| 70.000000% | 64 | 256 | 970 | 3510 | 80.00% | 20.88% | 1.79% |
| 80.000000% | 20 | 133 | 1093 | 3554 | 86.93% | 10.85% | 0.56% |

At the current candidate, I have 68 fewer false flags than at 50%, but 88 additional missed defaults. The false-positive rate uses the 3,574 observed non-defaults as its denominator. Recall uses the 1,226 observed defaults. A rule that never flags anybody would remove all false flags while missing every default, so false flags alone cannot be the optimisation target.

![Development cutoff trade-off, not final-test results](figures/threshold_tradeoff.png)

## Comparing models at the same false-flag allowance

I applied the same cap of 178 false flags, five per cent of observed non-defaults rounded down, to each set of saved scores. I used the lowest observed score above the first excluded non-default score. Tied scores stay together, so some models cannot use the full allowance. This compares default detection at a common allowance rather than at a common 0.5 cutoff. These cutoffs are chosen and described on the same development predictions.

| Model | Development cutoff | False flags | Detected defaults | Missed defaults | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression, original ratios | 0.5575354620 | 178 | 476 | 750 | 38.83% |
| Depth-3 decision tree | 0.5847750865 | 174 | 376 | 850 | 30.67% |
| Random forest benchmark | 0.4668999041 | 178 | 483 | 743 | 39.40% |
| Gradient boosting benchmark | 0.5941638402 | 178 | 546 | 680 | 44.54% |
| Balanced logistic regression | 0.7761467565 | 178 | 474 | 752 | 38.66% |
| Logistic regression without ratios | 0.5569133391 | 178 | 472 | 754 | 38.50% |

The comparison does not change the live model. Random forest and conventional gradient boosting remain performance benchmarks under my intrinsic-interpretability constraint. Balanced weighting and removing the ratios are alternatives already investigated, not automatic improvements. The new nested development experiment examines logistic regularisation and two justified log-ratio terms separately; these saved-score results do not include its newly fitted models.

## Group errors

I recorded descriptive results for all five audit attributes in [the group table](threshold_groups.csv): age, sex, marital status, residency status and housing status. The fixed age bands are under 25, 25–34, 35–44, 45–54, 55–64 and 65 and over. Missing values would have a separate group. These tables use one common cutoff for everybody and do not establish legal compliance or causal fairness. Some groups are small, and I have not added confidence intervals or adjusted for multiple comparisons.

| Cutoff | Female minus Male FPR gap, percentage points | Female minus Male missed-default gap, percentage points |
| --- | ---: | ---: |
| 50.000000% | +3.59 | -1.92 |
| 55.753546% | +3.85 | -2.44 |
| 60.000000% | +2.75 | -2.74 |
| 65.000000% | +1.80 | -1.72 |
| 70.000000% | +1.30 | -2.42 |
| 80.000000% | +0.50 | -0.69 |

Lower overall false flags do not guarantee a smaller group gap. At the current candidate, the Female minus Male FPR gap is 3.85 percentage points, compared with 3.59 at the reference.

## A review route I could discuss with my tutor

I could propose human review before an adverse decision, with the score and SHAP reasons available to help inspect the application and correct inaccurate inputs. I would record the reviewer's reason and give the applicant a way to challenge the information or decision. Review responsibilities, contact details and the practical route still need agreement. I have not implemented this route, measured reviewer decisions or assumed that review would remove false flags. The following bands illustrate workload only. They are not approved or declined outcomes, and the 60% and 65% boundaries were fixed illustrations rather than tuned policy cutoffs.

| Score band | Applications | Observed defaults | Observed non-defaults | Development share |
| --- | ---: | ---: | ---: | ---: |
| Below the current 55.75% candidate | 4146 | 750 | 3396 | 86.38% |
| 55.75% to below 60% | 107 | 52 | 55 | 2.23% |
| 60% to below 65% | 116 | 77 | 39 | 2.42% |
| 65% and above | 431 | 347 | 84 | 8.98% |

Reviewing every application above the current candidate would cover 654 of these development applications (13.63%). The narrower candidate-to-65% band contains 223 applications, including 94 observed non-defaults and 129 observed defaults. These labels are known for this retrospective analysis; a reviewer would not know the future outcome of a live applicant. A higher score would not remove the need to justify the route before any decision.

## What I still need to justify

I need an acceptable balance between false flags and missed defaults, the consequences of each error and the capacity and rules for any human review. The 5% allowance is a prototype discussion target, not a tutor-specified requirement, a lending-cost calculation or a guarantee for future applicants. I will compare any new model at a common allowance, inspect calibration and group errors, then fix the model and cutoff before using the reserved final test split. The saved app model was refitted on all development rows, so its scores can differ from the fold-held-out scores used here. Repeated development exploration and cutoff selection limit claims from these same records. The existing [calibration and cutoff review](../05_calibration_cutoffs/calibration_and_cutoffs.md) retains its uncertainty discussion.

For formal feedback, I will ask how many additional missed defaults are acceptable for fewer false flags; how I should balance the overall false-positive rate against group gaps; whether a flag should lead to human review or a decline; and whether my intrinsic-interpretability constraint should remain in place when comparing the logistic candidate with the boosting benchmark. I will use those answers to justify the final policy rather than choose the largest cutoff because it gives the fewest false flags. [Scikit-learn threshold guidance](https://scikit-learn.org/1.7/modules/classification_threshold.html)

## Reproduce

```bash
MPLBACKEND=Agg python -m src.studies.review_threshold_options
```

[Fixed cutoff counts](threshold_options.csv) · [Matched model budgets](threshold_model_budgets.csv) · [Review workload](threshold_review_route.csv) · [Provenance and protocol](threshold_options_metadata.json)
