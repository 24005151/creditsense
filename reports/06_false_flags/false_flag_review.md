# Review of false flags

Review date: 2026-11-19

I compared the existing 50% reference cutoff with a stricter candidate using 4,800 saved development predictions. Each score comes from one of the established five stratified folds, fitted without the applicant being scored. I have not used the reserved final test split.

## Why I started with a 0.5 cutoff

Explanation added on 20 November 2026.

I started with 0.5 as a reference so I could compare the models using the same initial rule. In my code, an estimated default risk of 50% or more triggers a flag. For example, 51% is flagged and 49% is below the cutoff. This percentage is the predicted risk for that application, not the model's accuracy. A 0.5 cutoff is the usual starting rule for binary classification. [Scikit-learn threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html)

I had not calculated the costs of the two types of error when I chose that starting point. I therefore kept it provisional. A false flag could lead to declining an application labelled non-defaulting, while a missed default leaves an observed default unflagged. Those errors have different consequences, so the default rule alone does not justify a final lending cutoff. I then used the held-out development predictions to compare the error counts at alternative cutoffs.

## Candidate decision policy

I used a 5% cap on false flags among observed non-defaults as a prototype discussion target. It is not a requirement from the brief or a regulatory standard. I rounded the count down and chose the lowest observed score cutoff above the first excluded non-default score, keeping tied scores together. The same cutoff applies to every applicant.

The candidate cutoff is **0.5575354620 (55.753546%)**. The count budget is 178 out of 3,574 non-defaults. The 5% error-rate target is different from the approximately 55.75% individual risk cutoff.

| Development result | Reference: 50% cutoff | Candidate: 55.75% cutoff |
| --- | ---: | ---: |
| Correctly unflagged non-defaults (TN) | 3328 | 3396 |
| False flags (FP) | 246 | 178 |
| Missed defaults (FN) | 662 | 750 |
| Detected defaults (TP) | 564 | 476 |
| Precision | 69.63% | 72.78% |
| Default recall | 46.00% | 38.83% |
| False-positive rate | 6.88% | 4.98% |
| Missed-default rate | 54.00% | 61.17% |

The candidate makes 68 fewer false flags (27.6% fewer) but misses 88 additional defaults. Recall falls from 46.00% to 38.83%. The model, its ranking and its estimated probabilities are unchanged. This is an error trade-off, rather than an improvement in the fitted model.

## Errors by sex

| Cutoff | Group | False flags / non-defaults | FPR | Missed defaults / defaults | FNR |
| --- | --- | ---: | ---: | ---: | ---: |
| 50% | Female | 149 / 1700 | 8.76% | 337 / 635 | 53.07% |
| 50% | Male | 97 / 1874 | 5.18% | 325 / 591 | 54.99% |
| 55.75% | Female | 119 / 1700 | 7.00% | 381 / 635 | 60.00% |
| 55.75% | Male | 59 / 1874 | 3.15% | 369 / 591 | 62.44% |

The Female minus Male FPR gap changes from 3.59 to 3.85 percentage points. Both groups' FPRs fall, but their absolute gap increases slightly. I therefore cannot claim that the candidate improves this fairness measure. The existing [cutoff and fairness report](../05_calibration_cutoffs/calibration_and_cutoffs.md) contains uncertainty intervals and their limitations.

## Status and justification

I am using the candidate as the local app's provisional default, with the 50% reference available for comparison. The acceptable error balance remains a topic for the formal feedback session on Monday 23 November. It responds to the request to reduce false flags while making the extra missed defaults visible. The false-flag cap was selected and evaluated on the same development scores, so its measured result is not an unbiased final estimate or a guaranteed rate for new applicants. The live app uses a model refitted on all development rows; its scores can differ from the held-out fold scores.

I still need to decide whether 68 fewer false flags is worth 88 additional missed defaults. The 5% allowance is a discussion target I have tried, rather than a limit supplied by my tutor or one derived from a lending-cost calculation. At the feedback session, I will discuss which errors matter most, what allowance is acceptable, and whether a flag should lead to human review or a decline. I will consider the group error rates as well, because the higher candidate does not reduce the measured FPR gap. I will fix the model and cutoff before evaluating the reserved test set.

I have kept the model choice separate from the cutoff choice. The earlier [model comparison](../02_model_comparison/model_comparison.md) and [class-weighting comparison](../04_class_weighting/class_weighting.md) remain development evidence. SHAP explains the score and does not itself change the false-flag rate. I still need to justify the acceptable error balance and review route before final evaluation.

## Reproduce

```bash
python -m src.studies.review_false_flags --review-date 2026-11-19
```

The generator verifies saved identities, labels, audit groups and fold membership against the development split. It records SHA-256 hashes of the predictions, development file and saved model in [the candidate policy](false_flag_policy.json). [Overall and group counts](false_flag_review.csv)
