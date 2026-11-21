# Development example the model handles badly

Application **APP-004069** is a false default flag at the provisional 50% cutoff. Its held-out risk estimate is **50.008478%**, while its recorded label is **0**, meaning no default recorded within 24 months.

## Why this application was chosen

This is the held-out false flag closest to the cutoff, with application ID breaking any ties. It was deliberately selected to examine an error near the decision boundary. It is not a representative sample or an estimate of the overall error rate.

## The held-out evidence

The record belongs to validation fold 2. A reconstruction fits preprocessing and logistic regression on the other 3,840 development records. This validation fold contains 960 records; the reconstruction scores the selected application, which is absent from the fitting set. Fold assignments and labels match the saved baseline outputs. The reconstructed score agrees with the saved score to its ten-decimal export precision. The reserved test split is not loaded.

| View | Estimated default risk | Flag at 50% | Role |
| --- | --- | --- | --- |
| Held-out fold model | 50.008478% | Yes | Independent of this record's fitting |
| Current saved app model | 51.017036% | Yes | Live illustration fitted on all development rows |

The current app model was fitted on all 4,800 development records, including this application. Its displayed score is therefore not an independent performance result. The false-flag evidence comes from the held-out prediction. The two fitted models have different coefficients and preparation values, so their scores need not match.

## What raised the held-out score

The table groups related inputs. Values are contributions to log-odds, not changes in percentage points. They describe the model's calculation and do not establish what caused the applicant's outcome.

| Positive reason group | Contribution to log-odds |
| --- | ---: |
| Annual income (£) | +1.103553 |
| Repayment history | +0.637773 |
| Debt compared with income | +0.591338 |

The intercept is -2.12005705. All 47 contributions sum to +2.12039615. Together they give log-odds +0.00033910, which converts to the held-out probability above. The full terms are in `failure_case_contributions.csv`.

## Consequences and limits

If every default flag led directly to a decline, this application would be declined despite its non-default label for the observed two-year period. In a real lending process, such a mistake could deny access to credit and would need a suitable review and correction route. These are synthetic records, so there is no real person harmed by this demonstration. A zero label also does not prove repayment over the full loan term.

The held-out estimate is only slightly above 50%. A small cutoff change could reverse the flag, but changing a cutoff to rescue one chosen example would not justify a policy. The overall false-flag allowance and group trade-offs need to be assessed across the development predictions before final selection.

## Demonstration and feedback

For the demonstration, I'll enter this application's 20 inputs from `failure_case_inputs.csv` into the app and select the earlier 50% reference cutoff. I'll explain why its score differs from the held-out prediction before showing the draft notice. The two fictional examples will let me show how changing debt changes the risk estimate. At the feedback session, I want to ask my tutor how I should justify the number of false flags, whether the notice is clear, and whether flagged applications should be declined or reviewed.

**19 November update:** the app now starts with the provisional 55.75% lower-false-flag candidate. Both scores for this record are below that candidate. This report preserves the historical error at 50%; it does not describe a false flag at the new default. The [false-flag review](../06_false_flags/false_flag_review.md) records the population-level trade-off. Changing the cutoff does not change either predicted probability. I will review the failure demonstration again when I fix the final model and cutoff.

I can reproduce the report and fold explanation by running this command from the project root.

```bash
python -m src.studies.review_failure_case
```

The command reads `train.csv`, the existing baseline metadata and predictions, and the saved app artifact. It saves this report, the 20 input values, all 47 held-out contributions and the reconstruction metadata. It does not replace the model or existing comparison outputs.
