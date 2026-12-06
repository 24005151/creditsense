# Final reserved evaluation

Evaluation completed: 2026-11-26T11:30:28.239274+00:00

This copy of the freeze protocol replaces three machine-specific path prefixes with `$PROJECT_ROOT`. The freeze receipts retain the original protocol hash. The saved results and their output hashes are unchanged.

I froze the saved EBM, its fitted preprocessing, cut-off, explanation reference, review rule, comparator policies and analysis code before this reserved predictive evaluation. Earlier split-integrity checks inspected the reserved file structurally, but it was not used for fitting, selection, cut-off tuning or predictive performance evaluation. The same saved pipelines then scored the reserved records once. No predictor was fitted and no cut-off or model was changed after these results. The freeze hashes the reserved file as opaque bytes, without inspecting outcomes.

The selected EBM uses its previously chosen cut-off of 0.5499752098 (55.00%). Positive means a default within 24 months. A false positive is a model decline recommendation for a record with no observed default in that window; a false negative is a model approval recommendation for a recorded default. These recommendation metrics precede staff review.

## Fixed comparisons

The logistic comparator retains its development-selected cut-off. The naive reference always recommends approval and uses the development default prevalence as a constant probability. Comparators were declared before the reserved outcomes were evaluated; they are descriptive comparisons, not new model-selection candidates. The policies can produce different false-positive rates on the reserved sample.

| Fixed model | TP | FP | FN | TN | Precision | Recall | FPR | Accuracy | ROC AUC | Average precision | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_comparator | 116 | 54 | 191 | 839 | 68.24% | 37.79% | 6.05% | 79.58% | 0.8120 | 0.6150 | 0.1425 | 0.4480 |
| majority_reference | 0 | 0 | 307 | 893 | undefined | 0.00% | 0.00% | 74.42% | 0.5000 | 0.2558 | 0.1904 | 0.5687 |
| selected_ebm | 130 | 49 | 177 | 844 | 72.63% | 42.35% | 5.49% | 81.17% | 0.8251 | 0.6568 | 0.1352 | 0.4259 |

## Selected model errors and uncertainty

Among 1,200 reserved records, 307 have a recorded default and 893 have none. The frozen model catches 130 defaults, flags 49 non-defaults, misses 177 defaults and correctly leaves 844 non-defaults unflagged. Requested amounts are not measured losses or full repayment outcomes.

| Rate | Events / denominator | Estimate | 95% Wilson interval |
| --- | ---: | ---: | --- |
| accuracy | 974 / 1200 | 81.17% | 78.86% to 83.28% |
| decline_rate | 179 / 1200 | 14.92% | 13.01% to 17.04% |
| default_rate | 307 / 1200 | 25.58% | 23.20% to 28.13% |
| false_negative_rate | 177 / 307 | 57.65% | 52.07% to 63.05% |
| false_positive_rate | 49 / 893 | 5.49% | 4.18% to 7.18% |
| precision | 130 / 179 | 72.63% | 65.67% to 78.63% |
| recall | 130 / 307 | 42.35% | 36.95% to 47.93% |
| specificity | 844 / 893 | 94.51% | 92.82% to 95.82% |

The development allowance of no more than 5% false positives was a policy-selection rule on development scores, not a guarantee that this rate would hold on reserved or future applicants. The intervals describe finite-sample outcome variation for these frozen choices; they omit model-fitting and synthetic-population uncertainty.

## Results by audit group

The selected-model rows below use the same common cut-off. FPR denominators are non-defaults; FNR denominators are defaults. Any group with fewer than 50 members of either outcome class is marked inconclusive. Every comparator's group results are retained in the supporting CSV.

| Attribute | Group | Applicants | Default rate | Decline rate | FP / non-defaults | FPR (95% interval) | FN / defaults | FNR (95% interval) | Small class |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| age_years | 25–34 | 319 | 30.09% | 17.24% | 16/223 | 7.17% (4.46% to 11.34%) | 57/96 | 59.38% (49.37% to 68.65%) | No |
| age_years | 35–44 | 468 | 27.78% | 16.67% | 20/338 | 5.92% (3.86% to 8.96%) | 72/130 | 55.38% (46.81% to 63.65%) | No |
| age_years | 45–54 | 262 | 20.99% | 9.92% | 6/207 | 2.90% (1.34% to 6.18%) | 35/55 | 63.64% (50.42% to 75.07%) | No |
| age_years | 55–64 | 100 | 15.00% | 14.00% | 6/85 | 7.06% (3.28% to 14.56%) | 7/15 | 46.67% (24.81% to 69.88%) | Inconclusive |
| age_years | 65 and over | 44 | 20.45% | 9.09% | 0/35 | 0.00% (0.00% to 9.89%) | 5/9 | 55.56% (26.67% to 81.12%) | Inconclusive |
| age_years | Under 25 | 7 | 28.57% | 28.57% | 1/5 | 20.00% (3.62% to 62.45%) | 1/2 | 50.00% (9.45% to 90.55%) | Inconclusive |
| sex | Female | 586 | 27.82% | 16.38% | 25/423 | 5.91% (4.03% to 8.58%) | 92/163 | 56.44% (48.77% to 63.82%) | No |
| sex | Male | 614 | 23.45% | 13.52% | 24/470 | 5.11% (3.46% to 7.49%) | 85/144 | 59.03% (50.86% to 66.72%) | No |
| marital_status | Divorced | 180 | 25.00% | 11.67% | 5/135 | 3.70% (1.59% to 8.38%) | 29/45 | 64.44% (49.84% to 76.78%) | Inconclusive |
| marital_status | Married | 655 | 25.19% | 16.64% | 28/490 | 5.71% (3.98% to 8.13%) | 84/165 | 50.91% (43.35% to 58.43%) | No |
| marital_status | Single | 339 | 25.96% | 13.86% | 15/251 | 5.98% (3.65% to 9.62%) | 56/88 | 63.64% (53.21% to 72.92%) | No |
| marital_status | Widowed | 26 | 34.62% | 7.69% | 1/17 | 5.88% (1.05% to 26.98%) | 8/9 | 88.89% (56.50% to 98.01%) | Inconclusive |
| residency_status | Settled Status | 160 | 30.00% | 18.12% | 7/112 | 6.25% (3.06% to 12.34%) | 26/48 | 54.17% (40.29% to 67.42%) | Inconclusive |
| residency_status | UK Citizen | 940 | 24.15% | 14.26% | 39/713 | 5.47% (4.03% to 7.39%) | 132/227 | 58.15% (51.65% to 64.38%) | No |
| residency_status | Visa Holder | 100 | 32.00% | 16.00% | 3/68 | 4.41% (1.51% to 12.19%) | 19/32 | 59.38% (42.26% to 74.48%) | Inconclusive |
| housing_status | Living with family | 179 | 21.23% | 9.50% | 5/141 | 3.55% (1.52% to 8.03%) | 26/38 | 68.42% (52.54% to 80.92%) | Inconclusive |
| housing_status | Mortgage | 337 | 13.06% | 4.15% | 6/293 | 2.05% (0.94% to 4.39%) | 36/44 | 81.82% (68.04% to 90.49%) | Inconclusive |
| housing_status | Owner | 105 | 14.29% | 3.81% | 0/90 | 0.00% (0.00% to 4.09%) | 11/15 | 73.33% (48.05% to 89.10%) | Inconclusive |
| housing_status | Renting | 579 | 36.27% | 24.87% | 38/369 | 10.30% (7.60% to 13.82%) | 104/210 | 49.52% (42.83% to 56.23%) | No |

| Predeclared contrast | Metric | Difference in percentage points | 95% Newcombe interval | Small class |
| --- | --- | ---: | --- | --- |
| Female minus Male | false_positive_rate | +0.80 | -2.23 to +3.94 | No |
| Female minus Male | false_negative_rate | -2.59 | -13.45 to +8.42 | No |
| Renting minus Mortgage | false_positive_rate | +8.25 | +4.67 to +11.94 | Yes |
| Renting minus Mortgage | false_negative_rate | -32.29 | -43.25 to -16.97 | Yes |

## Proposed review coverage

Applying the unchanged review rule refers 105 of 179 model declines, including 33 false flags and 72 recorded defaults. No reviewer outcome or error correction is measured. Referring a case does not automatically approve it. Staff outcomes in the app remain demonstration records, separate from this prediction evaluation.

## Calibration and limitations

Calibration uses the predeclared ten equal-width probability bins. The supporting files retain counts, mean predictions, observed default rates and selected-model group bands. Empty or thin bands cannot support strong calibration conclusions. Fairness measures can conflict; leaving audit fields out does not remove proxy discrimination, and these descriptive comparisons do not establish legal compliance.

- Synthetic random held-out records do not establish real-world or temporal generalisation.
- Development model selection reused one sample; the reserved assessment is a single final snapshot.
- The development five-per-cent false-positive allowance is not a reserved or future guarantee.
- Comparators retain their own predeclared cut-offs; their held-out false-positive rates may differ.
- Intervals condition on this fitted model and frozen choices; they omit fitting and dataset-generation uncertainty.
- Group and risk-band comparisons are descriptive, unadjusted for multiplicity; small class counts are inconclusive.
- A recorded non-default within 24 months is not proof of full repayment or suitability for credit.
- Referral coverage does not establish reviewer decisions or corrected errors.
- Meridian's actual legacy rules and outcomes are unavailable, so superiority to that system is unmeasured.

## Evidence and reproduction

[Freeze protocol](freeze_protocol.json) · [Freeze receipt](freeze_receipt.json) · [Metrics](metrics.json) · [Group metrics](group_metrics.csv) · [Calibration](calibration.csv) · [Intersectional errors](intersectional_errors.csv) · [Review coverage](review_coverage_by_group.csv) · [Group calibration](selected_group_calibration.csv) · [Metadata](metadata.json) · [Completed marker](evaluation_completed.json)

The applicant-level prediction ledger is synthetic but remains an internal assessment artifact. It contains identities, labels and audit attributes and should not be confused with a public applicant notice.

To render this report again without another prediction pass:

```sh
python -m src.studies.evaluate_final_test render
```
