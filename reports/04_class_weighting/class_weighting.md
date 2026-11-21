# Class-weighting comparison

Both logistic models use 4,800 training applications (1,226 defaults) and the two income ratios. The comparison uses 5 shuffled, stratified folds with seed 42. Each fold fits preprocessing and the model on its training rows. Balanced weighting gives the less common default class more weight during fitting. The remaining model settings follow the existing logistic baseline. The final test split is reserved for the final evaluation.

## Validation scores

Scores are means ± sample standard deviations across the 5 folds. Average precision is the primary ranking measure. Lower Brier scores indicate lower probability error. Classification scores use the provisional cutoff of 0.5.

| Metric | Unweighted | Balanced |
| --- | ---: | ---: |
| ROC-AUC | 0.8257 ± 0.0187 | 0.8241 ± 0.0195 |
| Average precision | 0.6526 ± 0.0246 | 0.6460 ± 0.0258 |
| Default recall | 0.4600 ± 0.0057 | 0.7569 ± 0.0293 |
| Default precision | 0.6975 ± 0.0292 | 0.5024 ± 0.0264 |
| False-positive rate | 0.0688 ± 0.0100 | 0.2577 ± 0.0212 |
| Brier score | 0.1358 ± 0.0057 | 0.1711 ± 0.0083 |
| Accuracy | 0.8108 ± 0.0066 | 0.7460 ± 0.0200 |

## Errors at the provisional cutoff

Counts pool one held-out prediction per training applicant for each variant. A false flag is an applicant flagged for default whose label records no default within 24 months.

| Variant | Correctly unflagged non-defaults (TN) | False default flags | Missed defaults | Detected defaults |
| --- | ---: | ---: | ---: | ---: |
| Unweighted | 3328 | 246 | 662 | 564 |
| Balanced | 2653 | 921 | 298 | 928 |

At 0.5, balanced minus unweighted gives +364 detected defaults and +675 false flags. The overall observed default rate is 25.54%. Mean predicted scores are 25.53% for unweighted and 41.91% for balanced.

## First fairness check by sex

Sex is used to group the validation predictions. The model uses the established inputs, with all five audit attributes excluded. False-positive rates divide false flags by observed non-defaults. False-negative rates divide missed defaults by observed defaults.

| Variant | Sex | Applicants | Non-defaults | Defaults | False flags | Missed defaults | FPR | FNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unweighted | Female | 2335 | 1700 | 635 | 149 | 337 | 8.76% | 53.07% |
| Unweighted | Male | 2465 | 1874 | 591 | 97 | 325 | 5.18% | 54.99% |
| Balanced | Female | 2335 | 1700 | 635 | 485 | 155 | 28.53% | 24.41% |
| Balanced | Male | 2465 | 1874 | 591 | 436 | 143 | 23.27% | 24.20% |

These rates describe the synthetic development sample at one cutoff. For the next audit, I planned to examine uncertainty and the effect of alternative cutoffs. I would use the saved scores to check calibration and compare error trade-offs at a common false-positive rate.

**Update on 16 November:** I have since completed that review in [Calibration, cutoffs and fairness](../05_calibration_cutoffs/calibration_and_cutoffs.md). The final cutoff and the response to the measured group differences remain open.

## Reproduce

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_class_weights
```

The CSVs contain fold scores, held-out predictions and group counts. Training file SHA-256 is `1f8d3257a40cc88e8c69880d9d5ef2888ee10951aa4943fd6040726baca513eb`.
