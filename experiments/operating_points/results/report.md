# Operating points for the selected EBM

Review date: 2026-11-27

Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed and the reserved split was not read. Cut-offs here are chosen and scored on the same records, so every figure is a development finding, not an independent estimate. Loan values are the amounts requested, not losses.

## Where the false flags sit by housing status

| Policy | Housing status | Non-defaults | False flags | FPR | Share of false flags | Share of non-defaults |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| model_only | Living with family | 504 | 13 | 2.58% | 7.3% | 14.1% |
| model_only | Mortgage | 1230 | 18 | 1.46% | 10.1% | 34.4% |
| model_only | Owner | 397 | 6 | 1.51% | 3.4% | 11.1% |
| model_only | Renting | 1443 | 141 | 9.77% | 79.2% | 40.4% |
| model_and_current_rule | Living with family | 504 | 54 | 10.71% | 7.7% | 14.1% |
| model_and_current_rule | Mortgage | 1230 | 71 | 5.77% | 10.1% | 34.4% |
| model_and_current_rule | Owner | 397 | 18 | 4.53% | 2.6% | 11.1% |
| model_and_current_rule | Renting | 1443 | 561 | 38.88% | 79.7% | 40.4% |

| Policy | False flags | FPR | FPR if renters had the mortgage holders' rate |
| --- | ---: | ---: | ---: |
| model_only | 178 | 4.98% | 1.63% |
| model_and_current_rule | 704 | 19.70% | 6.33% |

| Housing status | Applicants | Default rate | Fail the current cashflow rule | Median cost ratio of those who repaid |
| --- | ---: | ---: | ---: | ---: |
| Living with family | 661 | 23.8% | 14.8% | 0.715 |
| Mortgage | 1412 | 12.9% | 7.6% | 0.681 |
| Owner | 458 | 13.3% | 4.6% | 0.691 |
| Renting | 2269 | 36.4% | 54.3% | 0.935 |

## Cut-off options for the model alone

| Allowance | Cut-off | Defaults caught | Recall | False flags | FPR | Precision | Renters FPR | Mortgage FPR | Female minus male (points) | Loan value of false flags | Loan value of missed defaults |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 0.5500 | 511 | 41.68% | 178 | 4.98% | 74.17% | 9.77% | 1.46% | 2.95 | £1.40m | £7.74m |
| 4% | 0.5836 | 477 | 38.91% | 142 | 3.97% | 77.06% | 7.90% | 1.22% | 2.29 | £1.10m | £8.11m |
| 3% | 0.6236 | 434 | 35.40% | 107 | 2.99% | 80.22% | 6.10% | 0.89% | 1.92 | £0.84m | £8.52m |
| 2.5% | 0.6512 | 393 | 32.06% | 89 | 2.49% | 81.54% | 5.13% | 0.65% | 1.53 | £0.64m | £8.89m |
| 2% | 0.6829 | 346 | 28.22% | 71 | 1.99% | 82.97% | 4.23% | 0.49% | 1.48 | £0.52m | £9.28m |
| 1.5% | 0.7046 | 305 | 24.88% | 53 | 1.48% | 85.20% | 3.19% | 0.41% | 0.99 | £0.37m | £9.66m |
| 1% | 0.7620 | 225 | 18.35% | 35 | 0.98% | 86.54% | 2.29% | 0.08% | 0.94 | £0.27m | £10.36m |

## A rule and the cut-off sharing the 5% allowance

The cut-off is re-set for each rule so the whole policy makes no more false flags than 5% of the development non-defaults allows. A rule that alone makes more false flags than that cannot fit.

| Rule | False flags the rule makes alone | Cut-off | Defaults caught | False flags | Renters FPR | Mortgage FPR | Approved with cost ratio of 1.0 or more |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none (model only) | 0 | 0.5500 | 511 | 178 | 9.77% | 1.46% | 825 |
| declared costs at least 3.0 x income | 6 | 0.5528 | 509 | 178 | 9.70% | 1.46% | 826 |
| declared costs at least 2.0 x income | 44 | 0.5723 | 496 | 178 | 10.05% | 1.30% | 834 |
| declared costs at least 1.5 x income | 114 | 0.6201 | 485 | 178 | 10.60% | 0.89% | 832 |
| declared costs at least 1.25 x income | 240 | does not fit | | | | | |
| declared costs at least 1.15 x income | 338 | does not fit | | | | | |
| declared costs at least 1.0 x income | 681 | does not fit | | | | | |
| monthly principal alone at least income | 0 | 0.5500 | 511 | 178 | 9.77% | 1.46% | 825 |

## How far any saved model gets with 1% false flags

1% of the development non-defaults allows 35 false flags. Catching over 500 defaults is 501 or more.

| Model | Defaults caught within 1% | Recall | False flags needed for 501 caught | FPR needed |
| --- | ---: | ---: | ---: | ---: |
| mlp_seed_ensemble | 262 | 21.4% | 141 | 3.95% |
| mlp_cashflow_42 | 261 | 21.3% | 156 | 4.36% |
| hist_monotone_cashflow | 251 | 20.5% | 146 | 4.09% |
| hist_cashflow | 247 | 20.1% | 166 | 4.64% |
| mlp_cashflow_43 | 236 | 19.2% | 142 | 3.97% |
| forest_cashflow | 233 | 19.0% | 162 | 4.53% |
| hist_additive_monotone_cashflow | 229 | 18.7% | 175 | 4.90% |
| final_ebm_frozen | 225 | 18.4% | 166 | 4.64% |
| ebm_current | 225 | 18.4% | 166 | 4.64% |
| mlp_cashflow_44 | 218 | 17.8% | 153 | 4.28% |
| ebm_inner_selected | 218 | 17.8% | 176 | 4.92% |
| ebm_regularised_cashflow | 212 | 17.3% | 168 | 4.70% |
| ebm_cashflow | 206 | 16.8% | 173 | 4.84% |
| logistic_current | 195 | 15.9% | 180 | 5.04% |
| logistic_cashflow | 195 | 15.9% | 184 | 5.15% |
| tree_cashflow | 149 | 12.2% | 266 | 7.44% |

Scores for the other variants are pooled out-of-fold probabilities from the earlier follow-up study, and ties are never split. No monetary cost model was supplied, so these tables show trade-offs and do not choose an allowance.
