# Cashflow rule alternatives

Review date: 2026-11-27

Saved development out-of-fold scores only. No model was fitted or rescored, the frozen cut-off was not changed and the reserved split was not read. The rules are judged on the records used to develop the model, so these are development findings, not an independent test.

Development range used by the range guard: income 6,500 to 171,520; largest loan 45,000.

## Rules

* **none**: No separate rule: the model decides alone.
* **current**: Decline when declared monthly expenses plus monthly principal reach gross monthly income (Entry 46).
* **repayment_only**: Decline when the monthly principal alone reaches gross monthly income.
* **range_guard**: Decline when income is outside the development range or the loan is above the largest development loan.
* **range_and_repayment**: Decline under either the range guard or the repayment-only rule.

## Selected EBM at its frozen cut-off

| Rule | Defaults caught | False flags | FPR (95% interval) | Recall | Extra declines (defaults / non-defaults) | Default rate of extra declines | Default rate of approved | Approved though failing the current rule |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| none | 511 | 178 | 4.98% (4.31% to 5.74%) | 41.68% | 0 (0 / 0) | n/a | 17.39% | 825 |
| current | 810 | 704 | 19.70% (18.43% to 21.03%) | 66.07% | 825 (299 / 526) | 36.24% | 12.66% | 0 |
| repayment_only | 511 | 178 | 4.98% (4.31% to 5.74%) | 41.68% | 0 (0 / 0) | n/a | 17.39% | 825 |
| range_guard | 511 | 178 | 4.98% (4.31% to 5.74%) | 41.68% | 0 (0 / 0) | n/a | 17.39% | 825 |
| range_and_repayment | 511 | 178 | 4.98% (4.31% to 5.74%) | 41.68% | 0 (0 / 0) | n/a | 17.39% | 825 |

## False-positive rate by group

| Rule | Female | Male | Female minus male (points) | Renting | Mortgage | Renting minus mortgage (points) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 6.53% | 3.58% | 2.95 | 9.77% | 1.46% | 8.31 |
| current | 21.59% | 17.98% | 3.61 | 38.88% | 5.77% | 33.10 |
| repayment_only | 6.53% | 3.58% | 2.95 | 9.77% | 1.46% | 8.31 |
| range_guard | 6.53% | 3.58% | 2.95 | 9.77% | 1.46% | 8.31 |
| range_and_repayment | 6.53% | 3.58% | 2.95 | 9.77% | 1.46% | 8.31 |

## Default rate by cashflow ratio

The ratio is declared monthly expenses plus monthly principal divided by gross monthly income. The current rule declines at 1.0 and above.

| Ratio band | Applicants | Default rate | Approved by the model | Default rate of those |
| --- | ---: | ---: | ---: | ---: |
| [0.0, 0.5) | 252 | 11.90% | 252 | 11.90% |
| [0.5, 0.7) | 1171 | 11.27% | 1165 | 11.16% |
| [0.7, 0.85) | 1100 | 12.55% | 1084 | 11.99% |
| [0.85, 1.0) | 817 | 17.99% | 785 | 16.05% |
| [1.0, 1.15) | 581 | 40.96% | 455 | 31.65% |
| [1.15, 1.5) | 593 | 62.23% | 279 | 43.37% |
| [1.5, inf) | 286 | 60.14% | 91 | 37.36% |

## Other model families under each rule

Each model uses the cut-off the earlier follow-up chose for a 5% model-only false-flag allowance within each fold. Rows show false flags (defaults caught).

| Model | none | current | repayment_only | range_guard | range_and_repayment |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic_current | 167 (485) | 725 (838) | 167 (485) | 167 (485) | 167 (485) |
| logistic_cashflow | 166 (478) | 725 (837) | 166 (478) | 166 (478) | 166 (478) |
| tree_cashflow | 83 (307) | 681 (779) | 83 (307) | 83 (307) | 83 (307) |
| forest_cashflow | 179 (517) | 681 (779) | 179 (517) | 179 (517) | 179 (517) |
| hist_cashflow | 160 (490) | 699 (809) | 160 (490) | 160 (490) | 160 (490) |
| hist_monotone_cashflow | 146 (494) | 697 (812) | 146 (494) | 146 (494) | 146 (494) |
| hist_additive_monotone_cashflow | 163 (490) | 685 (787) | 163 (490) | 163 (490) | 163 (490) |
| ebm_current | 181 (523) | 705 (813) | 181 (523) | 181 (523) | 181 (523) |
| ebm_cashflow | 180 (510) | 697 (808) | 180 (510) | 180 (510) | 180 (510) |
| ebm_regularised_cashflow | 182 (509) | 693 (804) | 182 (509) | 182 (509) | 182 (509) |
| mlp_cashflow_42 | 176 (539) | 712 (822) | 176 (539) | 176 (539) | 176 (539) |
| mlp_cashflow_43 | 173 (532) | 718 (826) | 173 (532) | 173 (532) | 173 (532) |
| mlp_cashflow_44 | 167 (527) | 706 (823) | 167 (527) | 167 (527) | 167 (527) |
| mlp_seed_ensemble | 179 (546) | 710 (827) | 179 (546) | 179 (546) | 179 (546) |
| ebm_inner_selected | 184 (511) | 696 (806) | 184 (511) | 184 (511) | 184 (511) |

## Reading the tables

* repayment_only, range_guard, range_and_repayment add no declines on these records: no development application is outside the development range or has monthly principal alone at or above gross monthly income. On development data they equal the model alone (178 false flags, 511 defaults caught), and what they do to requests outside the range cannot be measured here.
* The current rule adds 825 declines (299 defaults, 526 non-defaults), a default rate of 36.24%. Applications approved with no rule default at 17.39%, and at 12.66% once the rule is added.
* The default rate climbs steeply at the rule's boundary (see the ratio table), so the extra declines are a higher-risk group than the applications approved, even though 526 of the 825 are labelled non-default.

## What this does not show

A label of no default within 24 months does not show that a loan was affordable, so a false flag against that label is not the same as an unfair affordability decision. The rule is also not fitted: none of these rules was chosen by searching for the best false-flag count. The comparison reports what each policy statement costs and lets through.
