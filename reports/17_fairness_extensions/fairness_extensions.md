# Selected model fairness and review extension

Analysis date: 2026-11-26

I used the saved development out-of-fold scores at the existing common cut-off. I did not fit a model, change a threshold or read the reserved split. The same shared referral function now supplies the app's workflow status. The underlying model recommendation remains separate from a final staff outcome.

## Current model and referral coverage

The model detects 511 defaults, falsely flags 178 non-defaulting records and misses 715 defaults among 4,800 development records. The common cut-off is 54.99752098%.

The referral rule covers 351 of 689 declines (50.9%), including 119 false flags and 232 defaults. This is coverage only. No reviewer outcomes establish how many errors would be corrected. Approving everyone referred would also approve the recorded defaults in that set.

## Sex by housing intersections

I fixed this intersection before calculating its results. The class-count warning uses fewer than 50 defaults or 50 non-defaults, rather than the total group size. Rates with small denominators are inconclusive and are not used to rank groups.

| Sex | Housing | Applicants | False flags / non-defaults | FPR and 95% range | Missed / defaults | Small class warning |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Female | Living with family | 328 | 7/245 | 2.9% (1.4% to 5.8%) | 67/83 | No |
| Female | Mortgage | 653 | 13/554 | 2.3% (1.4% to 4.0%) | 81/99 | No |
| Female | Owner | 218 | 3/187 | 1.6% (0.5% to 4.6%) | 26/31 | Yes |
| Female | Renting | 1136 | 88/714 | 12.3% (10.1% to 14.9%) | 190/422 | No |
| Male | Living with family | 333 | 6/259 | 2.3% (1.1% to 5.0%) | 58/74 | No |
| Male | Mortgage | 759 | 5/676 | 0.7% (0.3% to 1.7%) | 69/83 | No |
| Male | Owner | 240 | 3/210 | 1.4% (0.5% to 4.1%) | 30/30 | Yes |
| Male | Renting | 1133 | 53/729 | 7.3% (5.6% to 9.4%) | 194/404 | No |

## Calibration within risk bands

For each of the five audit attributes I compare mean predicted risk with the observed default rate in fixed 10-point probability bands and in the existing close-decline band. The observed-minus-predicted gap is positive when observed defaults exceed the predicted average. Its 95% interval is the Wilson outcome-rate interval minus the fixed mean prediction. It does not account for fitting, feature selection or threshold-selection uncertainty, and is not a future-applicant prediction interval.

Agreement in a group's overall mean does not establish calibration in every band, explain away its false-positive gap or establish fair treatment. Empty bands have undefined rates. Thin bands are flagged and should not support strong comparisons.

![Calibration by sex and housing](calibration_by_group.png)

## Limits

- These are synthetic development records, not evidence about a real lending population.
- Each score excludes its own record from fitting, but the common cutoff was selected and described on the same pooled scores.
- Intervals hold fitted scores and threshold fixed; they do not cover model fitting or selection uncertainty.
- The many group and band comparisons have no multiplicity adjustment; small class counts are marked inconclusive.
- Audit fields are excluded from prediction inputs, but other inputs can still act as proxies.
- Referral coverage is not demonstrated error correction; staff decisions and resulting outcomes have not been evaluated.
- No equal-rate or legal-compliance conclusion follows from these tables.

## Saved evidence

[Summary](summary.json) · [Intersection counts](intersectional_errors.csv) · [Calibration bands](calibration_bands.csv) · [Group review coverage](review_coverage_by_group.csv) · [Fixed analysis plan](protocol.json) · [Source hashes](metadata.json)

```sh
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m src.studies.review_fairness_extensions
```
