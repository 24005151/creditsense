# Preprocessing evidence

27 November 2026. This folder records a separate development study; no app, saved-model or cut-off change was deployed.

| Evidence | Purpose |
| --- | --- |
| [Preprocessing differences](figures/preprocessing_differences.png) | Generated scientific figure from saved primary outer-fold outcomes. Negative FP changes are favourable; negative detection changes mean more defaults missed. This is not a screenshot. |
| [Original training log](../../experiments/ebm_preprocessing/results/training-log.txt) | The completed 120-fit nested comparison and six primary summaries. Fold-fitting elapsed time is about 188 seconds; final metadata includes output/summary time at about 189 seconds. |
| [Focused software-test log](../../experiments/ebm_preprocessing/results/software-tests.txt) | 39 checks: 27 existing preprocessing tests and 12 new representation/isolation tests. This is not predictive accuracy or the full project suite. |
| [Saved-result verification](../../experiments/ebm_preprocessing/results/verification.json) | Independent reconstruction of fitting rows, medians, 90 inner cut-offs, saved outcomes and group/stress metrics. No fitting or reserved input. |
| [Native missing-value warnings](../../experiments/ebm_preprocessing/results/fit_events.csv) | Twenty retained library warnings about standard visualisations omitting missing bins; a future explanation must display those effects explicitly. |
| [Validation boundary records](../../experiments/ebm_preprocessing/results/validation_boundaries.json) | Actual application rejects fractional counts and boolean numeric values. Direct raw-pipeline acceptance does not imply application acceptance. |

An additional native terminal screenshot was attempted, but the capture service returned `noWindowsAvailable`. No terminal screenshot was created for this study. The test log and figure remain available as their actual evidence types; earlier terminal captures remain in studies 22 and 23.
