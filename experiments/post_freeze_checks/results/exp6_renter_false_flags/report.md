# Experiment 6: the cut-off trade-off and renters wrongly declined

Experiment 6: the cut-off trade-off, and whether renters who would repay can be declined less often.

My frozen 55% cut-off catches 42% of defaults. A 30% cut-off is where a lender for whom a default costs two to three
times the profit on a repaid loan would sit (it is also where Youden's index and F1 peak). On development data it
catches about 71% of defaults, but it declines about 31% of renters who repaid against 9% of mortgage holders.

I compare three ways of scoring, each trained on the same folds with the same EBM settings and monotone directions:
- baseline: the selected model, unchanged;
- reweighed: training rows weighted so that housing and default are independent in the weighted data
  (Kamiran and Calders, 2012); housing is used only to set the weights;
- housing controlled: housing is a training input, so the other inputs no longer stand in for it, and its term is
  removed when scoring, which gives everyone the average housing effect (Pope and Sydnor, 2011);
- both together;
and, as a reference only, the baseline with a separate cut-off for renters, which uses housing in the decision.

Each is judged at the fixed 30% cut-off, at the cut-off that gives the same number of false flags as the baseline
at 30%, and at my project budget of 178 false flags (5% of non-defaults), so that a method cannot look fairer simply
by declining fewer people. On the project folds I also tabulate the current model at other cut-offs, the cut-offs
standard rules would choose, and the housing-controlled model at fixed cut-offs.

Rates are percentages of the people in each group who repaid (declined is a percentage of all applicants); gaps are in percentage points.

## Operating points on the project folds (seed 42)

| method | rule | cutoff | declined | defaults_caught | recall | false_flags | false_flag_rate | renters_repaid_declined | renters_rate | mortgage_rate | gap_renting_minus_mortgage | bad_rate_in_approved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| current model | frozen cut-off (5% budget) | 0.550 | 14.354 | 511 | 41.680 | 178 | 4.980 | 141 | 9.771 | 1.463 | 8.31 | 17.392 |
| current model | 2.5% false-flag budget | 0.651 | 10.042 | 393 | 32.055 | 89 | 2.490 | 74 | 5.128 | 0.650 | 4.48 | 19.291 |
| current model | 10.0% false-flag budget | 0.420 | 21.979 | 698 | 56.933 | 357 | 9.989 | 263 | 18.226 | 3.902 | 14.32 | 14.099 |
| current model | 20.0% false-flag budget | 0.285 | 33.271 | 882 | 71.941 | 715 | 20.006 | 481 | 33.333 | 9.593 | 23.74 | 10.740 |
| current model | 30.0% false-flag budget | 0.198 | 43.042 | 994 | 81.077 | 1072 | 29.994 | 664 | 46.015 | 16.667 | 29.35 | 8.486 |
| current model | Youden's index | 0.302 | 31.542 | 866 | 70.636 | 648 | 18.131 | 452 | 31.324 | 8.374 | 22.95 | 10.956 |
| current model | best F1 | 0.324 | 29.375 | 834 | 68.026 | 576 | 16.116 | 405 | 28.067 | 7.236 | 20.83 | 11.563 |
| current model | lowest cost if a default costs 1x | 0.476 | 18.042 | 615 | 50.163 | 251 | 7.023 | 196 | 13.583 | 2.276 | 11.31 | 15.531 |
| current model | lowest cost if a default costs 2x | 0.324 | 29.375 | 834 | 68.026 | 576 | 16.116 | 405 | 28.067 | 7.236 | 20.83 | 11.563 |
| current model | lowest cost if a default costs 3x | 0.302 | 31.542 | 866 | 70.636 | 648 | 18.131 | 452 | 31.324 | 8.374 | 22.95 | 10.956 |
| current model | lowest cost if a default costs 5x | 0.186 | 45.354 | 1018 | 83.034 | 1159 | 32.429 | 709 | 49.134 | 18.862 | 30.27 | 7.930 |
| current model | fixed 55% cut-off | 0.550 | 14.333 | 511 | 41.680 | 177 | 4.952 | 140 | 9.702 | 1.463 | 8.24 | 17.388 |
| current model | fixed 45% cut-off | 0.450 | 19.708 | 651 | 53.100 | 295 | 8.254 | 225 | 15.593 | 3.008 | 12.58 | 14.920 |
| current model | fixed 40% cut-off | 0.400 | 23.229 | 728 | 59.380 | 387 | 10.828 | 285 | 19.751 | 4.065 | 15.69 | 13.514 |
| current model | fixed 35% cut-off | 0.350 | 27.083 | 794 | 64.763 | 506 | 14.158 | 360 | 24.948 | 5.935 | 19.01 | 12.343 |
| current model | fixed 30% cut-off | 0.300 | 31.688 | 867 | 70.718 | 654 | 18.299 | 453 | 31.393 | 8.537 | 22.86 | 10.948 |
| housing controlled | fixed 55% cut-off | 0.550 | 12.771 | 478 | 38.989 | 135 | 3.777 | 99 | 6.861 | 1.789 | 5.07 | 17.865 |
| housing controlled | fixed 45% cut-off | 0.450 | 17.979 | 610 | 49.755 | 253 | 7.079 | 179 | 12.405 | 3.415 | 8.99 | 15.646 |
| housing controlled | fixed 40% cut-off | 0.400 | 21.479 | 684 | 55.791 | 347 | 9.709 | 227 | 15.731 | 5.203 | 10.53 | 14.380 |
| housing controlled | fixed 35% cut-off | 0.350 | 25.833 | 763 | 62.235 | 477 | 13.346 | 305 | 21.137 | 7.724 | 13.41 | 13.006 |
| housing controlled | fixed 30% cut-off | 0.300 | 30.438 | 844 | 68.842 | 617 | 17.264 | 380 | 26.334 | 10.081 | 16.25 | 11.441 |

## Project folds (seed 42)

| method | rule | cutoff | ap | auc | declined | defaults_caught | recall | false_flags | false_flag_rate | renters_repaid_declined | renters_rate | mortgage_rate | gap_renting_minus_mortgage | gap_female_minus_male | bad_rate_in_approved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | fixed 30% cut-off | 0.300 | 0.679 | 0.838 | 31.688 | 867 | 70.718 | 654 | 18.299 | 453 | 31.393 | 8.537 | 22.86 | 4.03 | 10.948 |
| baseline | same false flags as baseline at 30% | 0.300 | 0.679 | 0.838 | 31.688 | 867 | 70.718 | 654 | 18.299 | 453 | 31.393 | 8.537 | 22.86 | 4.03 | 10.948 |
| baseline | project budget: 178 false flags | 0.550 | 0.679 | 0.838 | 14.354 | 511 | 41.680 | 178 | 4.980 | 141 | 9.771 | 1.463 | 8.31 | 2.95 | 17.392 |
| reweighed | fixed 30% cut-off | 0.300 | 0.658 | 0.827 | 32.062 | 849 | 69.250 | 690 | 19.306 | 357 | 24.740 | 15.041 | 9.70 | 3.45 | 11.561 |
| reweighed | same false flags as baseline at 30% | 0.308 | 0.658 | 0.827 | 30.917 | 830 | 67.700 | 654 | 18.299 | 344 | 23.839 | 13.902 | 9.94 | 4.25 | 11.942 |
| reweighed | project budget: 178 false flags | 0.506 | 0.658 | 0.827 | 14.208 | 504 | 41.109 | 178 | 4.980 | 106 | 7.346 | 3.984 | 3.36 | 2.51 | 17.533 |
| housing controlled | fixed 30% cut-off | 0.300 | 0.674 | 0.836 | 30.438 | 844 | 68.842 | 617 | 17.264 | 380 | 26.334 | 10.081 | 16.25 | 4.21 | 11.441 |
| housing controlled | same false flags as baseline at 30% | 0.289 | 0.674 | 0.836 | 31.562 | 861 | 70.228 | 654 | 18.299 | 399 | 27.651 | 10.976 | 16.68 | 4.59 | 11.111 |
| housing controlled | project budget: 178 false flags | 0.515 | 0.674 | 0.836 | 14.458 | 516 | 42.088 | 178 | 4.980 | 132 | 9.148 | 2.114 | 7.03 | 2.62 | 17.292 |
| reweighed and housing controlled | fixed 30% cut-off | 0.300 | 0.670 | 0.834 | 32.646 | 871 | 71.044 | 696 | 19.474 | 406 | 28.136 | 12.358 | 15.78 | 4.93 | 10.981 |
| reweighed and housing controlled | same false flags as baseline at 30% | 0.309 | 0.670 | 0.834 | 31.396 | 853 | 69.576 | 654 | 18.299 | 384 | 26.611 | 11.626 | 14.99 | 4.48 | 11.327 |
| reweighed and housing controlled | project budget: 178 false flags | 0.523 | 0.670 | 0.834 | 14.521 | 519 | 42.333 | 178 | 4.980 | 125 | 8.663 | 2.764 | 5.90 | 3.07 | 17.231 |
| separate renter cut-off (reference) | renters at their own cut-off (shown), others 30% | 0.418 | nan | nan | 25.729 | 770 | 62.806 | 465 | 13.011 | 264 | 18.295 | 8.537 | 9.76 | 4.02 | 12.791 |

## Average over 6 fold splits

| method | rule | cutoff | ap | auc | declined | defaults_caught | recall | false_flags | false_flag_rate | renters_repaid_declined | renters_rate | mortgage_rate | gap_renting_minus_mortgage | gap_female_minus_male | bad_rate_in_approved |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | fixed 30% cut-off | 0.300 | 0.679 | 0.838 | 31.590 | 863.0 | 70.392 | 653.333 | 18.280 | 446.667 | 30.954 | 8.550 | 22.40 | 3.65 | 11.055 |
| baseline | same false flags as baseline at 30% | 0.300 | 0.679 | 0.838 | 31.583 | 862.7 | 70.364 | 653.333 | 18.280 | 446.667 | 30.954 | 8.550 | 22.40 | 3.65 | 11.064 |
| baseline | project budget: 178 false flags | 0.548 | 0.679 | 0.838 | 14.535 | 519.7 | 42.387 | 178.000 | 4.980 | 142.333 | 9.864 | 1.585 | 8.28 | 2.94 | 17.217 |
| reweighed | fixed 30% cut-off | 0.300 | 0.658 | 0.827 | 32.076 | 848.3 | 69.195 | 691.333 | 19.343 | 359.500 | 24.913 | 14.932 | 9.98 | 3.87 | 11.584 |
| reweighed | same false flags as baseline at 30% | 0.310 | 0.658 | 0.827 | 30.910 | 830.3 | 67.727 | 653.333 | 18.280 | 344.500 | 23.874 | 13.780 | 10.09 | 4.23 | 11.930 |
| reweighed | project budget: 178 false flags | 0.513 | 0.658 | 0.827 | 13.931 | 490.7 | 40.022 | 178.000 | 4.980 | 103.667 | 7.184 | 4.038 | 3.15 | 2.62 | 17.798 |
| housing controlled | fixed 30% cut-off | 0.300 | 0.675 | 0.836 | 30.444 | 844.5 | 68.883 | 616.833 | 17.259 | 381.833 | 26.461 | 10.095 | 16.37 | 4.14 | 11.427 |
| housing controlled | same false flags as baseline at 30% | 0.288 | 0.675 | 0.836 | 31.604 | 863.7 | 70.446 | 653.333 | 18.280 | 400.333 | 27.743 | 10.799 | 16.94 | 4.21 | 11.036 |
| housing controlled | project budget: 178 false flags | 0.515 | 0.675 | 0.836 | 14.566 | 521.2 | 42.510 | 178.000 | 4.980 | 128.833 | 8.928 | 2.480 | 6.45 | 2.66 | 17.187 |
| reweighed and housing controlled | fixed 30% cut-off | 0.300 | 0.670 | 0.834 | 32.503 | 872.5 | 71.166 | 687.667 | 19.241 | 401.667 | 27.836 | 12.249 | 15.59 | 4.50 | 10.911 |
| reweighed and housing controlled | same false flags as baseline at 30% | 0.309 | 0.670 | 0.834 | 31.448 | 856.2 | 69.834 | 653.333 | 18.280 | 384.167 | 26.623 | 11.572 | 15.05 | 4.35 | 11.239 |
| reweighed and housing controlled | project budget: 178 false flags | 0.527 | 0.670 | 0.834 | 14.472 | 516.7 | 42.142 | 178.000 | 4.980 | 123.833 | 8.582 | 2.886 | 5.70 | 2.84 | 17.278 |
| separate renter cut-off (reference) | renters at their own cut-off (shown), others 30% | 0.423 | nan | nan | 25.726 | 764.2 | 62.330 | 470.667 | 13.169 | 264.000 | 18.295 | 8.550 | 9.75 | 3.88 | 12.954 |

## What this shows

Lowering the cut-off catches more defaults only by declining more people who would repay, and renters bear most of the extra declines, so no cut-off meets both halves of the lender's aim. At my 178-false-flag budget, controlling for housing in training caught about the same defaults as the current model while declining fewer renters who repaid on every fold split, at about 0.004 lower average precision; reweighing narrowed the gap further but caught fewer defaults on every split. None removes the gap: within these data renters default more, and the inputs cannot pick out those who would repay. Both methods use housing in training, which this assessment treats as protected, so adopting either would need legal review and validation on new applicants.

_Development data only. The reserved test set was not used. The frozen model, its 55% cut-off and the app are unchanged; nothing here is adopted._
