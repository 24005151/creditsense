# Errors by group and application segment

Study date: 2026-11-22

My earlier fairness checks concentrated on sex, which I chose as the primary audit attribute on 28 October. This review covers all five audit attributes in the data dictionary and five application inputs, so I can see where errors concentrate and where the model should not be trusted. I used the outer held-out predictions already saved by the 21 November follow-up for logistic regression, the additive EBM and gradient boosting. I fitted no model, changed nothing in the app and did not read the reserved test split.

## Method

Each of the 4,800 development applicants has one outer held-out probability per model, from a fit that excluded that applicant. Cutoffs were chosen inside each outer training fold at 5% and 2.5% false-positive allowances. The false-positive rate (FPR) is false flags divided by non-defaulting applicants. The false-negative rate (FNR) is missed defaults divided by defaulting applicants. Ranges in brackets are 95% Wilson intervals. Gaps compare each group with the largest group for that attribute and use Newcombe intervals. Groups with fewer than 50 defaults or non-defaults are marked small and left out of the spread table. The main tables use the 5% allowance; the CSV files also contain the 2.5% allowance and gradient boosting.

## Spread of error rates within each audit attribute

| Attribute | Model | Highest FPR | Lowest FPR | FPR spread, points | Highest FNR | Lowest FNR | FNR spread, points |
| --- | --- | --- | --- | ---: | --- | --- | ---: |
| Age band | Logistic regression | 35–44 5.5% | 65 and over 2.1% | 3.4 | 55–64 70.8% | 35–44 59.8% | 11.1 |
| Age band | Additive EBM | 25–34 5.9% | 65 and over 1.4% | 4.5 | 55–64 72.2% | 35–44 54.8% | 17.4 |
| Sex | Logistic regression | Female 6.8% | Male 3.2% | 3.6 | Male 62.6% | Female 60.2% | 2.4 |
| Sex | Additive EBM | Female 6.4% | Male 3.8% | 2.6 | Male 58.2% | Female 56.4% | 1.8 |
| Marital status | Logistic regression | Married 5.4% | Widowed 0.0% | 5.4 | Single 62.3% | Married 60.5% | 1.8 |
| Marital status | Additive EBM | Single 5.2% | Widowed 2.2% | 3.0 | Divorced 59.8% | Married 55.3% | 4.5 |
| Residency status | Logistic regression | Visa Holder 5.4% | Settled Status 4.5% | 0.9 | Settled Status 62.9% | UK Citizen 61.1% | 1.8 |
| Residency status | Additive EBM | UK Citizen 5.1% | Settled Status 4.5% | 0.6 | Visa Holder 59.5% | UK Citizen 56.8% | 2.7 |
| Housing status | Logistic regression | Renting 9.4% | Mortgage 1.6% | 7.7 | Owner 88.5% | Renting 51.5% | 37.1 |
| Housing status | Additive EBM | Renting 9.9% | Owner 1.5% | 8.4 | Owner 91.8% | Renting 44.8% | 47.0 |

## Housing status

| Group | Applicants | Default rate | Logistic FPR | EBM FPR | Logistic FNR | EBM FNR |
| --- | ---: | ---: | --- | --- | --- | --- |
| Living with family | 661 | 23.8% | 2.0% (1.1%–3.6%) | 2.0% (1.1%–3.6%) | 77.1% (69.9%–83.0%) | 79.6% (72.6%–85.2%) |
| Mortgage | 1412 | 12.9% | 1.6% (1.1%–2.5%) | 1.6% (1.1%–2.5%) | 83.5% (77.4%–88.2%) | 83.0% (76.8%–87.7%) |
| Owner | 458 | 13.3% | 2.5% (1.4%–4.6%) | 1.5% (0.7%–3.3%) | 88.5% (78.2%–94.3%) | 91.8% (82.2%–96.4%) |
| Renting | 2269 | 36.4% | 9.4% (8.0%–11.0%) | 9.9% (8.5%–11.6%) | 51.5% (48.0%–54.8%) | 44.8% (41.4%–48.2%) |

## Gaps against the largest group

Positive values mean a higher rate than the reference group. Small groups are marked with an asterisk.

| Attribute | Group compared with reference | Logistic FPR gap, points | EBM FPR gap, points | Logistic FNR gap, points | EBM FNR gap, points |
| --- | --- | --- | --- | --- | --- |
| Age band | Under 25* vs 35–44 | +8.8 (+0.1 to +26.0) | +5.0 (-2.2 to +21.5) | -1.9 (-23.9 to +17.6) | -2.2 (-23.6 to +18.3) |
| Age band | 25–34 vs 35–44 | -0.2 (-2.1 to +1.9) | +0.2 (-1.8 to +2.3) | +1.4 (-5.1 to +7.8) | +3.2 (-3.4 to +9.8) |
| Age band | 45–54 vs 35–44 | -1.2 (-3.0 to +0.7) | -1.7 (-3.5 to +0.2) | +1.5 (-6.2 to +8.9) | +2.1 (-5.7 to +9.7) |
| Age band | 55–64 vs 35–44 | -2.4 (-4.3 to +0.3) | -2.6 (-4.6 to +0.0) | +11.1 (-1.0 to +21.3) | +17.4 (+5.3 to +27.4) |
| Age band | 65 and over* vs 35–44 | -3.4 (-5.4 to +0.6) | -4.3 (-6.1 to -0.6) | +12.2 (-7.8 to +26.7) | +1.2 (-18.3 to +19.1) |
| Sex | Female vs Male | +3.6 (+2.1 to +5.0) | +2.6 (+1.1 to +4.0) | -2.4 (-7.9 to +3.0) | -1.8 (-7.3 to +3.7) |
| Marital status | Divorced vs Married | -1.4 (-3.2 to +0.9) | -0.6 (-2.4 to +1.8) | +1.1 (-7.4 to +9.1) | +4.5 (-4.0 to +12.6) |
| Marital status | Single vs Married | -0.6 (-2.2 to +1.1) | +0.0 (-1.6 to +1.8) | +1.8 (-4.4 to +7.9) | +4.3 (-2.0 to +10.5) |
| Marital status | Widowed* vs Married | -5.4 (-6.5 to -1.3) | -3.0 (-4.9 to +2.6) | +10.1 (-13.9 to +26.6) | +9.4 (-14.3 to +27.8) |
| Residency status | Settled Status vs UK Citizen | -0.4 (-2.2 to +2.0) | -0.6 (-2.4 to +1.8) | +1.8 (-6.5 to +9.6) | +1.7 (-6.7 to +9.7) |
| Residency status | Visa Holder vs UK Citizen | +0.5 (-1.8 to +4.0) | -0.5 (-2.6 to +2.9) | +0.2 (-9.6 to +9.3) | +2.7 (-7.1 to +11.9) |
| Housing status | Living with family vs Renting | -7.4 (-9.2 to -5.2) | -7.9 (-9.8 to -5.8) | +25.6 (+17.7 to +32.4) | +34.8 (+27.1 to +41.3) |
| Housing status | Mortgage vs Renting | -7.7 (-9.4 to -6.1) | -8.3 (-10.0 to -6.6) | +32.1 (+25.1 to +37.9) | +38.2 (+31.2 to +44.0) |
| Housing status | Owner vs Renting | -6.8 (-8.8 to -4.4) | -8.4 (-10.2 to -6.1) | +37.1 (+26.2 to +43.8) | +47.0 (+36.8 to +52.7) |

## Application segments

ROC AUC is shown where a segment has at least 20 defaults and 20 non-defaults. It measures how well the model ranks defaulters above non-defaulters within that segment.

| Input | Level | Applicants | Default rate | Logistic FPR | EBM FPR | Logistic FNR | EBM FNR | Logistic AUC | EBM AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Employment status | Fixed-term | 493 | 28.2% | 5.6% | 7.1% | 62.6% | 59.0% | 0.790 | 0.803 |
| Employment status | Permanent | 3283 | 22.8% | 3.9% | 3.5% | 65.8% | 62.6% | 0.819 | 0.833 |
| Employment status | Retired | 66 | 18.2% | 5.6% | 3.7% | 75.0% | 58.3% | — | — |
| Employment status | Self-employed | 546 | 23.1% | 3.8% | 4.5% | 65.9% | 61.9% | 0.833 | 0.844 |
| Employment status | Unemployed | 181 | 51.4% | 20.5% | 21.6% | 41.9% | 39.8% | 0.781 | 0.761 |
| Employment status | Zero-hours | 231 | 46.8% | 16.3% | 20.3% | 38.9% | 27.8% | 0.806 | 0.824 |
| Credit history | All paid on time | 1383 | 17.1% | 2.1% | 2.4% | 79.2% | 68.6% | 0.816 | 0.828 |
| Credit history | Critical account | 79 | 69.6% | 54.2% | 66.7% | 20.0% | 25.5% | 0.745 | 0.699 |
| Credit history | Existing credits paid | 1573 | 20.7% | 2.5% | 3.0% | 72.7% | 68.1% | 0.823 | 0.831 |
| Credit history | No credits taken | 690 | 27.0% | 5.0% | 6.2% | 61.8% | 53.8% | 0.807 | 0.830 |
| Credit history | Past delays | 1075 | 39.3% | 12.6% | 10.4% | 47.8% | 48.2% | 0.786 | 0.793 |
| Current account status | 0 to 500 GBP | 1746 | 25.0% | 4.6% | 4.2% | 62.0% | 56.8% | 0.822 | 0.839 |
| Current account status | 500 GBP or more | 1572 | 23.2% | 4.4% | 4.6% | 66.3% | 61.6% | 0.805 | 0.820 |
| Current account status | No account | 475 | 20.6% | 3.2% | 4.8% | 70.4% | 57.1% | 0.858 | 0.849 |
| Current account status | Overdrawn | 1007 | 32.4% | 7.3% | 7.3% | 52.1% | 53.1% | 0.837 | 0.845 |
| Loan purpose | Business | 389 | 25.4% | 4.1% | 3.8% | 63.6% | 60.6% | 0.814 | 0.840 |
| Loan purpose | Car | 1124 | 25.4% | 5.8% | 4.7% | 61.2% | 53.8% | 0.820 | 0.841 |
| Loan purpose | Debt consolidation | 1000 | 31.9% | 6.0% | 5.9% | 52.0% | 47.6% | 0.852 | 0.856 |
| Loan purpose | Education | 408 | 25.0% | 5.9% | 7.5% | 62.7% | 58.8% | 0.818 | 0.833 |
| Loan purpose | Holiday | 342 | 17.3% | 3.2% | 2.5% | 72.9% | 81.4% | 0.804 | 0.815 |
| Loan purpose | Home improvement | 829 | 24.1% | 3.7% | 5.6% | 66.0% | 60.5% | 0.813 | 0.821 |
| Loan purpose | Medical | 284 | 22.9% | 3.7% | 4.6% | 66.2% | 66.2% | 0.799 | 0.818 |
| Loan purpose | Other | 424 | 22.6% | 4.6% | 4.3% | 68.8% | 66.7% | 0.804 | 0.810 |
| Application channel | Branch | 768 | 23.6% | 4.4% | 5.1% | 64.6% | 59.7% | 0.818 | 0.831 |
| Application channel | Broker | 981 | 26.5% | 4.6% | 4.7% | 56.2% | 55.8% | 0.835 | 0.837 |
| Application channel | Online | 2620 | 25.6% | 5.2% | 5.1% | 63.0% | 56.8% | 0.822 | 0.838 |
| Application channel | Phone | 431 | 26.5% | 4.4% | 5.0% | 57.9% | 59.6% | 0.828 | 0.837 |

## Scores close to the cutoff

Distance is measured from each applicant's own fold cutoff, in percentage points of estimated risk.

| Distance from cutoff | Logistic applicants | Logistic default rate | EBM applicants | EBM default rate |
| --- | ---: | ---: | ---: | ---: |
| More than 10 points below | 3849 | 15.7% | 3823 | 14.6% |
| Up to 10 points below | 302 | 49.3% | 274 | 52.2% |
| Up to 10 points above | 248 | 61.3% | 230 | 57.8% |
| More than 10 points above | 401 | 80.3% | 473 | 82.7% |

## What this shows

For logistic regression, the widest FPR spread is within housing status, at 7.7 points. I need to discuss this alongside the sex gap rather than treating sex as the only audit.

Renters default at 36.4% against 12.9% for mortgage holders. Logistic regression falsely flags 9.4% of non-defaulting renters against 1.6% of non-defaulting mortgage holders, but misses 51.5% of defaulting renters against 83.5% of defaulting mortgage holders. The errors run in opposite directions: renters are more likely to be wrongly flagged, while defaults among mortgage holders are mostly missed.

Compared with logistic regression, the EBM narrows the Female minus Male FPR gap from 3.56 to 2.56 points, but widens the gap between renters and mortgage holders from 7.73 to 8.28 points. Neither model reduces every gap, so fairness alone does not settle the choice between them.

Other gaps for the logistic model whose intervals exclude zero, leaving out small groups: none.
Other gaps for the EBM whose intervals exclude zero, leaving out small groups: age band 55–64 vs 35–44: FNR gap +17.4 points (+5.3 to +27.4).

The logistic model falsely flags more than 10% of non-defaulting applicants in these segments: Unemployed 20.5%; Zero-hours 16.3%; Past delays 12.6%. A non-defaulting applicant in these segments is the most likely to be wrongly flagged, so these flags most need a person to check them.

For logistic regression, 302 applicants score up to 10 points below their cutoff and 248 score up to 10 points above it. Their observed default rates are 49.3% and 61.3%. Applicants on either side of the cutoff in this band are much more alike than the flag suggests, which supports sending close decisions to a person.

The logistic model ranks applicants least well within: credit history Critical account (0.745); employment status Unemployed (0.781); credit history Past delays (0.786).
The EBM ranks applicants least well within: credit history Critical account (0.699); employment status Unemployed (0.761); credit history Past delays (0.793).

## Limits

These are development results. I had already used these applicants for earlier choices, so they are not a final test. The intervals hold the saved scores and cutoffs fixed, leave out refitting and cutoff-selection uncertainty, and are not adjusted for the many comparisons in this review. Some groups are small.

The audit attributes are not model inputs. Differences between groups arise through correlated inputs and different observed default rates. When groups default at different rates, a model cannot in general give them equal error rates and equally calibrated scores at the same time ([Chouldechova, 2017](https://doi.org/10.1089/big.2016.0047)). These tables describe errors; they do not establish causes, legal compliance or how real applicants would be affected. The data are synthetic.

## Saved evidence

[Audit groups](group_errors.csv) · [Gaps against the largest group](group_gaps.csv) · [Application segments](segment_errors.csv) · [Distance from cutoff](cutoff_bands.csv) · [Provenance](group_errors_metadata.json)

```bash
python -m src.studies.review_group_errors --review-date 2026-11-22
```
