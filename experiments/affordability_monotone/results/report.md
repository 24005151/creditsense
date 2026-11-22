# Affordability ratio and monotone EBM

Study date: 2026-11-22

The brief names affordability ratios as feature engineering to justify. My two ratios compare existing debt and expenses with income, but neither includes the loan being applied for. I also found that the EBM's learned curve for loan amount changes direction many times, which would be hard to defend in an applicant's explanation. This study tests a repayment-to-income ratio for both models and monotone shape constraints for the EBM. I kept the app, saved model, SHAP reference and provisional cutoff unchanged and did not use the reserved test split. [Protocol](../protocol.json)

## What I tested

- Affordability ratio: `repayment_to_monthly_income` = (loan amount ÷ term in months) ÷ (annual income ÷ 12). It is the new loan's monthly principal repayment as a share of monthly gross income. No interest rate is supplied, so it understates the true repayment, but it still ranks applications by how much of their income the loan would take.
- Monotone EBM: after fitting, each listed term is made to move in one direction only, using isotonic regression through interpret's `monotonize` function, as the library recommends. Risk may only rise with late payments, existing debt, both existing ratios, monthly expenses, loan amount and the new ratio, and may only fall with income and savings. Loan term, tenure and the categories are left free because their direction is not clear from their meaning alone.

I used 5 outer folds with seed 42 and 3 inner folds with seed 42 plus the outer fold number. Inner held-out scores set each series' cutoffs at 5% and 2.5% false-positive allowances, which I then applied unchanged to the outer fold. I did not choose a winner inside the study.

## Outer held-out results

| Inner allowance | Series | False flags | Detected defaults | Missed defaults | Precision | Recall | Average precision | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5.0% | Logistic baseline | 175 | 474 | 752 | 73.04% | 38.66% | 0.6498 | 0.1358 |
| 5.0% | Logistic + affordability | 167 | 485 | 741 | 74.39% | 39.56% | 0.6509 | 0.1347 |
| 5.0% | EBM baseline | 179 | 524 | 702 | 74.54% | 42.74% | 0.6786 | 0.1300 |
| 5.0% | EBM + affordability | 176 | 523 | 703 | 74.82% | 42.66% | 0.6829 | 0.1292 |
| 5.0% | EBM monotone | 182 | 529 | 697 | 74.40% | 43.15% | 0.6761 | 0.1306 |
| 5.0% | EBM + affordability, monotone | 181 | 523 | 703 | 74.29% | 42.66% | 0.6788 | 0.1300 |
| 2.5% | Logistic baseline | 83 | 340 | 886 | 80.38% | 27.73% | 0.6498 | 0.1358 |
| 2.5% | Logistic + affordability | 85 | 338 | 888 | 79.91% | 27.57% | 0.6509 | 0.1347 |
| 2.5% | EBM baseline | 86 | 402 | 824 | 82.38% | 32.79% | 0.6786 | 0.1300 |
| 2.5% | EBM + affordability | 86 | 404 | 822 | 82.45% | 32.95% | 0.6829 | 0.1292 |
| 2.5% | EBM monotone | 87 | 401 | 825 | 82.17% | 32.71% | 0.6761 | 0.1306 |
| 2.5% | EBM + affordability, monotone | 85 | 404 | 822 | 82.62% | 32.95% | 0.6788 | 0.1300 |

## Changes against each family's baseline on the same folds

Logistic variants are compared with the logistic baseline and EBM variants with the EBM baseline. Spreads are standard deviations across folds, not confidence intervals.

| Inner allowance | Series | FP change | Detected-default change | Mean fold AP difference | Mean fold Brier difference |
| --- | --- | ---: | ---: | ---: | ---: |
| 5.0% | Logistic + affordability | -8 | +11 | +0.0020 ± 0.0065 | -0.0012 ± 0.0011 |
| 5.0% | EBM + affordability | -3 | -1 | +0.0046 ± 0.0048 | -0.0008 ± 0.0009 |
| 5.0% | EBM monotone | +3 | +5 | -0.0023 ± 0.0022 | +0.0006 ± 0.0005 |
| 5.0% | EBM + affordability, monotone | +2 | -1 | +0.0002 ± 0.0055 | +0.0000 ± 0.0011 |
| 2.5% | Logistic + affordability | +2 | -2 | +0.0020 ± 0.0065 | -0.0012 ± 0.0011 |
| 2.5% | EBM + affordability | +0 | +2 | +0.0046 ± 0.0048 | -0.0008 ± 0.0009 |
| 2.5% | EBM monotone | +1 | -1 | -0.0023 ± 0.0022 | +0.0006 ± 0.0005 |
| 2.5% | EBM + affordability, monotone | -1 | +2 | +0.0002 ± 0.0055 | +0.0000 ± 0.0011 |

## Fairness gaps at the 5% allowance

| Series | Female minus Male FPR, points | Renting minus Mortgage FPR, points |
| --- | --- | --- |
| Logistic baseline | +3.56 (+2.14 to +5.04) | +7.73 (+6.08 to +9.44) |
| Logistic + affordability | +3.32 (+1.93 to +4.76) | +7.30 (+5.67 to +9.00) |
| EBM baseline | +2.56 (+1.13 to +4.04) | +8.28 (+6.60 to +10.03) |
| EBM + affordability | +2.95 (+1.53 to +4.42) | +8.24 (+6.59 to +9.96) |
| EBM monotone | +2.85 (+1.41 to +4.35) | +8.34 (+6.64 to +10.10) |
| EBM + affordability, monotone | +3.02 (+1.58 to +4.51) | +8.30 (+6.63 to +10.03) |

## Shape of the learned effects

Direction changes count how often an EBM term's score switches between rising and falling across its bins, averaged over the five outer fits. Zero means the term moves in one direction only.

| Term | Declared direction | EBM baseline | EBM + affordability | EBM monotone | EBM + affordability, monotone |
| --- | --- | ---: | ---: | ---: | ---: |
| num_late_payments_24m | increasing | 0.2 | 0.2 | 0.0 | 0.0 |
| existing_debt_gbp | increasing | 17.2 | 8.4 | 0.0 | 0.0 |
| debt_to_annual_income | increasing | 7.2 | 5.2 | 0.0 | 0.0 |
| monthly_expenses_gbp | increasing | 80.8 | 74.4 | 0.0 | 0.0 |
| expenses_to_monthly_income | increasing | 28.6 | 25.6 | 0.0 | 0.0 |
| loan_amount_gbp | increasing | 41.6 | 32.2 | 0.0 | 0.0 |
| repayment_to_monthly_income | increasing | — | 10.0 | — | 0.0 |
| annual_income_gbp | decreasing | 5.8 | 9.2 | 0.0 | 0.0 |
| savings_balance_gbp | decreasing | 29.6 | 19.0 | 0.0 | 0.0 |
| loan_term_months | none | 0.0 | 0.0 | 0.0 | 0.0 |

How the loan's own effects change when the affordability ratio is present (mean over outer fits; logistic coefficients are per standard deviation, EBM values are last-bin minus first-bin score):

| Term | Logistic baseline | Logistic + affordability | EBM baseline | EBM + affordability |
| --- | ---: | ---: | ---: | ---: |
| loan_term_months | -0.366 | -0.121 | -1.156 | -0.447 |
| loan_amount_gbp | +0.436 | +0.092 | +1.334 | +0.127 |
| repayment_to_monthly_income | — | +0.390 | — | +1.155 |

## What this shows

Logistic baseline gave 175 false flags and 474 detected defaults at the primary allowance, the comparison point for its family.
EBM baseline gave 179 false flags and 524 detected defaults at the primary allowance, the comparison point for its family.

Logistic + affordability: -8 false flags and +11 detected defaults at 5%; +2 and -2 at 2.5%. Average precision changes by +0.0020 on average across folds.

EBM + affordability: -3 false flags and -1 detected defaults at 5%; +0 and +2 at 2.5%. Average precision changes by +0.0046 on average across folds.

EBM monotone: +3 false flags and +5 detected defaults at 5%; +1 and -1 at 2.5%. Average precision changes by -0.0023 on average across folds.

EBM + affordability, monotone: +2 false flags and -1 detected defaults at 5%; -1 and +2 at 2.5%. Average precision changes by +0.0002 on average across folds.

With the affordability ratio present, the loan-term effect in logistic regression changes from -0.366 to -0.121, and the loan-amount effect from +0.436 to +0.092, while the ratio itself takes +0.390.
With the affordability ratio present, the loan-term effect in the EBM changes from -1.156 to -0.447, and the loan-amount effect from +1.334 to +0.127, while the ratio itself takes +1.155.
Much of what looked like a longer term lowering risk is the smaller monthly repayment it brings, which the ratio now measures directly.

After monotonising, the constrained EBM terms have 0 direction changes at most, so each moves in one direction only.


## Limits

These are further development results from applicants I had already used for earlier choices, not a final test. Inner allowances need not hold on outer folds or future applicants. Six series at two allowances are exploratory comparisons, so small differences do not prove which version is best. The repayment excludes interest. Monotonising changes the EBM's curves after fitting, so its explanation describes the constrained model actually scored here.

## Saved evidence

[Provenance](metadata.json) · [Outer predictions](oof_predictions.csv) · [Outer fold results](cv_folds.csv) · [Inner cutoffs](inner_results.csv) · [Pooled and paired summaries](summary.csv) · [Group errors](group_errors.csv) · [Fairness gaps](fairness_gaps.csv) · [Term shapes and loan effects](term_diagnostics.csv) · [Calibration bins](calibration.csv)

```bash
OMP_NUM_THREADS=1 python -m experiments.affordability_monotone.run --review-date 2026-11-22
```
