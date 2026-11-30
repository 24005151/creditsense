# Loan-income regression examples — 27 November 2026

The original model could approve a request whose principal-only instalment exceeded the applicant’s gross monthly income. The app now adds a separate lower-bound rule: declared monthly expenses plus principal-only monthly instalments must leave some gross income. Equality fails too. The rule does not alter the saved model or cut-off.

| Synthetic example | Annual income | Loan / term | Model probability | Original model | Application with lower-bound rule |
| --- | ---: | --- | ---: | --- | --- |
| Original regression | £12,000 | £45,000 / 12 months | 18.81% | Approved | Declined |
| Reported million-pound request, 12 months | £13,000 | £1,000,000 / 12 months | 18.81% | Approved | Declined |
| Reported million-pound request, 72 months | £13,000 | £1,000,000 / 72 months | 12.70% | Approved | Declined |
| Inside loan range but insufficient cash flow | £13,000 | £45,000 / 72 months | 12.70% | Approved | Declined |
| Lower-bound pass only | £13,000 | £800 / 72 months | 2.16% | Approved | Approved |

## Why the original score could stay low

The conversion from annual to monthly income was already correct. The EBM has monotone effects for income, loan amount and the repayment ratio, but their learned effects are finite. Inputs beyond the final learned bin receive the same end-bin contribution. A monotone effect therefore need not make a request fail the model cut-off, even for a very large loan. Other favourable model effects can outweigh it.

The development loan range is £800–£45,000; annual income is £6,500–£171,520. The largest development principal-to-gross-income ratio is 0.823499. A £1 million request is outside observed loan support. The unchanged predictor must not be presented as a validated extrapolation to that amount.

## Scope and evidence

The rule uses gross income, declared expenses and principal only. Tax, interest and fees are missing, as are any debt servicing and dependant costs not already declared. Failing is evidence of insufficient income even under these optimistic assumptions. Passing does not establish affordability or full creditworthiness. No percentage cap or income multiple was invented or tuned.

These examples are fictional and have no default labels. They show a software regression and its correction, not better predictive performance. The 26 November reserved evaluation remains evidence for the frozen model, not independent validation of this new 27 November application rule. No model was fitted and no reserved record was read to produce this report.

## Files to inspect

- `src/model/application_policy.py`: the separate binary application decision and lower-bound calculation.
- `tests/test_application_policy.py`: regression cases, equality, inclusive risk cut-off, invalid values and arithmetic extremes.
- `src/model/final_model.py`: unchanged predictor definition, principal-only feature and monotone directions.
- `src/core/preprocessing.py`: unchanged original data checks and annual-to-monthly conversion.
- `reports/22_feedback/affordability_examples/regression_examples.json`: all twenty synthetic inputs, probabilities, decisions, calculation values and saved-file fingerprints.

The original counterfactual search in `src/explain/what_if.py` checked the predictor alone. Any suggestion displayed as an application approval also needs the new application-policy check; otherwise a below-cut-off score could still fail the lower bound.
