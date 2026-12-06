# Application feedback changes — 27 November 2026

## What changed and why

A fictional applicant with annual gross income of £13,000 and a £1 million requested loan could pass the model-only credit check. With the favourable profile retained in `affordability_examples/regression_examples.json`, the unchanged EBM estimates 18.81% default probability for a 12-month request and 12.70% for 72 months, both below its fixed 54.9975% cut-off. The conversion from yearly to monthly income was correct. The problem was that bounded EBM effects can plateau in their last bins and a default-risk cut-off is not an affordability check. Development loan amounts span £800–£45,000.

The application now returns **Approved** or **Declined** for valid applications. There is no pending staff-review outcome or staff form. Invalid entries receive a correction message rather than a lending decision. The previous review module, studies and test evidence remain historical records.

`src/model/application_policy.py` adds a separate, declared principal-only cashflow veto. The request is declined if monthly expenses plus requested principal divided by loan term use up or exceed annual gross income divided by 12. Exact decimal-fraction comparison prevents a tiny floating-point remainder from allowing an equality case to pass. It is a necessary lower-bound check within this demonstration, not a complete affordability or creditworthiness assessment. Income is gross; tax, interest, fees and unreported costs are absent. No product maximum or income multiplier has been invented, and passing does not establish affordability.

The saved EBM, preprocessing, model cut-off and existing SHAP background remain unchanged. The result retains the model-only decision separately from the final application decision. SHAP and LIME explain the predictor, while the notice explains the arithmetic if the separate veto causes a decline.

## Consequences rather than an improvement claim

| Development out-of-fold comparison | Defaults detected | False flags | Defaults missed | Correct non-default decisions | FPR | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen model only | 511 | 178 | 715 | 3,396 | 4.98% | 41.68% |
| Model and new cashflow veto | 810 | 704 | 416 | 2,870 | 19.70% | 66.07% |

The veto adds 825 declines, including 299 recorded defaults and 526 recorded non-defaults. It **does not preserve the 5% model-only allowance** and is not an overall predictive-performance improvement. The audit reports the consequence of an explicit policy rather than tuning it to obtain a desired error rate. Synthetic default-within-24-month labels neither establish full repayment nor directly measure affordability.

This is subsequent development after the reserved evaluation. `src/studies/review_application_policy.py` joins the saved development out-of-fold probabilities to their 4,800 inputs by ID; it does not fit or rescore the predictor. All five audit attributes and sex-by-housing intersections are reported with class sizes, false-flag denominators and fixed-score Wilson intervals. Small classes are marked inconclusive. The current app shows the combined-policy audit before the clearly labelled model-only historical tables. Multiple comparisons, reused development data and synthetic labels limit the findings.

The reserved **130 detected defaults / 49 false flags** remain results for the unchanged model-only decision policy evaluated on 26 November. They do not validate the later combined policy, which needs new independent validation before any real use. The reserved predictive evaluation has not been rerun.

## Explaining both outcomes

`src/model/assess_final.py` now selects stable negative SHAP groups to describe what supported an approval, and stable positive groups to explain a model decline. Up to three signed reasons must remain among the corresponding top three across the saved seed refits. If none is stable, the notice explains that no individual detail was consistently strongest rather than inventing a reason. A cashflow-only decline gives the repayment arithmetic, not protective model factors presented as decline reasons. Notices use everyday words and contain no model probabilities or scores. They do not promise contact or an actual loan offer.

The optional technical view continues to show the SHAP baseline, all 48 effects, output scale and reconstruction. The waterfall describes default log-odds, not percentage-point changes in probability. Technical output also shows any marginal loan/income support warning; absence of that warning does not prove joint-distribution support.

`src/explain/global_ebm_shap.py` supplies the global SHAP diagram. For the no-interaction EBM, transformed-input SHAP values equal native term values minus their full-background means. Related inputs are summed **within each application before absolute values are averaged** across all 4,800 development records. These are model-behaviour magnitudes in log-odds, without direction or a causal interpretation. The chart, numeric CSV and model/reference/file hashes are saved together.

`src/explain/explain_ebm_lime.py` adds the requested LIME diagram for the selected EBM. It samples the 20 original inputs independently using full-development summary statistics, then projects samples to valid categories, non-negative quantities, whole counts, supported terms and structural zeros. The saved pipeline derives ratios and encodes categories. This avoids impossible encoded vectors but does not preserve all dependencies or establish a representative neighbourhood.

LIME uses 5,000 sampled neighbours and a fixed seed of 42. Its local linear surrogate explains class-1 default probability, not SHAP log-odds or the cashflow rule. The app reports actual versus approximate prediction, absolute residual, weighted training R² and fresh 1,000-neighbour R²/MAE. These diagnose surrogate fidelity, not credit-outcome performance. For the approved demonstration, the local prediction differs by 11.42 percentage points; the declined example differs by 2.50 points. SHAP remains the main exact model explanation, with LIME clearly shown as an approximation. A LIME failure leaves the exact SHAP result available with a visible warning.

## Further correctness fixes

- Every suggested alternative is rescored and must pass both the fixed model and the new cashflow check. The search also tries all supported terms rather than trusting the nearest score-only passing term. No alternatives are generated beyond the marginal development loan/income ranges.
- The optional amount search uses an overflow-resistant midpoint. Extreme requests must not crash an otherwise valid decision while searching for alternatives.
- Live assessment rejects Boolean values in numeric inputs and catches oversized integers. Existing whole-number checks remain in place. Validation highlights the affected field, with separate income and loan-amount messages.
- Changing any input clears the previous decision, notice, state, charts and download. A new notice file is prepared only on request and matches the current decision.
- Software checks are recorded separately from predictive model evaluation. The fresh-environment evidence with 399 passing tests remains dated 26 November; later checks belong to this release.

## Files to open in VS Code

| Purpose | File |
| --- | --- |
| Customer form, technical views, clear state and downloads | `app.py` |
| Binary decision and cashflow arithmetic | `src/model/application_policy.py` |
| Both-outcome reasons, exact model checks and notices | `src/model/assess_final.py` |
| Actual individual SHAP | `src/explain/explain_ebm_shap.py` |
| Global grouped SHAP | `src/explain/global_ebm_shap.py` |
| Selected-model LIME and fidelity diagnostics | `src/explain/explain_ebm_lime.py` |
| Waterfall and LIME bar charts | `src/explain/ui_charts.py` |
| Score-only search retained behind final-policy verification | `src/explain/what_if.py` |
| New policy development/group audit | `src/studies/review_application_policy.py` |

The model-card, regulatory-implementation and monitoring descriptions have been updated to distinguish current binary behaviour, historical referral evidence and safeguards still needed for real lending. No GitHub upload is part of this change.

## Verification of this version

All **481 software tests passed**, with one environment warning about physical-core detection, in 85.83 seconds. This count checks software behaviour and is separate from the default-detection results. The original project environment was used. The separate fresh-install verification remains the dated 26 November evidence. `software-tests.txt` shows the full-suite output with the machine-specific path prefix replaced by `$PROJECT_ROOT`. The later wording-only clarification identifies income as gross yearly income before tax and dates the frozen-result reference explicitly. The affected app and assessment checks were rerun.

Seven actual HTTP/API calls checked approval, model decline, £13,000 income with £1 million requests at 12 and 72 months, invalid income, fractional dependants and recovery to a valid approval. `live_api_check.json` stores the actual outcomes. The API omits state and ordinary button outputs; its public response has 35 values.

Six native browser screenshots in `browser-evidence/` show the customer notice, exact technical calculation, complete approved SHAP waterfall, live LIME comparison and residual, global SHAP diagram and £13,000/£1 million decline. The final screenshot uses a 48-month term; the 12/72-month regressions are separately recorded in the tests and API evidence. Screenshots are observed app captures, while `global_shap.png` is a generated analysis figure. Neither is evidence of independent predictive validation.
