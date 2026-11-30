# EBM preprocessing and false flags

27 November 2026. This is a separate development experiment. The live app, saved model, cut-off and explanation references were left unchanged, and nothing was uploaded to GitHub. The reserved test and full raw application CSV were excluded from the fitting copy and were not used by this experiment.

## Answer

The following changes reduced primary false flags while retaining at least the baseline detection count on this development run: Native missing-value bins (822 detected defaults / 710 false flags); Ordinal scores + off-scale flags (822 detected defaults / 710 false flags).

The small primary gains did not persist at the stricter allowance. Native missing bins gave **804 detections / 692 false flags**, compared with the control's **804 / 691**; ordinal scores gave **804 / 697**. Missing-value flags changed neither primary nor secondary decisions. No tested representation improved pooled average precision over the current EBM control. There is no consistent benefit here that justifies replacing the live preprocessing.

These comparisons use cut-offs selected inside each outer training partition. Their **current EBM control is 822 detections / 711 false flags**, matching the previous controlled study. The deployed predictor with its single saved cut-off plus the repayment rule remains **810 / 704** on development data. These scopes must not be mixed when claiming an improvement.

Preprocessing cannot remove the **681 non-default declines imposed by the unchanged repayment rule**. At most 23 of the current app's 704 default-label false flags are additional model declines. That upper bound is not a promise that all 23 can be removed without missing defaults. A non-default-within-24-months label does not prove affordability or full repayment.

## What was checked in the existing code

| Check | Evidence | Finding |
| --- | --- | --- |
| Savings blanks and genuine zeros | `src/core/preprocessing.py`, `ApplicationFeatures.fit/transform` | Median learned from observed account-holder balances inside each fitting partition; no-account zero stays zero. |
| Address-tenure blanks | `build_preprocessor` numeric pipeline | Median learned inside the fitted pipeline, not before cross-validation. |
| Income ratios | `ApplicationFeatures.transform`, `src/model/final_model.py::AffordabilityFeatures` | Debt uses annual income; monthly expenses and principal repayments use monthly income. No annual/monthly mismatch found. |
| Structural zeros | `_validate_inputs` | Unemployed job tenure and no-account savings are checked separately from missing data. |
| Categories | `CATEGORIES`, `OneHotEncoder` | Allowed levels fixed from the dictionary; off-scale categories remain distinguishable. One-hot encoding is a deliberate representation, not an ordinal-coding bug. |
| Scaling | `build_final_pipeline` | Scaling disabled for EBM; retained inside fitting partitions for the earlier logistic pipeline. |
| Leakage and protected inputs | `select_model_inputs` and fit logs | ID, target and all five audit attributes excluded from model inputs. Every learned preprocessing statistic uses fitting rows only. |
| Invalid counts and booleans | `src/model/predict_applicant.py::_prepare_record`, `src/model/assess_final.py::assess` | The actual application rejects fractional counts and Yes/No numeric values. Four boundary records were checked and rejected. Direct pipeline callers must still respect the schema; a raw-validator acceptance is not evidence that the customer app accepts that record. |

No existing preprocessing coding error was found that explains the current false flags. This is a source/test review, not a proof that the synthetic data or every possible input is error-free.

## Is median filling causing the current false flags?

The saved current outer predictions were joined to development rows by ID at the unchanged app cut-off:

| Population | Records | Missing savings | Missing address | Either missing |
| --- | ---: | ---: | ---: | ---: |
| All recorded non-defaults | 3,574 | 160 | 105 | 259 |
| Model-only false flags | 178 | 4 | 4 | 8 |
| Model-added false flags among repayment-rule passers | 23 | 0 | 1 | 1 |
| Repayment-rule false flags | 681 | 23 | 19 | 41 |

Twenty-two of the 23 additional model false flags have neither missing field. Changing imputation may still alter learned curves and other decisions, but there is no evidence that a widespread median-filling error is the cause. The [missingness audit](../../experiments/ebm_preprocessing/results/current_missingness_audit.csv) and [application-boundary checks](../../experiments/ebm_preprocessing/results/validation_boundaries.json) retain the exact counts and messages.

## Controlled alternatives

| Variant | Transformed inputs | Change from the relevant control |
| --- | ---: | --- |
| Current EBM | 48 | Exact unchanged pipeline and EBM settings. |
| Missing-value flags | 50 | Add two 0/1 indicators before median filling; retain existing values and structural zeros. |
| Native missing-value bins | 48 | Keep genuine savings/address blanks for EBM's separate missing bins instead of replacing with medians. |
| Native categories | 23 | Pass six original categorical fields as nominal strings, replacing their one-hot groups. Keep numerical preparation and all six category meanings. |
| Native categories + missing flags | 25 | Add the same two flags to the native-category variant; together these complete a 2×2 comparison. |
| Ordinal scores + off-scale flags | 45 | Replace the two ordinal one-hot groups with the semantic scores and off-scale flags already defined in study 13. Other category groups stay one-hot. |

All variants retain the same original nine financial direction constraints and no interactions. Native categories remain unordered, including `No account` and `No credits taken`. The ordinal EBM variant learns nonlinear curves; it does **not** assume equal log-odds changes per step. No new direction constraint was added to its score/flag terms. Every fitted model passed the single-input-term and original-direction checks. The native-category representation also activates EBM's native categorical grouping/smoothing defaults, so its effects cannot be attributed to reducing the column count alone.

The [InterpretML API](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html) documents native nominal inputs, separate missing bins and post-fit monotonisation. Separate missing bins can overfit when missingness is rare. Missingness flags can encode collection practices or proxy information that later changes. Neither treatment is automatically superior. The [scikit-learn imputation documentation](https://scikit-learn.org/1.7/modules/impute.html) describes the median-and-indicator alternatives.

## Validation design

Six fixed variants used the same five stratified outer folds (seed 42) and three inner folds (seed 42 + outer-fold number). All medians, model fitting and cut-off selection occurred inside outer training partitions. Every outer validation row was excluded from all inner fits for its fold. There were **120 base fits in 189.3 seconds**. Fitting warnings: **20**.

All 20 warning rows belong to native missing-value fits. InterpretML warns that its standard visualisations omit the missing bin; the bin's effect must be inspected explicitly in `term_scores_[term_index][0]`. These are retained warnings, not ignored training failures. Adoption would require displaying and explaining missing-bin contributions as well as rebuilding the reference artifacts. The one-record primary gain does not justify that change on the evidence here.

The primary inner cut-off allows at most 1% additional false flags among repayment-rule-passing non-defaults. A stricter 0.5% scenario is secondary; the earlier 5% model-only scenario is also saved. These are exploratory selection allowances, not agreed lender cost limits or guarantees about outer/future rates. The combined rule still has a 681/3,574 = 19.05% minimum development FPR. No model or rule was changed to make that floor disappear.

The protocol and source hashes were saved before fitting. Inner OOF probabilities are retained for all 19,200 outer-training appearances, alongside outer probabilities, medians, thresholds, group metrics and fitting-row hashes. The control's probabilities reproduced the prior study with maximum absolute difference **0**, and every control decision matched under all three regimes. This rules out a changed control procedure masquerading as a preprocessing gain.

## Primary results

Counts combine the five outer folds across 4,800 development records. TP is labelled defaults declined; FP is recorded non-defaults declined. AP and Brier describe predictor probabilities, not the separate binary rule. Higher AP and lower Brier are preferable, but do not replace the operating-point error counts.

| Variant | Defaults detected | False flags | Defaults missed | TP change | FP change | AP | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current EBM control | 822 | 711 | 404 | +0 | +0 | 0.6788 | 0.1300 |
| Add missing-value flags | 822 | 711 | 404 | +0 | +0 | 0.6775 | 0.1303 |
| Native missing-value bins | 822 | 710 | 404 | +0 | -1 | 0.6781 | 0.1302 |
| Native categories | 816 | 709 | 410 | -6 | -2 | 0.6784 | 0.1300 |
| Native categories + missing flags | 817 | 710 | 409 | -5 | -1 | 0.6788 | 0.1301 |
| Ordinal scores + off-scale flags | 822 | 710 | 404 | +0 | -1 | 0.6780 | 0.1301 |

![Paired preprocessing changes](figures/preprocessing_differences.png)

Each fold contains 960 held-out rows. The following are means and sample SDs over those folds; they are descriptive spreads, not confidence intervals. Pooled AP above and mean fold AP below are different summaries.

| Variant | TP fold mean ± SD | FP fold mean ± SD | AP fold mean ± SD |
| --- | --- | --- | --- |
| Current EBM control | 164.4 ± 3.65 | 142.2 ± 4.09 | 0.6820 ± 0.0223 |
| Add missing-value flags | 164.4 ± 3.65 | 142.2 ± 4.09 | 0.6805 ± 0.0210 |
| Native missing-value bins | 164.4 ± 3.65 | 142.0 ± 3.81 | 0.6812 ± 0.0221 |
| Native categories | 163.2 ± 4.02 | 141.8 ± 4.32 | 0.6825 ± 0.0221 |
| Native categories + missing flags | 163.4 ± 3.78 | 142.0 ± 4.53 | 0.6823 ± 0.0209 |
| Ordinal scores + off-scale flags | 164.4 ± 3.21 | 142.0 ± 4.06 | 0.6811 ± 0.0244 |

The full [summary CSV](../../experiments/ebm_preprocessing/results/summary.csv) also contains paired fold differences in TP, FP, recall, FPR, AP and Brier. Overlapping fitting partitions, repeated reuse of development data and examination of several variants limit any claim of a reliably better model.

## Stricter secondary allowance

| Variant | Defaults detected | False flags | AP |
| --- | --- | --- | --- |
| Current EBM control | 804 | 691 | 0.6788 |
| Add missing-value flags | 804 | 691 | 0.6775 |
| Native missing-value bins | 804 | 692 | 0.6781 |
| Native categories | 807 | 694 | 0.6784 |
| Native categories + missing flags | 805 | 694 | 0.6788 |
| Ordinal scores + off-scale flags | 804 | 697 | 0.6780 |

The same fitted outer models supply the primary and secondary results. Changing the threshold allowance changes the trade-off, not the fitted representation. A variant that looks favourable at one allowance may lose detections or add false flags at another. The 5% model-only scenario is retained in the CSV; it must not be described as a 5% overall combined-policy FPR.

## Which individual decisions change?

Net totals can conceal errors moving between applicants. The primary paired decisions show:

| Variant | Old FP removed | New FP introduced | Extra defaults detected | Old detections lost | Decisions changed |
| --- | --- | --- | --- | --- | --- |
| Add missing-value flags | 0 | 0 | 0 | 0 | 0 |
| Native missing-value bins | 1 | 0 | 0 | 0 | 1 |
| Native categories | 6 | 4 | 0 | 6 | 16 |
| Native categories + missing flags | 5 | 4 | 1 | 6 | 16 |
| Ordinal scores + off-scale flags | 4 | 3 | 2 | 2 | 11 |

Removing a false flag necessarily changes a decision for that record. A net increase in detections does not establish that no previously detected default is now missed. Any future replacement needs this distinction in the justification.

## Group consequences

Selected primary rates follow. Female/Male FPR denominators are 1,700/1,874 non-defaults; Renting/Mortgage FPR denominators are 1,443/1,230. Renting/Mortgage FNR denominators are 826/182 defaults. The [complete group CSV](../../experiments/ebm_preprocessing/results/group_metrics.csv) gives every group size, default/decline rates, FP/FN counts and denominators for all five audit attributes, Wilson FPR intervals and warnings below 50 per class.

| Variant | Female FPR | Male FPR | Renting FPR | Mortgage FPR | Renting FNR | Mortgage FNR |
| --- | --- | --- | --- | --- | --- | --- |
| Current EBM control | 21.82% | 18.14% | 39.09% | 6.02% | 15.01% | 70.88% |
| Add missing-value flags | 21.82% | 18.14% | 39.09% | 6.02% | 15.01% | 70.88% |
| Native missing-value bins | 21.76% | 18.14% | 39.09% | 6.02% | 15.01% | 70.88% |
| Native categories | 21.82% | 18.04% | 39.02% | 6.02% | 15.13% | 71.98% |
| Native categories + missing flags | 21.82% | 18.09% | 39.09% | 6.02% | 15.01% | 71.98% |
| Ordinal scores + off-scale flags | 21.76% | 18.14% | 39.15% | 5.85% | 15.01% | 70.88% |

Overall improvement does not establish improvement for every group. The repayment rule itself already produces large housing differences. Excluding protected inputs does not remove proxies. Small-group results and fixed-prediction intervals omit fitting and selection uncertainty; multiple group comparisons are exploratory. This experiment adds no new intersectional results and does not establish legal compliance.

## Repayment and boundary checks

All six variants were applied to the same 21 fictional stress records in each outer fold under all three regimes: £13,000 income/£1 million loans at six terms, exact equality, a £1 income change across equality, exhausted income and loan-size sweeps. The **1,890 procedure/regime/case results** contain no approval that bypasses a failed unchanged repayment rule. These have no outcome labels, so they are behaviour checks rather than accuracy measurements.

The lower bound remains expenses plus principal/term against gross monthly income. Passing it does not account fully for tax, interest, fees or verified existing commitments. Fitting a more flexible representation cannot create the missing affordability information or validate predictions far outside the observed loan range.

## Existing evidence and practical conclusion

Earlier log-savings, missing-flag and ordinal studies 09/13 were logistic-only. They showed small, inconsistent changes across allowances. Class weighting at a fixed 0.5 cut-off increased false flags substantially; it did not improve the matched-budget logistic result. The recent extra-cashflow/regularisation EBM comparisons also did not improve the primary operating point. Those histories are evidence against presenting a generic preprocessing technique as a guaranteed fix.

The following changes reduced primary false flags while retaining at least the baseline detection count on this development run: Native missing-value bins (822 detected defaults / 710 false flags); Ordinal scores + off-scale flags (822 detected defaults / 710 false flags).

However, those two one-record primary gains reverse at the stricter allowance, and every alternative has slightly lower pooled AP than the control. The evidence supports retaining the current preprocessing. Equal net detections for ordinal scores also hide two newly missed defaults offset by two newly detected defaults; native missing bins changed only one primary non-default decision in this run.

The current frozen EBM's separate post-run cut-off exploration removed only one false flag while retaining 810 detections on reused development scores; larger reductions lost detections. That exploratory result remains in [study 23](../23_model_followup/model_followup.md) and was not deployed.

Keep the live pipeline and explanations consistent while reviewing this evidence. If an alternative is later chosen, it requires a matching fitted artifact, cut-off, SHAP/LIME references, reason grouping, fairness checks and validation plan that acknowledges the original reserved sample has already been used. No result here is a new independent final evaluation. Further reduction of the rule-imposed declines requires a justified policy/data decision, not a preprocessing adjustment presented as an accuracy improvement.

## Reproduction and verification

[Experiment README](../../experiments/ebm_preprocessing/README.md) · [Training receipt](../../experiments/ebm_preprocessing/results/run_started.json) · [Metadata](../../experiments/ebm_preprocessing/results/metadata.json) · [Verification](../../experiments/ebm_preprocessing/results/verification.json) · [Focused software checks](../../experiments/ebm_preprocessing/results/software-tests.txt).

The 39 focused software tests cover the 27 existing preprocessing tests and 12 new representation/isolation tests. They do not measure predictive accuracy. Reconstructing saved results and checking software are separate from evaluating predictions on genuinely new applicants.
