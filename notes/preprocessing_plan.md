# Preprocessing plan

Updated 20 November 2026. This records preprocessing for the 4,800 development rows and the alternatives investigated. The live baseline remains unchanged after the additional savings and missing-value study. The original baseline is in `src/core/preprocessing.py`, `src/model/train_baseline.py` and `reports/01_baseline/baseline_results.md`. The joint ratio comparison is in `src/studies/compare_ratios.py` and `reports/03_income_ratios/ratio_ablation.md`. The local app now reuses the saved fitted transformations.

## Current choices and what I still need to compare

| Feature or issue | Baseline treatment or decision | Evidence | Limitation or check |
| --- | --- | --- | --- |
| Identifier and target | I separate `default_within_24m` as the label and exclude `application_id` from model inputs. I retain IDs only for traceability. | Required by the brief and dictionary. | My tests check that neither is present in the fitted feature names. |
| Nominal categories | I use one-hot encoding with documented reference levels and `handle_unknown="error"`. The pipeline rejects unsupported categories before encoding. | Categories such as region and loan purpose have no natural numeric order. | This revises the initial ignore-unknown proposal. Unsupported categories must raise a clear validation error; they are not silently interpreted as the reference level. |
| Binary Yes/No features | I map Yes to 1 and No to 0. The pipeline rejects other values. | The dictionary identifies binary features. | The pipeline validates allowed values rather than mapping an unknown value to No. |
| `credit_history` | I currently use one-hot encoding. I still need to compare an ordered representation for All paid on time, Existing credits paid, Past delays and Critical account, keeping No credits taken distinct. | The dictionary describes ordering; the EDA shows increasing rates across those repayment-history levels. No credits taken describes absent history. | Numeric ranks impose equal steps in log-odds for logistic regression. I won't derive a universal order from observed default rates or treat absent history as a repayment record. |
| `checking_account_status` | I currently use one-hot encoding. I still need to compare an account-presence indicator plus ordered balance categories among account holders. | The dictionary puts No account outside the balance scale. Its training default rate is 20.6%, compared with 23.2%, 25.0% and 32.4% for the balance groups. | I'll keep absence distinct and justify any ranks from category meaning rather than sorting by target rate. |
| Missing `savings_balance_gbp` | I preserve observed zeros and impute missing balances using the median of account holders in the current training fold. A missingness flag was tested in the 20 November savings comparison; the live baseline retains imputation alone. | There are 211 missing balances, all among account holders; none of the 1,988 non-account holders have missing balances. | A median across all applicants would mix account absence with missing balances. The experiment captured missingness before filling values and fitted account-holder imputation inside each training fold. |
| Missing `years_at_current_address` | Median imputation fitted inside each training fold. A missingness flag was tested alongside the savings flag on 20 November. | 142 development rows are missing. Default rates are 26.1% when missing and 25.5% when observed. | The flags detect one extra default with the same false flags at the primary allowance, but perform worse at the stricter allowance. This does not establish a consistent gain; the live baseline remains unchanged. |
| Structural zeros | I preserve zero job tenure, no-debt balances and no-account savings balances. | All 181 unemployed training applicants have zero tenure; other employment groups have none. The dictionary identifies genuine zero debt and savings. | My checks compare status flags with numeric values. Zero is not an imputation marker. |
| Debt-to-income ratio | `existing_debt_gbp / annual_income_gbp`. | Uses a debt stock and annual gross income in matching GBP units. | This is not monthly debt-service burden. The pipeline rejects invalid income before division. The 2 November comparison removes both ratios together; the individual effect remains untested. |
| Expenses-to-income ratio | `monthly_expenses_gbp / (annual_income_gbp / 12)`. | Monthly expenses must be compared with monthly income. | Income is gross and expenses are self-declared. I describe this as an expenses-to-income ratio, not a verified disposable-income or repayment-affordability assessment. The pipeline rejects invalid income before division. Tested jointly with the debt ratio, not separately. |
| Scaling and skew | StandardScaler for numeric logistic-regression inputs after imputation. I tested replacing the savings term with `log1p` after GBP imputation on 20 November. | Money features have very different units and ranges. Savings has development skew 7.49. | Logistic regression does not require normally distributed inputs. Log savings gives six fewer false flags and one fewer detected default at the primary allowance, but no gain at the stricter allowance. The current saved baseline retains the raw savings term. |
| Protected attributes in prediction | I exclude all five dictionary-marked attributes from model inputs and retain separate audit columns in the held-out prediction file. | `age_years`, `sex`, `marital_status`, `residency_status` and `housing_status` are marked for this assessment. | Exclusion does not remove proxies. I would compare inclusion through an explicit, documented development experiment and justify the final choice. Housing status is treated as protected for this assignment. |
| Fairness audit attribute | I use `sex` for the primary audit and retain the other marked attributes for secondary checks where support permits. | Female: 2,335 training applicants; Male: 2,465. Both groups have substantial representation. | Default rates are descriptive rather than fairness results. I report group denominators, uncertainty and the meaning of errors. |
| Class imbalance | I have kept unweighted logistic regression as the development reference after comparing balanced weighting on the same five folds. | At a common allowance of 246 false flags, unweighted catches 564 defaults and balanced catches 551. The calibration review is in `reports/05_calibration_cutoffs/calibration_and_cutoffs.md`. | Final model and cutoff choices remain open. Accuracy alone is insufficient. SMOTE is not a default requirement. |

## Reproduction and later evaluation

I can reproduce the baseline by running `python -m src.model.train_baseline` from the repository root. The command selects the prediction inputs, constructs the two ratios and fits preprocessing inside each of five fixed, stratified folds. It writes the validation scores and separate audit columns, then refits the logistic pipeline on all training rows for saving.

The 2 November comparison uses `python -m src.studies.compare_ratios` to test the same logistic model without the two ratios. All other input features and settings stay the same. Each variant uses the same five folds, with preprocessing fitted separately inside each fold. It produces separate reports without a full-training refit or replacement of the saved baseline.

Mean average precision is 0.6526 with both ratios and 0.6430 without them; ROC-AUC is 0.8257 and 0.8242. At cutoff 0.5, including the ratios detects six more defaults and makes ten fewer false default flags across the held-out fold predictions. This supports retaining them for further development. It does not separate their individual contributions or establish their value for other models.

The local app uses these saved transformations, including the fitted savings and address medians. It reports when either missing value has been filled. I still need to fix the model and cutoff using development evidence and tutor feedback before the final test evaluation.

## Savings and missing-value comparison

On 20 November, I compared the baseline, log savings, two missing-value flags, and both changes together. C remained 1 and the four variants used the same five outer folds and three inner folds. Each variant's cutoffs were selected on its inner held-out predictions for a 5% discussion allowance and a stricter 2.5% illustration, then applied unchanged to the outer fold. The cutoffs are fold-specific and do not define a new app policy. [Results and limitations](../reports/09_savings_features/savings_feature_comparison.md)

At the primary allowance, the baseline produced 175 false flags and detected 474 defaults. Log savings produced 169 and 473; missingness flags produced 175 and 475; both changes produced 170 and 469. At the stricter allowance, the baseline had no more false flags and detected at least as many defaults as every changed variant. The alternatives also had lower pooled average precision and higher Brier scores. I retained the current model while the final error balance and model choice remain open.

The experiment used development data only, with preprocessing fitted inside every inner and outer training fold. The new flags preserve the difference between missing data and genuine zeros. Prior exploration of the same sample and the multiple comparisons still limit what I can conclude. The saved live model and SHAP reference were not replaced.

## Verified checks and remaining work

- Only training-fold data determines imputation and scaling parameters.
- A genuine structural zero remains zero before any scaling.
- Inputs with missing savings can be processed without treating account absence as missingness.
- Invalid ratio denominators are rejected with a clear validation message.
- Identifier, target and excluded audit columns are absent from model inputs.
- A saved and reloaded pipeline reproduces a prediction.
- Validation scores are recorded for the baseline, model-family comparison, ratio comparison and class weighting. Calibration, candidate cutoffs and the initial fairness audit by sex are recorded separately. Final threshold selection remains open.

The new tests check fold-specific imputation, structural zeros, income ratios, invalid values, excluded columns, save/load behaviour, error meanings and deterministic command outputs. The ratio tests also check identical folds and model settings, exclusion of only the two ratio columns, fold-specific imputation and scaling, refusal of the final test path, metric calculations and reproducible outputs. The existing split tests remain in place.

The app is connected to the saved pipeline. Its numeric and category controls feed the same 20 inputs used by the model. The pipeline rejects non-finite or negative numbers and requires positive income and loan amount. I now restrict loan terms to the dictionary values of 12, 24, 36, 48, 60 and 72 months. The form checks whole-number counts and reports unsupported or inconsistent input records. Missing savings and address tenure are the supported missing-value cases.

## Method references

- [Scikit-learn guidance on pipelines and data leakage](https://scikit-learn.org/stable/common_pitfalls)
- [Fairlearn discussion of fairness metrics and their assumptions](https://fairlearn.org/v0.12/user_guide/assessment/common_fairness_metrics.html)
