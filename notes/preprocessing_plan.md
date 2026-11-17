# Preprocessing plan

Updated 16 November 2026. This records preprocessing for the 4,800 training rows and the alternatives still to compare. The original baseline is in `src/preprocessing.py`, `src/train_baseline.py` and `reports/baseline_results.md`. The joint ratio comparison is in `src/compare_ratios.py` and `reports/ratio_ablation.md`. The local app now reuses the saved fitted transformations.

## Current choices and what I still need to compare

| Feature or issue | Baseline treatment or decision | Evidence | Limitation or check |
| --- | --- | --- | --- |
| Identifier and target | I separate `default_within_24m` as the label and exclude `application_id` from model inputs. I retain IDs only for traceability. | Required by the brief and dictionary. | My tests check that neither is present in the fitted feature names. |
| Nominal categories | I use one-hot encoding with documented reference levels and `handle_unknown="error"`. The pipeline rejects unsupported categories before encoding. | Categories such as region and loan purpose have no natural numeric order. | This revises the initial ignore-unknown proposal. Unsupported categories must raise a clear validation error; they are not silently interpreted as the reference level. |
| Binary Yes/No features | I map Yes to 1 and No to 0. The pipeline rejects other values. | The dictionary identifies binary features. | The pipeline validates allowed values rather than mapping an unknown value to No. |
| `credit_history` | I currently use one-hot encoding. I still need to compare an ordered representation for All paid on time, Existing credits paid, Past delays and Critical account, keeping No credits taken distinct. | The dictionary describes ordering; the EDA shows increasing rates across those repayment-history levels. No credits taken describes absent history. | Numeric ranks impose equal steps in log-odds for logistic regression. I won't derive a universal order from observed default rates or treat absent history as a repayment record. |
| `checking_account_status` | I currently use one-hot encoding. I still need to compare an account-presence indicator plus ordered balance categories among account holders. | The dictionary puts No account outside the balance scale. Its training default rate is 20.6%, compared with 23.2%, 25.0% and 32.4% for the balance groups. | I'll keep absence distinct and justify any ranks from category meaning rather than sorting by target rate. |
| Missing `savings_balance_gbp` | I preserve observed zeros and impute missing balances using the median of account holders in the current training fold. A missingness indicator remains untested. | There are 211 missing balances, all among account holders; none of the 1,988 non-account holders have missing balances. | A median across all applicants would mix account absence with missing balances. Account-holder imputation must be fitted inside each training fold. |
| Missing `years_at_current_address` | Median imputation fitted inside each training fold. A missingness indicator remains untested. | 142 training rows are missing. Default rates are 26.1% when missing and 25.5% when observed. | The similar rates don't rule out missingness being useful to a model. |
| Structural zeros | I preserve zero job tenure, no-debt balances and no-account savings balances. | All 181 unemployed training applicants have zero tenure; other employment groups have none. The dictionary identifies genuine zero debt and savings. | My checks compare status flags with numeric values. Zero is not an imputation marker. |
| Debt-to-income ratio | `existing_debt_gbp / annual_income_gbp`. | Uses a debt stock and annual gross income in matching GBP units. | This is not monthly debt-service burden. The pipeline rejects invalid income before division. The 2 November comparison removes both ratios together; the individual effect remains untested. |
| Expenses-to-income ratio | `monthly_expenses_gbp / (annual_income_gbp / 12)`. | Monthly expenses must be compared with monthly income. | Income is gross and expenses are self-declared. I describe this as an expenses-to-income ratio, not a verified disposable-income or repayment-affordability assessment. The pipeline rejects invalid income before division. Tested jointly with the debt ratio, not separately. |
| Scaling and skew | StandardScaler for numeric logistic-regression inputs after imputation. A savings `log1p` transform remains untested. | Money features have very different units and ranges. Savings has training skew 7.49. | Logistic regression does not require normally distributed inputs. Scaling does not remove skew; transformations must be reflected in explanations. |
| Protected attributes in prediction | I exclude all five dictionary-marked attributes from model inputs and retain separate audit columns in the held-out prediction file. | `age_years`, `sex`, `marital_status`, `residency_status` and `housing_status` are marked for this assessment. | Exclusion does not remove proxies. I would compare inclusion through an explicit, documented development experiment and justify the final choice. Housing status is treated as protected for this assignment. |
| Fairness audit attribute | I use `sex` for the primary audit and retain the other marked attributes for secondary checks where support permits. | Female: 2,335 training applicants; Male: 2,465. Both groups have substantial representation. | Default rates are descriptive rather than fairness results. I report group denominators, uncertainty and the meaning of errors. |
| Class imbalance | I have kept unweighted logistic regression as the development reference after comparing balanced weighting on the same five folds. | At a common allowance of 246 false flags, unweighted catches 564 defaults and balanced catches 551. The calibration review is in `reports/calibration_and_cutoffs.md`. | Final model and cutoff choices remain open. Accuracy alone is insufficient. SMOTE is not a default requirement. |

## Reproduction and later evaluation

I can reproduce the baseline by running `python -m src.train_baseline` from the repository root. The command selects the prediction inputs, constructs the two ratios and fits preprocessing inside each of five fixed, stratified folds. It writes the validation scores and separate audit columns, then refits the logistic pipeline on all training rows for saving.

The 2 November comparison uses `python -m src.compare_ratios` to test the same logistic model without the two ratios. All other input features and settings stay the same. Each variant uses the same five folds, with preprocessing fitted separately inside each fold. It produces separate reports without a full-training refit or replacement of the saved baseline.

Mean average precision is 0.6526 with both ratios and 0.6430 without them; ROC-AUC is 0.8257 and 0.8242. At cutoff 0.5, including the ratios detects six more defaults and makes ten fewer false default flags across the held-out fold predictions. This supports retaining them for further development. It does not separate their individual contributions or establish their value for other models.

The local app uses these saved transformations, including the fitted savings and address medians. It reports when either missing value has been filled. I still need to fix the model and cutoff using development evidence and tutor feedback before the final test evaluation.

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
