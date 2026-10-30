# Preprocessing plan

Updated 30 October 2026. This is how I'm processing the 4,800 training rows for the first baseline. The code is in `src/preprocessing.py` and `src/train_baseline.py`, and the results are in `reports/baseline_results.md`. The table also records what I still need to compare.

## Current choices and what I still need to compare

| Feature or issue | Baseline treatment or decision | Evidence | Limitation or check |
| --- | --- | --- | --- |
| Identifier and target | Separate `default_within_24m` as the label and exclude `application_id` from model inputs. Keep IDs only for traceability. | Required by the brief and dictionary. | Assert that neither is present in the fitted feature names. |
| Nominal categories | One-hot encode using documented reference levels and `handle_unknown="error"`. Reject unsupported categories before encoding. | Categories such as region and loan purpose have no natural numeric order. | This revises the initial ignore-unknown proposal. Unsupported categories must raise a clear validation error; they are not silently interpreted as the reference level. |
| Binary Yes/No features | Map Yes to 1 and No to 0. Other values are rejected. | The dictionary identifies binary features. | Validate allowed values; do not map an unknown value to No. |
| `credit_history` | One-hot encoding. Compare an ordered representation for All paid on time, Existing credits paid, Past delays and Critical account, keeping No credits taken distinct. | The dictionary describes ordering; the EDA shows increasing rates across those repayment-history levels. No credits taken describes absent history. | Numeric ranks impose equal steps in log-odds for logistic regression. Do not derive a universal order from observed default rates or treat absent history as a repayment record. |
| `checking_account_status` | One-hot encoding. Compare an account-presence indicator plus ordered balance categories among account holders. | The dictionary puts No account outside the balance scale. Its training default rate is 20.6%, compared with 23.2%, 25.0% and 32.4% for the balance groups. | Keep absence distinct; justify any ranks from category meaning rather than sorting by target rate. |
| Missing `savings_balance_gbp` | Preserve observed zeros and impute missing balances using the median of account holders in the current training fold. A missingness indicator remains untested. | There are 211 missing balances, all among account holders; none of the 1,988 non-account holders have missing balances. | A median across all applicants would mix account absence with missing balances. Account-holder imputation must be fitted inside each training fold. |
| Missing `years_at_current_address` | Median imputation fitted inside each training fold. A missingness indicator remains untested. | 142 training rows are missing. Default rates are 26.1% when missing and 25.5% when observed. | The similar rates don't rule out missingness being useful to a model. |
| Structural zeros | Preserve zero job tenure, no-debt balances and no-account savings balances. | All 181 unemployed training applicants have zero tenure; other employment groups have none. The dictionary identifies genuine zero debt and savings. | Check consistency between status flags and numeric values; zero is not an imputation marker. |
| Debt-to-income ratio | `existing_debt_gbp / annual_income_gbp`. | Uses a debt stock and annual gross income in matching GBP units. | This is not monthly debt-service burden. Reject invalid income before division; compare a version without this ratio. |
| Expenses-to-income ratio | `monthly_expenses_gbp / (annual_income_gbp / 12)`. | Monthly expenses must be compared with monthly income. | Income is gross and expenses are self-declared. Do not call this a verified disposable-income or repayment-affordability assessment. Reject invalid income before division. |
| Scaling and skew | StandardScaler for numeric logistic-regression inputs after imputation. A savings `log1p` transform remains untested. | Money features have very different units and ranges. Savings has training skew 7.49. | Logistic regression does not require normally distributed inputs. Scaling does not remove skew; transformations must be reflected in explanations. |
| Protected attributes in prediction | Exclude all five dictionary-marked attributes from model inputs, while retaining separate audit columns in the held-out prediction file. | `age_years`, `sex`, `marital_status`, `residency_status` and `housing_status` are marked for this assessment. | Exclusion does not remove proxies. Compare inclusion only as an explicit, documented development experiment and justify the final choice. Housing status is treated as protected for this assignment. |
| Fairness audit attribute | Use `sex` for the primary audit. Retain the other marked attributes for secondary checks where support permits. | Female: 2,335 training applicants; Male: 2,465. Both groups have substantial representation. | Default rates are descriptive rather than fairness results. Report group denominators, uncertainty and the meaning of errors. |
| Class imbalance | Unweighted logistic regression and a dummy classifier. Class weighting remains a later comparison using the same validation folds. | About 25.5% of the training applicants default. | Accuracy alone is insufficient. Class weighting may change probability calibration. SMOTE is not a default requirement. |

## Reproduction and later evaluation

Run `python -m src.train_baseline` from the repository root. The command selects the prediction inputs, constructs the two ratios and fits preprocessing inside each of five fixed, stratified folds. It writes the validation scores and separate audit columns, then refits the logistic pipeline on all training rows for saving.

The app will need to use these saved transformations. I'll compare models and choose the threshold using development data, then freeze those choices before the final test evaluation.

## Verified checks and remaining work

- Only training-fold data determines imputation and scaling parameters.
- A genuine structural zero remains zero before any scaling.
- Inputs with missing savings can be processed without treating account absence as missingness.
- Invalid ratio denominators are rejected with a clear validation message.
- Identifier, target and excluded audit columns are absent from model inputs.
- A saved and reloaded pipeline reproduces a prediction.
- Validation scores are recorded for the first baseline. Fairness and threshold selection remain unassessed.

The new tests check fold-specific imputation, structural zeros, income ratios, invalid values, excluded columns, save/load behaviour, error meanings and deterministic command outputs. The existing split tests remain in place.

I still need to connect the app to the saved pipeline. The current checks reject non-finite or negative numbers and require positive income, loan amount and loan term. I'll also need suitable input controls and a clear response when an applicant record isn't supported.

## Method references

- [Scikit-learn guidance on pipelines and data leakage](https://scikit-learn.org/stable/common_pitfalls)
- [Fairlearn discussion of fairness metrics and their assumptions](https://fairlearn.org/v0.12/user_guide/assessment/common_fairness_metrics.html)
