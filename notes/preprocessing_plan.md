# Preprocessing plan

Updated 28 October 2026. This is a working specification for the first logistic regression pipeline. The EDA findings come from the 4,800 training rows. Treatments marked proposed have not been implemented or compared; they are not model results.

## Decisions and proposals

| Feature or issue | Proposed treatment or decision | Evidence | Limitation or check |
| --- | --- | --- | --- |
| Identifier and target | Decided: separate `default_within_24m` as the label and exclude `application_id` from model inputs. Keep IDs only for traceability. | Required by the brief and dictionary. | Assert that neither is present in the fitted feature names. |
| Nominal categories | Proposed: one-hot encode with a defined reference category and `handle_unknown="ignore"`. | Categories such as region and loan purpose have no natural numeric order. | An unseen category becomes an all-zero encoding, which can resemble the reference level. The app must flag unsupported categories rather than silently give them a confident interpretation. |
| Binary Yes/No features | Proposed: map Yes to 1 and No to 0, preserving the meaning in explanations. | The dictionary identifies binary features. | Validate allowed values; do not map an unknown value to No. |
| `credit_history` | Proposed baseline: one-hot encoding. Compare an ordered representation for All paid on time, Existing credits paid, Past delays and Critical account, keeping No credits taken distinct. | The dictionary describes ordering; the EDA shows increasing rates across those repayment-history levels. No credits taken describes absent history. | Numeric ranks impose equal steps in log-odds for logistic regression. Do not derive a universal order from observed default rates or treat absent history as a repayment record. |
| `checking_account_status` | Proposed baseline: one-hot encoding. Compare an account-presence indicator plus ordered balance categories among account holders. | The dictionary puts No account outside the balance scale. Its training default rate is 20.6%, compared with 23.2%, 25.0% and 32.4% for the balance groups. | Keep absence distinct; justify any ranks from category meaning rather than sorting by target rate. |
| Missing `savings_balance_gbp` | Proposed: preserve observed zeros and impute missing balances using the median of account holders in the current training fold. Compare a missingness indicator. | There are 211 missing balances, all among account holders; none of the 1,988 non-account holders have missing balances. | A median across all applicants would mix account absence with missing balances. Account-holder imputation must be fitted inside each training fold. |
| Missing `years_at_current_address` | Proposed: median imputation fitted inside each training fold. Compare including a missingness indicator. | 142 training rows are missing. Default rates are 26.1% when missing and 25.5% when observed. | Similar univariate rates do not prove that missingness has no predictive role. |
| Structural zeros | Decided: preserve zero job tenure, no-debt balances and no-account savings balances. | All 181 unemployed training applicants have zero tenure; other employment groups have none. The dictionary identifies genuine zero debt and savings. | Check consistency between status flags and numeric values; zero is not an imputation marker. |
| Debt-to-income ratio | Proposed: `existing_debt_gbp / annual_income_gbp`. | Uses a debt stock and annual gross income in matching GBP units. | This is not monthly debt-service burden. Reject invalid income before division; compare a small feature ablation. |
| Expenses-to-income ratio | Proposed: `monthly_expenses_gbp / (annual_income_gbp / 12)`. | Monthly expenses must be compared with monthly income. | Income is gross and expenses are self-declared. Do not call this a verified disposable-income or repayment-affordability assessment. Reject invalid income before division. |
| Scaling and skew | Proposed: StandardScaler for numeric logistic-regression inputs after imputation. Compare a savings `log1p` transform only if validation supports it. | Money features have very different units and ranges. Savings has training skew 7.49. | Logistic regression does not require normally distributed inputs. Scaling does not remove skew; transformations must be reflected in explanations. |
| Protected attributes in prediction | Proposed baseline: exclude all five dictionary-marked attributes from model inputs, while retaining separate audit columns. | `age_years`, `sex`, `marital_status`, `residency_status` and `housing_status` are marked for this assessment. | Exclusion does not remove proxies. Compare inclusion only as an explicit, documented development experiment and justify the final choice. Housing status is treated as protected for this assignment. |
| Fairness audit attribute | Decided: use `sex` for the primary audit. Retain the other marked attributes for secondary checks where support permits. | Female: 2,335 training applicants; Male: 2,465. Both groups have substantial representation. | Default rates are descriptive rather than fairness results. Report group denominators, uncertainty and the meaning of errors. |
| Class imbalance | Proposed: start with unweighted logistic regression and a dummy classifier. Compare class weighting using the same validation folds. | About 25.5% of the training applicants default. | Accuracy alone is insufficient. Class weighting may change probability calibration. SMOTE is not a default requirement. |

## Pipeline and evaluation

1. Separate IDs, the target and protected audit columns before creating model inputs.
2. Build deterministic ratio features with explicit checks for invalid values.
3. Put every learned imputer, encoder and scaler inside a ColumnTransformer and Pipeline. Any account-holder imputer must follow the same fit/transform separation.
4. Use fixed, shuffled, stratified cross-validation folds within the training split. Compare the dummy and logistic regression baselines using the same folds.
5. Record ROC-AUC, average precision, default recall, precision, false-positive rate and calibration. State that average precision is the chosen precision-recall summary rather than silently equating it with trapezoidal PR-AUC.
6. Choose model settings and the decision threshold with training/validation evidence. Record the trade-off between missed defaults and unnecessary declines. Freeze those choices before evaluating the untouched test split.
7. Save preprocessing and the model together so the app uses exactly the fitted transformations. Preserve transformed feature names for faithful individual explanations.

## Completion checks for implementation

- Only training-fold data determines imputation and scaling parameters.
- A genuine structural zero remains zero before any scaling.
- Inputs with missing savings can be processed without treating account absence as missingness.
- Invalid ratio denominators are rejected with a clear validation message.
- Identifier, target and excluded audit columns are absent from model inputs.
- A saved and reloaded pipeline reproduces a prediction.
- No model scores, fairness findings or threshold choice are claimed until the corresponding experiment has run.

## Method references

- [Scikit-learn guidance on pipelines and data leakage](https://scikit-learn.org/stable/common_pitfalls)
- [Fairlearn discussion of fairness metrics and their assumptions](https://fairlearn.org/v0.12/user_guide/assessment/common_fairness_metrics.html)
