# Worked applicant explanation

For this worked example, I used a fictional application requesting £13,000 over 48 months. The applicant has £36,000 annual income, £2,000 monthly expenses, £19,000 existing debt and three late payments recorded in the last 24 months. Their credit history records past delays and their current account is overdrawn. The reproduction code lists all 20 inputs.

The saved unweighted logistic model estimates a **58.45% probability of default within 24 months** for this example. The original worked notice below uses the 50% reference cutoff. The application is also flagged under the provisional 55.75% candidate added on 19 November. Both notices illustrate a prototype policy that maps a default flag to a decline.

## Live app update on 19 November

I added a separate SHAP explanation and now select the live notice reasons from its largest positive groups. For this example, the SHAP reference is −1.61899264 log-odds and its values sum to +1.96035409, giving the same +0.34136146 application score and 58.45% risk. The three largest positive groups are repayment history (+0.71361540), debt compared with income (+0.34387606), and previous application declined (+0.28734447). The full saved values and interpretation limits are in the [SHAP explanation report](shap_explanations.md).

These reference-centred values differ from the raw coefficient terms in the original calculation below. The model and its predicted probability are unchanged. The app retains both explanations and offers the 50% reference alongside its provisional 55.75% default. The [false-flag review](../06_false_flags/false_flag_review.md) records why the higher cutoff is being considered and how many additional defaults it misses.

## Technical explanation

The preprocessing pipeline converts the 20 inputs into 47 model features. The debt-to-annual-income ratio is £19,000 ÷ £36,000 = 0.527778. The expenses-to-monthly-income ratio is £2,000 ÷ (£36,000 ÷ 12) = 0.666667. The fitted scaler centres and scales each numeric value, including these ratios. For example, the model scales the late-payment count to approximately (3 − 1.461042) ÷ 1.328275 = 1.158614.

Each feature adds its transformed value multiplied by its coefficient to the log-odds score. The intercept is the score at zero for all transformed inputs, which corresponds to the fitted means for numeric inputs, No for binary inputs and the dropped reference levels for categorical inputs.

| Largest positive terms | Transformed value | Coefficient | Contribution to log-odds |
| --- | ---: | ---: | ---: |
| Credit history is Past delays, relative to All paid on time | 1.000000 | 0.569413 | +0.569413 |
| Current account is Overdrawn, relative to No account | 1.000000 | 0.508725 | +0.508725 |
| Three late payments within 24 months | 1.158614 | 0.296754 | +0.343824 |
| Debt-to-annual-income ratio of 0.527778 | 0.766406 | 0.440013 | +0.337229 |
| Sum of the other 43 feature contributions | | | +0.620830 |
| Intercept | | | −2.038659 |
| **Total log-odds** | | | **0.341361** |

Rounded table entries can differ slightly from the total calculated with full precision. Applying the logistic function gives 1 ÷ (1 + exp(−0.341361)) ≈ 0.584521. The full calculation agrees with the saved model's decision score and probability within 10⁻¹².

These terms describe how the fitted model adds up its score for this record. The credit-history category and late-payment count can reflect related information. Changing income or debt can also change several transformed inputs at once, so the effect of an edit to the application would need to be calculated by scoring the edited record.

## Original draft applicant notice at 50%

I used the provisional 50% cutoff for this draft notice.

> The estimated risk of default within two years is above the prototype cutoff, so we would decline this application. These factors raised the estimate the most.
>
> - Your credit history records past repayment delays. Your application also lists three late payments in the last two years.
> - Your current account is overdrawn.
> - Your existing debt of £19,000 is about 53% of your annual income of £36,000.

| Reason in the notice | Model terms | Contribution to log-odds |
| --- | --- | ---: |
| Repayment history | Past delays (+0.569413) and three late payments (+0.343824) | +0.913237 |
| Overdrawn current account | Overdrawn category | +0.508725 |
| Debt compared with annual income | Debt-to-annual-income ratio | +0.337229 |

I grouped the two related repayment-history inputs into one reason because their underlying events may overlap. The combined contribution is the sum of those two terms for this application.

**Update on 16 November 2026:** the debt reason in this written example uses the ratio-only contribution of +0.337229. In the current app, I group raw existing debt with the debt-to-income ratio, giving a combined contribution of about +0.343876 for the same fictional application. This changes the grouping used to explain the score, not the model’s 58.45% estimate. The current grouping is implemented in [src/model/predict_applicant.py](../../src/model/predict_applicant.py).

## Reproduce the calculation

I can reproduce the calculation from the project root with the project virtual environment active. The example uses the repository's saved `models/logistic_baseline.joblib` artifact with SHA-256 `6c6dfd6ff19a7133910edca42ae95a8961c2c10d6ee7ae8850b397fe81bd6f38`.

```bash
python -B - <<'PY'
from math import exp, isclose

import joblib
import pandas as pd

from src.core.preprocessing import INPUT_COLUMNS

applicant = pd.DataFrame([{
    "num_dependents": 1,
    "months_in_current_job": 14,
    "annual_income_gbp": 36000,
    "monthly_expenses_gbp": 2000,
    "years_at_current_address": 3,
    "existing_debt_gbp": 19000,
    "num_existing_credit_lines": 3,
    "num_late_payments_24m": 3,
    "savings_balance_gbp": 600,
    "loan_amount_gbp": 13000,
    "loan_term_months": 48,
    "has_savings_account": "Yes",
    "has_guarantor": "No",
    "previous_application_declined": "Yes",
    "region": "London",
    "employment_status": "Fixed-term",
    "credit_history": "Past delays",
    "checking_account_status": "Overdrawn",
    "loan_purpose": "Debt consolidation",
    "application_channel": "Online",
}], columns=INPUT_COLUMNS)

pipeline = joblib.load("models/logistic_baseline.joblib")
preprocessor = pipeline.named_steps["preprocessing"]
model = pipeline.named_steps["model"]
assert model.classes_.tolist() == [0, 1]
transformed = preprocessor.transform(applicant)[0]
terms = pd.DataFrame({
    "feature": preprocessor.get_feature_names_out(),
    "value": transformed,
    "coefficient": model.coef_[0],
})
terms["contribution"] = terms["value"] * terms["coefficient"]
largest = terms.nlargest(4, "contribution")
other = terms.loc[~terms.index.isin(largest.index), "contribution"].sum()
intercept = model.intercept_[0]
score = intercept + terms["contribution"].sum()
probability = 1 / (1 + exp(-score))
assert isclose(score, pipeline.decision_function(applicant)[0], rel_tol=0, abs_tol=1e-12)
assert isclose(probability, pipeline.predict_proba(applicant)[0, 1], rel_tol=0, abs_tol=1e-12)

print(largest.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
print(f"Other contributions {other:+.6f}")
print(f"Intercept {intercept:+.6f}")
print(f"Log-odds {score:.6f}")
print(f"Default probability {probability:.6f}")
print(f"Default flag at 0.5 {probability >= 0.5}")
PY
```
