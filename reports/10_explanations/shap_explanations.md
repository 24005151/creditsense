# SHAP explanations in the local app

Updated 19 November 2026.

My informal feedback required LIME or SHAP in the live app. I chose SHAP because its LinearExplainer supports the saved logistic regression model. I kept the existing exact coefficient calculation alongside it. Neither explanation changes the fitted model or its predictions.

## Reference and method

The reference contains the means of all 47 transformed columns across the 4,800 development applications. It stores aggregate means and feature names, not individual applicants. The saved reference records the development-file hash, model hash, fitted-pipeline fingerprint and package versions. The SHAP calculation uses saved artifacts without refitting the credit predictor or reading applicant CSVs. The retained offline LIME comparison fits a local explanatory surrogate. The reserved test set was not used for the reference.

I use `shap.LinearExplainer` with an independent masker containing the transformed mean vector. For a linear model, this gives the same reference expectation as the full development background. Each value is the coefficient multiplied by the difference between the application's transformed feature and its reference mean. [Official LinearExplainer documentation](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html)

## Two calculations of the same score

The exact coefficient view adds the intercept and each coefficient × transformed value. SHAP adds a reference log-odds score and each reference-centred SHAP value. The starting points differ; the resulting application score is the same.

| Fictional example | Model intercept | Raw coefficient-term sum | SHAP reference | SHAP sum | Total log-odds | Default risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flagged example | -2.03865910 | +2.38002055 | -1.61899264 | +1.96035409 | +0.34136146 | 58.452120% |
| Lower-score example | -2.03865910 | +1.76779227 | -1.61899264 | +1.34812581 | -0.27086683 | 43.269430% |

These values are in log-odds, not percentage-point changes in probability. The logistic function converts the final sum to the displayed risk. The reference is expected log-odds; converting it to a probability does not generally give the average predicted probability across the development records.

## Reasons in the flagged fictional example

I sum related transformed terms into 19 reason groups, including repayment history and debt or expenses with their income ratios. The live chart shows the ten largest absolute grouped effects. The full table retains all 47 SHAP values. The applicant notice uses the three largest positive groups for the same scored application.

| Positive reason group | Grouped SHAP value (log-odds) |
| --- | ---: |
| Repayment history | +0.71361540 |
| Debt compared with income | +0.34387606 |
| Previous application declined | +0.28734447 |

The SHAP ranking can differ from the older coefficient-term ranking because its reference is different. For example, the current-account contribution is measured against its average encoded value rather than the all-zero category reference. I do not label raw coefficient terms as SHAP values.

## Limitations

The independent-feature assumption does not preserve correlations between income, debt, expenses and their ratios, or the relationships among one-hot categories. The average transformed reference is a mathematical summary, not necessarily a possible individual application. The groups are sums of transformed-feature SHAP values; they are not a separate calculation of Shapley values for the original 20 raw inputs. These attributions describe the model and do not establish causal effects, a guaranteed benefit from changing one field, fairness or regulatory compliance.

SHAP explains the score. The cutoff determines whether it is flagged. I keep the [false-flag policy comparison](../06_false_flags/false_flag_review.md) separate, including the additional missed defaults and group error trade-offs under the higher provisional cutoff.

## Reproduce

```bash
python -m src.explain.explain_shap
python -m src.explain.review_shap
```

The first command rebuilds the reference from the saved model and development split without refitting. The second reads only saved artifacts and fictional inputs, and writes this report, all example SHAP values, grouped values and a summary JSON. The model/reference hashes are recorded in `models/logistic_baseline_shap_reference.json`.
