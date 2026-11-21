# Deployment log

Updated 20 November 2026. These are the three deployment attempts and the local route agreed with Dr Kovvuri. Some attempt dates weren't recorded here.

| Attempt | Recorded period | Outcome | Action taken |
| --- | --- | --- | --- |
| Standard Hugging Face Gradio SDK | 11 October setup | The SDK appeared to require payment on my account. I reported it to Dr Kovvuri. | Tried Gradio-Lite on his suggestion. |
| Static Space with Gradio-Lite | 11 to 20 October setup | The app didn't load successfully. I also recorded browser-package limitations in the decision log. | Tried ZeroGPU on his suggestion. |
| Gradio Space on ZeroGPU | Following the 20 October route change; exact attempt date not recorded | ZeroGPU also required PRO during setup. | Moved to the agreed local route. |

## Agreed route

Dr Kovvuri confirmed that I can run locally because of the Hugging Face issues and that this is marked the same as a hosted Space. I'm using local Gradio from here. I need to keep his original confirmation with the assessment evidence.

I use the project Python 3.12 `.venv` and the installed requirements to launch `python app.py`. I then open the local address printed by Gradio. The README gives the setup steps.

## Local applicant flow on 16 November

The app now accepts a complete applicant record and scores it with the saved logistic pipeline. It shows the probability of default within 24 months, a provisional flag, the technical feature contributions and a draft applicant notice. The example applications are fictional. The model and 50% cutoff remain provisional pending tutor feedback on 18 November.

Missing savings for account holders and missing address tenure use the medians already learned by the saved pipeline. The result states when an imputed value was used. Invalid or inconsistent records produce a validation message. Scoring does not retrain the model, read the data splits or write entered applicant records to project files.

## Earlier app checks on 16 November

The local app was launched from the project environment and checked in Safari. The worked fictional application displayed 58.45%, and reducing its debt to £5,000 displayed 43.27%. Each result had the matching flag and applicant message. The technical view reproduced the score from the 47 contributions and intercept.

Editing an input cleared the earlier result. Zero income produced a visible validation message, and loading the worked example restored a valid result. Leaving savings and address tenure blank displayed the fitted replacement values of £2,670 and 3.7 years. Screenshots of these checks are kept with the project evidence.

All 85 tests passed using `python -B -m pytest -q -p no:cacheprovider`. The added checks cover exact score reconstruction, grouped reasons, substituted values, structural zeros, invalid inputs and clearing stale results. Calculation, input clearing and example loading share one queue.

## Later update on 16 November

I added the supported loan-term dropdown and matching pipeline checks. I also prepared the development failure example in `reports/11_failure_case/failure_case.md`. Its held-out score of 50.008478% falsely flags APP-004069 at the provisional 50% cutoff. The saved app model gives 51.017036%, but its fit includes that record, so I keep that illustration separate from the held-out error evidence.

The complete test suite now passes all 100 checks. The earlier 85-test result above records the app check before these additions. The new screenshots show the six loan terms, the 100-test result and the failure report.

## Initial SHAP addition and cutoff candidate on 19 November

My informal feedback required SHAP or LIME in the live app. I added SHAP to the saved logistic model alongside the exact coefficient calculation. LinearExplainer uses the means of the 47 transformed columns across the 4,800 development records as its reference. The saved reference is checked against the model; ordinary scoring does not read training or test CSVs or fit a model.

The SHAP baseline and values add to the model's log-odds score. They are separate from the existing intercept and coefficient terms and are not percentage-point changes in risk. I combine related transformed terms into 19 reason groups for readability, while keeping the independent-feature assumption and the limits from correlated inputs and derived ratios explicit.

I also added approximately 55.75% as a provisional lower-false-flag default, with the original 50% reference selectable. On saved development predictions, false flags fall from 246 to 178 but detected defaults fall from 564 to 476; missed defaults rise from 662 to 750. The Female minus Male FPR gap rises from 3.59 to 3.85 percentage points. This is a policy comparison rather than a change in the fitted model. The 5% overall false-flag allowance is a candidate I will discuss, not a tutor-approved target.

APP-004069 is below the new candidate cutoff. I retain the 50% reference when demonstrating its documented false flag. The new views still need to be distinguished from the earlier dated screenshots above. Formal feedback has moved to Monday 23 November, when I will discuss the explanation, cutoff trade-off and review route.

## LIME comparison added on 19 November

I added LIME alongside SHAP for the same application and saved logistic model. LIME fits a separate local linear surrogate to the model's class-1 probabilities on 5,000 synthetic transformed-feature perturbations. I use seed 42 for the live view and compare seeds 42 to 46 in the saved report. Its reference stores aggregate statistics from all 4,800 development records, tied to the saved model. Live scoring does not read either data split or refit the credit predictor or its preprocessing; it does fit LIME's explanatory surrogate.

The app separates the actual risk from LIME's local estimate and shows their difference. LIME's weighted neighbourhood fit score is calculated on the same synthetic points used to fit its surrogate. SHAP values remain in log-odds, while LIME contributions use probability units. I compare reason groups and directions while keeping those units distinct. Independent perturbations can break one-hot and derived-ratio relationships, so they are not valid new applicant records or causal changes. The applicant notice remains based on SHAP.

The explanation comparison records approximation error, reason agreement and sensitivity to the five selected seeds. These are checks on the chosen examples, rather than a claim that every applicant will receive a stable explanation. Adding LIME does not change the predictor, cutoff or false-flag counts. [Comparison report](../reports/10_explanations/explanation_comparison.md)

## SHAP selected for the app on 20 November

I selected SHAP for live explanations after reviewing the comparison with LIME. SHAP reconstructs the saved logistic model's log-odds from a checked development reference. In the fictional flagged example, the actual risk is 58.4521%, while LIME's approximation ranges from 52.0078% to 55.3975% across the five selected seeds. Its leading positive reason groups also vary. The methods use different output scales and baselines, so I keep this conclusion specific to the tested setup.

The app now shows SHAP alongside the exact coefficient calculation and uses grouped SHAP values for the applicant notice. It no longer runs LIME during scoring. The LIME source, reference, tests, report and supporting outputs remain available through the offline comparison commands. The 19 November screenshots record the earlier comparison interface; later app captures need to be identified by their own date. [Explanation choice](../reports/10_explanations/explanation_selection.md)

This settles the explanation method for the current app, while the model, cutoff, fairness response and reserved test evaluation remain separate work. The approximately 55.75% cutoff is still a provisional candidate, with the original 50% reference available for comparison. Formal feedback remains on Monday 23 November.

## Remaining demonstration checks

- I will review the selected failure example again after fixing the final model and cutoff.
- I still need to prepare a screen recording as a demonstration backup alongside a working local app.
- I still need to run the starter bundle locally as a separate check.
