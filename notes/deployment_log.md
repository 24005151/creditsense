# Deployment log

Updated 16 November 2026. These are the three deployment attempts and the local route agreed with Dr Kovvuri. Some attempt dates weren't recorded here.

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

I added the supported loan-term dropdown and matching pipeline checks. I also prepared the development failure example in `reports/failure_case.md`. Its held-out score of 50.008478% falsely flags APP-004069 at the provisional 50% cutoff. The saved app model gives 51.017036%, but its fit includes that record, so I keep that illustration separate from the held-out error evidence.

The complete test suite now passes all 100 checks. The earlier 85-test result above records the app check before these additions. The new screenshots show the six loan terms, the 100-test result and the failure report.

## Remaining demonstration checks

- I will review the selected failure example again after fixing the final model and cutoff.
- I still need to prepare a screen recording as a demonstration backup alongside a working local app.
- I still need to run the starter bundle locally as a separate check.
