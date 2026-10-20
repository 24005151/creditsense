# Decision log

| ID | Date | Topic | Options considered | Choice made | Rationale |
| --- | --- | --- | --- | --- | --- |
| 01 | 11 Oct | Train/test split | 70/30 or 90/10 split; unstratified split; cross-validation only; split by date | 80/20 stratified split (`random_state=42`), test set held back until final evaluation | Keeps the ~25.6% default rate the same in both sets and stops test data leaking into development. 90/10 leaves only ~150 test defaulters, and a date split isn't possible because there's no date column. |
| 02 | 11 Oct | Dropping `application_id` | Keep it as a feature; drop it before training | Drop `application_id` from the features | The brief says not to use it. If IDs were issued in date order they could also carry hidden time effects, and a unique ID per row gives the model something to memorise rather than learn from. |
| 03 | 11 Oct | Reproducibility | Ad-hoc scripts on system Python; fixed environment plus tests | Fixed random seed, pinned package versions, virtual environment and a pytest suite | So an assessor can rebuild the project and get the same results without version clashes. |
| 04 | 11 Oct | Python version | System Python 3.10/3.11; Python 3.12 in its own environment | Python 3.12 in a `.venv` virtual environment | Matches the deployment target. I'll check whether the starter bundle needs a specific version when the zip arrives. |
| 05 | 11 Oct | First deployment attempt | Paid Hugging Face Space; static Space with Gradio-Lite | Static Hugging Face Space using Gradio-Lite (Pyodide) | The standard Gradio SDK showed as paid on my account. I reported this and Dr Kovvuri suggested Gradio-Lite. I later found out Hugging Face's free allowance only applies to accounts older than 30 days. |
| 06 | 20 Oct | Change of deployment route | Stay on Gradio-Lite; Gradio Space on ZeroGPU; run locally and record a video | Gradio Space on ZeroGPU using the free allowance, with a local run and screen recording as backup | Gradio-Lite is unmaintained, has a loading bug that hasn't been fixed, and can't install SHAP in the browser. My tutor told me to switch. I still use SHAP in the report for comparison. |
| 07 | 20 Oct | Interpretable models only | Any model, including black boxes; only intrinsically interpretable models | Only intrinsically interpretable models, as long as the performance drop stays within a limit I set in advance | The brief says the work has to be defensible under EU AI Act Annex III, and FCA Consumer Duty and UK automated decision rules point the same way. I pick the actual model in Week 7. |
| 08 | 20 Oct | Repository visibility | Public repo; private repo with tutor access | Private during development, public at final submission | My tutor asked for it to be private. He gets collaborator access once he accepts the invite. |

### Still to decide

* **Protected attribute for the fairness audit:** which demographic or sensitive feature to test for bias.
* **Starter bundle versions:** my `scikit-learn` and other package versions need to match the starter bundle once I have it.
* **Ordinal encoding and the "no account" level:** how to encode ordered categories, and where "no account" or missing history fits in that order.
* **Missing values:** impute them, or add indicator columns? Depends on whether missingness itself looks predictive.
* **Structural zeros:** some financial fields use zero to mean something specific (e.g. no existing debt), not just a small number. Need to find these and handle them separately.
* **Ratio features:** e.g. debt-to-income, to add during feature engineering.
* **Scaling:** linear models need it, tree models don't. Which scaler for which?
* **Protected attributes in training:** leave them out of the features to avoid proxy discrimination, or keep them?
* **Class imbalance:** with a ~26% default rate, is SMOTE or class weighting worth it?
* **Fairness fixes:** if I find bias, do I fix it before, during or after training?
* **Git LFS:** do the data files or saved models need it before final packaging?
* **Binning:** bin continuous variables, or leave them raw?
* **Decision threshold:** the probability cutoff, trading approval rate against the lender's appetite for risk.

---

### Notes on each entry

#### Entry 1 (11 Oct): Train/test split

The default rate is about 26%, so I wanted the training and test sets to have the same mix of defaulters. I split the 6,000 synthetic records 80/20, stratified on `default_within_24m` with `random_state=42`. I'm only using `train.csv` for EDA and feature engineering. If I look at the test set while exploring, my performance figures will come out too optimistic. I checked the split: no rows lost, no applicant in both sets, 4,800 training rows (1,226 defaulters, 25.54%) and 1,200 test rows (307 defaulters, 25.58%).

Without stratifying, the test default rate could drift by around 1.3 percentage points, which is about 15 to 20 defaulters gained or lost by chance. I also looked at other ratios. 70/30 gives 1,800 test rows but less to train on; I can use a learning curve later to see whether 4,200 training rows would have been enough. I ruled out 90/10 because ~150 test defaulters is too few for a stable recall figure. I checked the data dictionary for a date column to split on, but there isn't one.

**Limitations:** with 307 defaulters in the test set, each one I miss moves recall by 1 ÷ 307, about 0.33 percentage points. The data is also synthetic, which limits how far the results carry over to real lending.

---

#### Entry 2 (11 Oct): Dropping `application_id`

I drop `application_id` from the features before training. The brief says not to use it. Even without that rule, if IDs were handed out in order they could carry hidden time effects. And because every row has a different ID, the model could memorise it and overfit without learning anything useful about credit risk.

---

#### Entry 3 (11 Oct): Reproducibility

I set the random seed (`random_state=42`) for the split and pinned the five app packages in `requirements.txt` (gradio, pandas, numpy, scikit-learn and joblib). Everything runs in a virtual environment. The repo has a `pytest` suite, and the setup steps are in `README.md`. The aim is that an assessor can rebuild the project and get the same results without package conflicts.

---

#### Entry 4 (11 Oct): Python 3.12

I'm using Python 3.12 (installed through Anaconda), with a standard `.venv` virtual environment created from it. I chose 3.12 to match the deployment platform. When the starter bundle zip arrives I'll check whether it needs a particular Python version and update this entry if so.

---

#### Entry 5 (11 Oct): First deployment attempt

When I tried to deploy, the standard Gradio SDK showed as paid on my free account, and I reported this. Dr Kovvuri suggested trying a static Space with Gradio-Lite instead. I later found out that Hugging Face's free allowance only applies to accounts more than 30 days old, which explained the charge.

---

#### Entry 6 (20 Oct): Change of deployment route

While waiting for the starter zip, I changed the deployment plan. Gradio-Lite is no longer maintained and has a loading bug that hasn't been fixed. It also can't run SHAP: Gradio-Lite runs Python in the browser through Pyodide, and SHAP has compiled C extensions that haven't been built for Pyodide, so it won't install. My tutor told me to move to a Gradio Space on ZeroGPU using the account's free allowance. If that falls through, I'll run the app locally and record a screen capture.

*Viva note:* if I'm asked why I didn't go back to Gradio-Lite once I'd chosen interpretable models (which don't need live SHAP in the app), my answer is: it's still unmaintained with no fix for the loading bug, my tutor told me to switch, and I still use SHAP in the written report to compare models.

---

#### Entry 7 (20 Oct): Interpretable models only

The brief says credit scoring counts as high-risk under Annex III of the EU AI Act, and that our work has to be "defensible on those terms". The FCA's Consumer Duty points the same way: under its Consumer Understanding outcome, firms have to communicate in a way that helps customers make informed decisions. UK data protection law, with guidance from the ICO, also gives people the right to meaningful information about the logic behind an automated decision, and the right to challenge it. A model that only a data scientist can follow doesn't meet any of this, because the applicant also has to be able to understand why they were declined.

I'm not picking a model yet. That happens in Week 7, after I compare Logistic Regression, decision trees and Explainable Boosting Machines. This decision only fixes the rule that the final model has to be interpretable by design. The cost isn't only in the scores. Simpler models can't pick up non-linear interactions on their own, so I'll have to build some of those in by hand during feature engineering.

To keep the comparison honest, I'm setting a limit now: if the best interpretable model is more than 0.03 ROC-AUC or 0.04 PR-AUC below a Gradient Boosting baseline, I'll treat that as too big a cost and look at other options. These figures are based on what I expect the fold-to-fold variation in cross-validation to be (my estimate is around ±0.01 AUC; I haven't measured it yet). I'll measure the real variation when I run cross-validation in Weeks 6–7. If it turns out much bigger, I'll change the limit and record the change and date here.

On explanations: in a linear model, each feature's contribution (weight × value) plus the intercept adds up exactly to the log-odds score, so the explanation is exactly what the model did. SHAP can explain black-box models, but the values depend on the background data you choose and on feature interactions. That makes them harder to put in a short decline letter and stand behind.

---

#### Entry 8 (20 Oct): Repository visibility

My tutor asked me to keep the repo private while I'm working on it. On a personal GitHub repo, collaborators get write access, not read-only. Once he accepts the invite he'll be able to follow my progress. I'll make the repo public when I submit.

---
