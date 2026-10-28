# Decision log

Updated 28 October 2026. Earlier entries retain their original dates; Entries 4, 5 and 6 have been revised to reflect the current local deployment route.

| ID | Date | Topic | Options considered | Choice made | Rationale |
| --- | --- | --- | --- | --- | --- |
| 01 | 11 Oct | Train/test split | 70/30 or 90/10 split; unstratified split; cross-validation only; split by date | 80/20 stratified split (`random_state=42`), test set held back until final evaluation | Keeps the ~25.6% default rate the same in both sets and stops test data leaking into development. 90/10 leaves only ~150 test defaulters, and a date split isn't possible because there's no date column. |
| 02 | 11 Oct | Dropping `application_id` | Keep it as a feature; drop it before training | Drop `application_id` from the features | The brief says not to use it. If IDs were issued in date order they could also carry hidden time effects, and a unique ID per row gives the model something to memorise rather than learn from. |
| 03 | 11 Oct | Reproducibility | Ad-hoc scripts on system Python; fixed environment plus tests | Fixed random seed, pinned package versions, virtual environment and a pytest suite | So an assessor can rebuild the project and get the same results without version clashes. |
| 04 | 11 Oct | Python version | System Python 3.10/3.11; Python 3.12 in its own environment | Python 3.12 in a `.venv` virtual environment | Keeps the existing Python 3.12 project environment for the tutor-approved local Gradio route. The installed package versions have now been checked. |
| 05 | 11 Oct | First deployment attempt | Paid Hugging Face Space; static Space with Gradio-Lite | Static Hugging Face Space using Gradio-Lite (Pyodide) | The standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested Gradio-Lite. |
| 06 | 20 Oct; updated 28 Oct | Change of deployment route | Gradio-Lite; Gradio Space on ZeroGPU; local Gradio app | Run the Gradio app locally, as approved by Dr Kovvuri | Gradio-Lite did not provide a working route, and ZeroGPU also required PRO during setup. My tutor confirmed that a local run is marked the same as a hosted Space. See `notes/deployment_log.md`. |
| 07 | 20 Oct | Interpretable models only | Any model, including black boxes; only intrinsically interpretable models | Only intrinsically interpretable models, as long as the performance drop stays within a limit I set in advance | The brief says the work has to be defensible under EU AI Act Annex III, and FCA Consumer Duty and UK automated decision rules point the same way. I pick the actual model in Week 7. |
| 08 | 20 Oct | Repository visibility | Public repo; private repo with tutor access | Private during development, public at final submission | My tutor asked for it to be private. He gets collaborator access once he accepts the invite. |
| 09 | 28 Oct | Starter bundle package versions | Keep the original versions; align with the starter bundle | Retain the versions matched on 20 Oct and verified in `.venv` on 28 Oct | Installed versions match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. This removes the outstanding version check. |
| 10 | 28 Oct | Primary fairness audit | Sex; age bands; marital status; residency status; housing status | Use `sex` as the primary audit attribute and keep audit data separate from model inputs | The training set has 2,335 Female and 2,465 Male applicants. Substantial groups support an initial comparison without selecting the attribute simply for the largest default-rate gap. Model fairness remains unmeasured. |
| 11 | 28 Oct | Structural zeros | Treat zero as missing; preserve its recorded meaning | Preserve zero job tenure for unemployed applicants and genuine zero financial balances | All 181 unemployed training applicants have zero job tenure; other employment groups have none. All 1,988 applicants without a savings account have a recorded, non-missing savings balance. The dictionary distinguishes genuine zeros from missing values. |

### Still to decide

* **Ordinal encoding and the "no account" level:** compare the proposed treatments in `notes/preprocessing_plan.md`; keep levels outside a scale separate from numeric ranks.
* **Missing values:** impute them, or add indicator columns? Depends on whether missingness itself looks predictive.
* **Ratio features:** e.g. debt-to-income, to add during feature engineering.
* **Scaling:** start with StandardScaler for numeric logistic-regression inputs; validate the proposal. Trees do not need scaling to make threshold splits.
* **Protected attributes in training:** proposed baseline excludes dictionary-marked protected attributes from model inputs while retaining them for auditing. Compare and justify this choice; exclusion does not eliminate proxy discrimination.
* **Class imbalance:** with a ~26% default rate, is SMOTE or class weighting worth it?
* **Fairness fixes:** if I find bias, do I fix it before, during or after training?
* **Git LFS:** do the data files or saved models need it before final packaging?
* **Binning:** bin continuous variables, or leave them raw?
* **Decision threshold:** the probability cutoff, trading approval rate against the lender's appetite for risk.

---

Preprocessing proposals and their evidence are recorded in `notes/preprocessing_plan.md`. They have not yet been implemented or compared.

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

I'm using Python 3.12 (installed through Anaconda), with a standard `.venv` virtual environment created from it. This remains the environment for the tutor-approved local Gradio app. On 28 October I checked that the installed runtime packages match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. The EDA notebook must also run in this environment rather than Anaconda's base kernel.

---

#### Entry 5 (11 Oct): First deployment attempt

When I tried to deploy, the standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested trying a static Space with Gradio-Lite instead. The subsequent attempts are recorded in `notes/deployment_log.md`.

---

#### Entry 6 (20 Oct): Change of deployment route

The deployment route changed after three attempts: the standard Gradio SDK appeared to require payment, Gradio-Lite did not work, and ZeroGPU required PRO during setup. Dr Kovvuri confirmed that I can run the app locally and that this is marked the same as a hosted Space. Local Gradio is now the agreed route, rather than a backup.

The README gives local setup and launch instructions. Keep the tutor's original confirmation with the assessment evidence and a screen recording as a demonstration backup.

*Viva note:* the final model must explain its decisions intrinsically, without live SHAP. SHAP for a separate black-box comparison remains optional and is not a reason to revisit hosting.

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

#### Entry 9 (28 Oct): Starter bundle versions

The package alignment was committed on 20 October. On 28 October I verified the installed runtime versions: Gradio 6.27.0, pandas 3.0.6, numpy 2.5.4, scikit-learn 1.7.2, joblib 1.6.0 and SHAP 0.54.1. These match `requirements.txt`. The development requirements are currently unpinned, so the environment is not yet a fully locked dependency set.

---

#### Entry 10 (28 Oct): Primary fairness audit

I will use `sex` as the primary audit attribute. The training set contains 2,335 Female applicants and 2,465 Male applicants, with observed default rates of 27.2% and 24.0%. I chose it because the dictionary marks it as protected and both groups have substantial representation. The base-rate difference does not establish that a model is unfair, and a large group alone does not guarantee precise estimates for every metric.

The audit will report group counts, approval rates, false-positive rates, false-negative rates and uncertainty. Since `default_within_24m=1` means default, a false positive flags an applicant who would repay; at a decline threshold this can cause an unnecessary rejection. The other dictionary-marked attributes remain available for secondary checks, with small-group limitations made explicit. Retaining an attribute for auditing is separate from using it for prediction.

---

#### Entry 11 (28 Oct): Structural zeros

The training notebook shows that all 181 unemployed applicants have zero `months_in_current_job`, with no zero values in the other employment groups. This is an observed employment state, not missing tenure. The dictionary also identifies zero existing debt as no debt and zero savings for applicants without a savings account as a genuine balance. I will preserve these zeros.

The notebook identifies 211 missing savings balances, all among account holders. These need a separate imputation decision; they must not be silently converted to the no-account state. The preprocessing plan records a proposed account-holder median and its limitations.
