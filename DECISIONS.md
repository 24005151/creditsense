# Decision log

Updated 2 November 2026. Entry dates show when decisions were first recorded. Later status notes are dated separately. Entries 12 to 14 cover the first baseline; Entries 15 and 16 record the initial model-family comparisons. Entry 17 records the income-ratio comparison.

| ID | Date | Topic | Options considered | Choice made | Rationale |
| --- | --- | --- | --- | --- | --- |
| 01 | 11 Oct | Train/test split | 70/30 or 90/10 split; unstratified split; cross-validation only; split by date | 80/20 stratified split (`random_state=42`), test set held back until final evaluation | Keeps the ~25.6% default rate the same in both sets and stops test data leaking into development. 90/10 leaves only ~150 test defaulters, and a date split isn't possible because there's no date column. |
| 02 | 11 Oct | Dropping `application_id` | Keep it as a feature; drop it before training | Drop `application_id` from the features | The brief says not to use it. If IDs were issued in date order they could also carry hidden time effects, and a unique ID per row gives the model something to memorise rather than learn from. |
| 03 | 11 Oct | Reproducibility | Ad-hoc scripts on system Python; fixed environment plus tests | Fixed random seed, pinned package versions, virtual environment and a pytest suite | So an assessor can rebuild the project and get the same results without version clashes. |
| 04 | 11 Oct | Python version | System Python 3.10/3.11; Python 3.12 in its own environment | Python 3.12 in a `.venv` virtual environment | Keeps the existing Python 3.12 project environment for the tutor-approved local Gradio route. The installed package versions have now been checked. |
| 05 | 11 Oct | First deployment attempt | Paid Hugging Face Space; static Space with Gradio-Lite | Static Hugging Face Space using Gradio-Lite (Pyodide) | The standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested Gradio-Lite. |
| 06 | 20 Oct; updated 28 Oct | Change of deployment route | Gradio-Lite; Gradio Space on ZeroGPU; local Gradio app | Run the Gradio app locally, as approved by Dr Kovvuri | Gradio-Lite did not provide a working route, and ZeroGPU also required PRO during setup. My tutor confirmed that a local run is marked the same as a hosted Space. See `notes/deployment_log.md`. |
| 07 | 20 Oct; clarified 30 Oct | Interpretable models only | Intrinsically interpretable models; black-box comparison models | Keep intrinsic interpretability as the final model constraint; use performance gaps to guide further comparison | The brief requires both technical and applicant explanations. A comparison benchmark does not remove this constraint or establish regulatory compliance. |
| 08 | 20 Oct | Repository visibility | Public repo; private repo with tutor access | Private during development, public at final submission | My tutor asked for it to be private. He gets collaborator access once he accepts the invite. |
| 09 | 28 Oct | Starter bundle package versions | Keep the original versions; align with the starter bundle | Retain the versions matched on 20 Oct and verified in `.venv` on 28 Oct | Installed versions match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. This removes the outstanding version check. |
| 10 | 28 Oct | Primary fairness audit | Sex; age bands; marital status; residency status; housing status | Use `sex` as the primary audit attribute and keep audit data separate from model inputs | The training set has 2,335 Female and 2,465 Male applicants. Substantial groups support an initial comparison without selecting the attribute simply for the largest default-rate gap. Model fairness remains unmeasured. |
| 11 | 28 Oct | Structural zeros | Treat zero as missing; preserve its recorded meaning | Preserve zero job tenure for unemployed applicants and genuine zero financial balances | All 181 unemployed training applicants have zero job tenure; other employment groups have none. All 1,988 applicants without a savings account have a recorded, non-missing savings balance. The dictionary distinguishes genuine zeros from missing values. |
| 12 | 30 Oct | Baseline preprocessing | One-hot or ordinal encoding; general or account-holder savings imputation; protected inputs in or out | One-hot categories, binary 0/1, account-holder savings median, address median, two income ratios and numeric scaling; exclude the five marked audit attributes | Implements a simple comparison pipeline while keeping missing savings distinct from structural zeros and avoiding an assumed equal-step ordinal effect. Alternatives remain untested. |
| 13 | 30 Oct | First model comparison | Dummy classifier; unweighted logistic regression | Compare both on the same five shuffled stratified folds with seed 42 | Logistic regression mean ROC-AUC is 0.8257 and average precision 0.6526, versus 0.5000 and 0.2554 for the dummy. These are development scores, not final test results. |
| 14 | 30 Oct | Validation and initial threshold | Train-set scoring; held-out fold scoring; threshold selection | Fit all learned preprocessing inside each fold; use provisional threshold 0.5 and retain held-out predictions | Prevents validation leakage and makes later error and fairness analysis possible. The final test split is not loaded by training, and threshold selection remains outstanding. |
| 15 | 1 Nov | Initial model-family comparison | Logistic regression; shallow decision tree; histogram-based gradient boosting | Compare fixed settings on the same five training-data folds; keep boosting as a benchmark | Mean ROC-AUC is 0.8257 for logistic regression, 0.7802 for the shallow tree and 0.8377 for boosting. These are development comparisons, not final model selection. |
| 16 | 2 Nov | Random-forest benchmark | Single tree; random forest; gradient boosting | Add a fixed 300-tree forest on the existing folds, without scaling or class weighting | Mean ROC-AUC is 0.8336 and average precision 0.6611. At cutoff 0.5 it detects fewer defaults and makes fewer false flags than logistic regression. It remains a benchmark under the interpretability constraint. |
| 17 | 2 Nov | Income-ratio comparison | Logistic regression with both ratios; identical model without either | Retain both for further development, pending final model and feature selection | On the same five folds, mean average precision is 0.6526 with ratios and 0.6430 without; ROC-AUC is 0.8257 and 0.8242. This tests the ratios jointly, not their individual effects. |

### Still to decide

* **Categorical alternatives:** the baseline one-hot encodes categories and keeps No account and No credits taken distinct. Compare justified ordinal alternatives without treating the baseline as a final selection.
* **Missingness indicators:** compare against the implemented account-holder savings median and address-history median.
* **Final ratio choice:** the joint comparison on 2 November supports retaining both for the current logistic model. Their separate contributions and their value for other model families have not been tested; final feature selection remains open.
* **Scaling alternatives:** the logistic baseline uses StandardScaler after imputation. A savings transform remains untested; tree models do not need numeric scaling for threshold splits.
* **Protected attributes in training:** the implemented baseline excludes the five dictionary-marked attributes and keeps separate audit columns. Inclusion remains a possible explicit comparison; exclusion does not eliminate proxy discrimination.
* **Class imbalance:** with a ~26% default rate, is SMOTE or class weighting worth it?
* **Fairness fixes:** if I find bias, do I fix it before, during or after training?
* **Git LFS for future artifacts:** the 3.5 KB baseline model is stored directly in Git using a file-specific attribute exception. Review the need for LFS if larger models or figures are added.
* **Binning:** bin continuous variables, or leave them raw?
* **Decision threshold:** the probability cutoff, trading approval rate against the lender's appetite for risk.
* **Precision-recall tolerance:** the new comparison uses average precision. The earlier "PR-AUC" tolerance still needs a defined measure before it can be applied; it has not been treated as an automatic acceptance rule.

---

The implemented baseline and outstanding alternatives are recorded in `notes/preprocessing_plan.md`. Validation results are in `reports/baseline_results.md`.

### Notes on each entry

#### Entry 1 (11 Oct): Train/test split

The default rate is about 26%, so I wanted the training and test sets to have the same mix of defaulters. I split the 6,000 synthetic records 80/20, stratified on `default_within_24m` with `random_state=42`. I'm only using `train.csv` for EDA and feature engineering. If I look at the test set while exploring, my performance figures will come out too optimistic. I checked the split: no rows lost, no applicant in both sets, 4,800 training rows (1,226 defaulters, 25.54%) and 1,200 test rows (307 defaulters, 25.58%).

Without stratification, random sampling could change the default rate in the test split. I also looked at other ratios. 70/30 gives 1,800 test rows but less to train on; I can use a learning curve later to see whether 4,200 training rows would have been enough. I ruled out 90/10 because ~150 test defaulters is too few for a stable recall figure. I checked the data dictionary for a date column to split on, but there isn't one.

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

The brief treats credit scoring as high-risk under Annex III of the EU AI Act and asks for explanations for both the technical reader and the applicant. My constraint is intrinsic interpretability. That helps me inspect what the model does, but it doesn't prove compliance. For the report, I still need to check the relevant sources and distinguish the UK lender scenario from EU requirements.

**30 October update:** I'm starting with logistic regression and will compare trees and Explainable Boosting Machines later. Logistic regression adds up the contributions of its transformed inputs. If I add transformations or interactions, I'll need to justify them. Other interpretable model families can handle these relationships differently.

On 20 October, I recorded limits of 0.03 ROC-AUC and 0.04 "PR-AUC" below a gradient-boosting benchmark. At that point, I had only estimated fold variation at about ±0.01. The first baseline now has fold standard deviations of 0.0187 for ROC-AUC and 0.0246 for average precision. These describe the spread across folds; they aren't confidence intervals. I haven't changed the limits after seeing the results. Before using the precision-recall limit, I need to specify the measure because average precision and trapezoidal PR-AUC are different. If a model misses the target, I'll look at other options that still meet the interpretability constraint.

For logistic regression, the intercept plus each transformed feature value multiplied by its coefficient reconstructs the log-odds score. This provides a direct technical explanation. The applicant notice still needs to translate the relevant contributions into understandable reasons without presenting an association as a cause.

---

#### Entry 8 (20 Oct): Repository visibility

My tutor asked me to keep the repo private while I'm working on it. On a personal GitHub repo, collaborators get write access, not read-only. Once he accepts the invite he'll be able to follow my progress. I'll make the repo public when I submit.

---

#### Entry 9 (28 Oct): Starter bundle versions

The package alignment was committed on 20 October. On 28 October I verified the installed runtime versions: Gradio 6.27.0, pandas 3.0.6, numpy 2.5.4, scikit-learn 1.7.2, joblib 1.6.0 and SHAP 0.54.1. These match `requirements.txt`. The development requirements are currently unpinned, so the environment is not yet a fully locked dependency set.

---

#### Entry 10 (28 Oct): Primary fairness audit

I will use `sex` as the primary audit attribute. The training set contains 2,335 Female applicants and 2,465 Male applicants, with observed default rates of 27.2% and 24.0%. I chose it because the dictionary marks it as protected and both groups have substantial representation. The base-rate difference does not establish that a model is unfair, and a large group alone does not guarantee precise estimates for every metric.

The audit will report group counts, approval rates, false-positive rates, false-negative rates and uncertainty. Since `default_within_24m=1` means default, a false positive flags an applicant labelled non-defaulting within 24 months. A decline policy based on that flag would reject them despite that observed label. The other dictionary-marked attributes remain available for secondary checks, with small-group limitations made explicit. Retaining an attribute for auditing is separate from using it for prediction.

---

#### Entry 11 (28 Oct): Structural zeros

The training notebook shows that all 181 unemployed applicants have zero `months_in_current_job`, with no zero values in the other employment groups. This is an observed employment state, not missing tenure. The dictionary also identifies zero existing debt as no debt and zero savings for applicants without a savings account as a genuine balance. I will preserve these zeros.

The notebook identifies 211 missing savings balances, all among account holders. These need a separate imputation decision; they must not be silently converted to the no-account state. At this checkpoint, the preprocessing plan proposed an account-holder median. Entry 12 records its implementation on 30 October.

---

#### Entry 12 (30 Oct): Baseline preprocessing

For the first baseline, I'm using one-hot encoding with the reference levels listed in the code. No account and No credits taken stay separate, and unsupported values raise an error. Missing savings use the training-fold median among account holders. Missing address history uses the training-fold median. Genuine zeros stay zero before scaling.

The two ratios compare debt with annual gross income and monthly expenses with monthly gross income. Numeric inputs are scaled and binary inputs map to 0/1. I'm keeping the five marked protected attributes out of prediction and retaining them for auditing. I still need to compare the alternatives in `notes/preprocessing_plan.md`.

#### Entry 13 (30 Oct): First model comparison

The first comparison is unweighted logistic regression against a dummy classifier, using the same five shuffled, stratified folds and seed 42. Mean ROC-AUC is 0.8257 for logistic regression and 0.5000 for the dummy. Mean average precision is 0.6526 and 0.2554 respectively. The full results are in `reports/baseline_results.md`.

At the starting threshold of 0.5, logistic regression detects 564 defaults, misses 662 and flags 246 applicants labelled non-defaulting within 24 months. This gives me a baseline to compare against. I still need to justify the threshold and test whether the two ratios actually help.

#### Entry 14 (30 Oct): Validation and initial threshold

Each fold fits its own preprocessing. `baseline_oof_predictions.csv` has one prediction per training applicant from a model that didn't fit on that row, along with separate audit columns. The training command leaves the final test split alone. I'm keeping 0.5 as the starting threshold until I compare the trade-offs.

The saved pipeline is refitted on all training rows, and its predictions match after saving and loading. I still need to build the explanations and applicant notices, run the fairness audit and connect the app.

**Artifact storage:** the baseline model is about 3.5 KB. A file-specific `.gitattributes` exception stores it directly in Git because Git LFS was unavailable during staging. Other artifact rules remain unchanged.

#### Entry 15 (1 Nov): Initial model-family comparison

I compared the dummy and logistic baselines with a shallow decision tree and histogram-based gradient boosting. All four use the same five stratified training-data folds and seed 42. The tree starts at depth 3 with at least 50 rows per leaf. Boosting starts with 100 iterations, learning rate 0.1, at most 15 leaves per tree and L2 regularisation of 1. These settings were fixed before inspecting this comparison; there was no tuning search.

The tree models use the same input features, account-holder savings imputation and category encoding without numeric scaling. Learned preprocessing is fitted within each training fold. IDs, the target and the five marked protected attributes remain outside prediction inputs. The comparison command did not load the final test split.

Logistic regression has mean ROC-AUC 0.8257 and average precision 0.6526. The depth-3 tree gives 0.7802 and 0.5401; boosting gives 0.8377 and 0.6767. At the provisional threshold of 0.5, boosting detects 82 more defaults than logistic regression and makes 28 more false default flags. This is an error trade-off to investigate, not a reason by itself to select a lending policy.

Average precision is the primary ranking measure for this comparison. I have not applied the earlier 0.04 "PR-AUC" tolerance because that note did not specify whether it meant average precision or trapezoidal PR-AUC. The existing tolerance has not been silently reinterpreted or changed after seeing these results.

Logistic regression and a suitably small tree remain candidates under the intrinsic-interpretability constraint. Conventional boosting is the performance benchmark. The saved comparison tree is refitted on all training rows and has eight leaves; the rules include its imputation values and distinguish training leaf probabilities from held-out results. Fairness, calibration, applicant explanations and threshold selection are still outstanding. The random-forest comparison is also still to do. Methods, settings and all scores are in `reports/model_comparison.md` and its supporting CSV and metadata files.

#### Entry 16 (2 Nov): Random-forest benchmark

I added random forest to the existing comparison using the same training data, five stratified folds and seed 42. The starting settings are 300 trees, maximum depth 8, at least 20 rows per leaf, square-root feature sampling, bootstrap sampling and no class weighting. I fixed these before viewing the forest's scores. There was no tuning or threshold search.

The forest uses the same imputation, ratios and category encoding as the other tree models, without numeric scaling. Learned preprocessing is fitted within each training fold. Protected attributes remain outside the prediction inputs and are retained separately for auditing. The command did not load the final test split.

Mean ROC-AUC is 0.8336 and average precision is 0.6611, compared with 0.8257 and 0.6526 for logistic regression. At the provisional cutoff of 0.5, the forest detects 403 defaults and makes 114 false default flags. Logistic regression detects 564 and makes 246 false flags. The forest therefore detects 161 fewer defaults while making 132 fewer false flags. Its Brier score is 0.1390, compared with 0.1358 for logistic regression. Higher ranking scores alone do not establish better probability estimates or a better lending policy.

Random forest joins conventional boosting as a performance benchmark. The final model must still meet the intrinsic-interpretability constraint. The existing four models keep their original settings. Their validation predictions and fold assignments are checked against the previous comparison. The updated report includes all five models and paired ranking-score differences against both ensemble benchmarks. Class weighting, the ratio comparison, calibration, fairness and threshold selection are still outstanding.

#### Entry 17 (2 Nov): Income-ratio comparison

I compared the existing logistic regression with both ratios against the same model without either. Raw income, debt and expenses remain in both variants. The models use the same five shuffled, stratified training-data folds, seed 42 and fixed, unweighted logistic settings. Each fold fits its own imputation and scaling. The final test split was not loaded.

The model has 47 transformed inputs with the ratios and 45 without them. Mean average precision is 0.6526 with ratios and 0.6430 without them, an increase of 0.0096. The with-ratios variant has higher average precision in all five folds. Mean ROC-AUC is 0.8257 and 0.8242 respectively; Brier score is 0.1358 and 0.1371.

At the provisional cutoff of 0.5, including both ratios detects 564 defaults and makes 246 false default flags. Removing them detects 558 defaults and makes 256 false flags. These are pooled held-out fold predictions from the training split. Fold differences describe this development comparison; they are not a significance test or an independent final evaluation.

This supports keeping both ratios for further logistic-regression development. The experiment tests them together and does not establish their separate contributions or their value for another model family. The command saves separate reports and predictions without replacing earlier results or saved models. Class weighting, calibration, fairness, explanations and the final model and threshold decisions remain outstanding. The results are in `reports/ratio_ablation.md`; reproduce them with `python -m src.compare_ratios`.
