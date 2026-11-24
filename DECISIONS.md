# Decision log

Updated 23 November 2026. Entry dates show when decisions were first recorded. Later status notes are dated separately. Entries 12 to 14 cover the first baseline; Entries 15 and 16 record the initial model-family comparisons. Entry 17 records the income-ratio comparison. Entry 18 covers class weighting and the first fairness check by sex. Entry 19 records the calibration and cutoff review. Entry 20 adds the fairness ranges and cutoff rationale. Entry 21 records the local applicant flow. Entries 22 and 23 record the supported loan terms and the held-out failure example. Entries 24 and 25 record the live SHAP requirement and the lower-false-flag cutoff candidate. Entry 26 adds LIME and the explanation comparison. Entry 27 explains why I started with 0.5 and what still needs justifying. Entry 28 records my selection of SHAP for the app. Entries 29 to 31 record the further cutoff, nested logistic and savings-feature studies. Entry 32 records the separate neural-network benchmark. Entry 33 records the neural tuning, calibration and additive EBM study. Entry 34 records the folder reorganisation. Entries 35 to 37 record the wider group-error review, the ordinal encoding comparison and the changes to the applicant notice. Entry 38 records the affordability ratio and monotone EBM study. Entry 39 records the formal feedback and my model selection, and Entry 40 records the new explanations and notice. Entry 41 records the proxy check and my fairness response. Entry 42 records the notes I added to the code.

Current status on 23 November. Formal feedback arrived on 23 November. I have selected the additive EBM with the repayment-to-income ratio and monotone constraints, and the local app now uses it with a cutoff of about 55.00%. Its technical explanation states the baseline, the output scale and each input's exact contribution, and its applicant notice gives the decision and stable reasons in plain words without scores or probabilities. The earlier logistic model, SHAP explanation, LIME comparison and 55.75% logistic candidate remain as comparison evidence. I have checked which inputs act as proxies for the audit attributes and set out my fairness response (Entry 41). The reserved test evaluation, the model card, the regulatory position and the monitoring plan remain open.

| ID | Date | Topic | Options considered | Choice made | Rationale |
| --- | --- | --- | --- | --- | --- |
| 01 | 11 Oct | Train/test split | 70/30 or 90/10 split; unstratified split; cross-validation only; split by date | 80/20 stratified split (`random_state=42`), test set held back until final evaluation | Keeps the ~25.6% default rate the same in both sets and stops test data leaking into development. 90/10 leaves only ~150 test defaulters, and a date split isn't possible because there's no date column. |
| 02 | 11 Oct | Dropping `application_id` | Keep it as a feature; drop it before training | I exclude `application_id` from the features | The brief says not to use it. If IDs were issued in date order they could also carry hidden time effects, and a unique ID per row gives the model something to memorise rather than learn from. |
| 03 | 11 Oct | Reproducibility | Ad-hoc scripts on system Python; fixed environment plus tests | Fixed random seed, pinned package versions, virtual environment and a pytest suite | So an assessor can rebuild the project and get the same results without version clashes. |
| 04 | 11 Oct | Python version | System Python 3.10/3.11; Python 3.12 in its own environment | Python 3.12 in a `.venv` virtual environment | Keeps the existing Python 3.12 project environment for the tutor-approved local Gradio route. The installed package versions have now been checked. |
| 05 | 11 Oct | First deployment attempt | Paid Hugging Face Space; static Space with Gradio-Lite | Static Hugging Face Space using Gradio-Lite (Pyodide) | The standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested Gradio-Lite. |
| 06 | 20 Oct; updated 28 Oct | Change of deployment route | Gradio-Lite; Gradio Space on ZeroGPU; local Gradio app | I'm running the Gradio app locally, as approved by Dr Kovvuri | Gradio-Lite did not provide a working route, and ZeroGPU also required PRO during setup. My tutor confirmed that a local run is marked the same as a hosted Space. See `notes/deployment_log.md`. |
| 07 | 20 Oct; clarified 30 Oct | Interpretable models only | Intrinsically interpretable models; black-box comparison models | I keep intrinsic interpretability as the final model constraint and use performance gaps to guide further comparison | The brief requires both technical and applicant explanations. A comparison benchmark does not remove this constraint or establish regulatory compliance. |
| 08 | 20 Oct | Repository visibility | Public repo; private repo with tutor access | Private during development, public at final submission | My tutor asked for it to be private. He gets collaborator access once he accepts the invite. |
| 09 | 28 Oct | Starter bundle package versions | Keep the original versions; align with the starter bundle | I kept the versions matched on 20 Oct and verified in `.venv` on 28 Oct | Installed versions match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. This removes the outstanding version check. |
| 10 | 28 Oct | Primary fairness audit | Sex; age bands; marital status; residency status; housing status | I chose `sex` as the primary audit attribute and keep audit data separate from model inputs | The training set has 2,335 Female and 2,465 Male applicants. Substantial groups support an initial comparison without selecting the attribute simply for the largest default-rate gap. I had not run a model fairness audit at this 28 October stage; Entries 18 to 20 record the later audit. |
| 11 | 28 Oct | Structural zeros | Treat zero as missing; preserve its recorded meaning | I preserve zero job tenure for unemployed applicants and genuine zero financial balances | All 181 unemployed training applicants have zero job tenure; other employment groups have none. All 1,988 applicants without a savings account have a recorded, non-missing savings balance. The dictionary distinguishes genuine zeros from missing values. |
| 12 | 30 Oct | Baseline preprocessing | One-hot or ordinal encoding; general or account-holder savings imputation; protected inputs in or out | One-hot categories, binary 0/1, account-holder savings median, address median, two income ratios and numeric scaling; exclude the five marked audit attributes | Implements a simple comparison pipeline while keeping missing savings distinct from structural zeros and avoiding an assumed equal-step ordinal effect. Alternatives remain untested. |
| 13 | 30 Oct | First model comparison | Dummy classifier; unweighted logistic regression | I compared both on the same five shuffled stratified folds with seed 42 | Logistic regression mean ROC-AUC is 0.8257 and average precision 0.6526, versus 0.5000 and 0.2554 for the dummy. These are development scores, not final test results. |
| 14 | 30 Oct | Validation and initial threshold | Train-set scoring; held-out fold scoring; threshold selection | I fit learned preprocessing inside each fold, use provisional threshold 0.5 and retain held-out predictions | Prevents validation leakage and makes later error and fairness analysis possible. The final test split is not loaded by training, and threshold selection remains outstanding. |
| 15 | 1 Nov | Initial model-family comparison | Logistic regression; shallow decision tree; histogram-based gradient boosting | I compared fixed settings on the same five training-data folds and kept boosting as a benchmark | Mean ROC-AUC is 0.8257 for logistic regression, 0.7802 for the shallow tree and 0.8377 for boosting. These are development comparisons, not final model selection. |
| 16 | 2 Nov | Random-forest benchmark | Single tree; random forest; gradient boosting | I added a fixed 300-tree forest on the existing folds, without scaling or class weighting | Mean ROC-AUC is 0.8336 and average precision 0.6611. At cutoff 0.5 it detects fewer defaults and makes fewer false flags than logistic regression. It remains a benchmark under the interpretability constraint. |
| 17 | 2 Nov | Income-ratio comparison | Logistic regression with both ratios; identical model without either | I retained both for further development, pending final model and feature selection | On the same five folds, mean average precision is 0.6526 with ratios and 0.6430 without; ROC-AUC is 0.8257 and 0.8242. This tests the ratios jointly, not their individual effects. |
| 18 | 9 Nov | Class weighting and group errors | Unweighted and balanced logistic regression | I kept the unweighted model as the reference for calibration and cutoff comparisons | Balanced weighting detected 364 more defaults at 0.5 and produced 675 more false flags. Average precision fell from 0.6526 to 0.6460 and Brier score rose from 0.1358 to 0.1711. |
| 19 | 9 Nov | Calibration and candidate cutoffs | Compare both logistic variants at three common false-flag budgets | I kept unweighted logistic regression and 0.5 as the development reference | At 246 false flags, unweighted detects 564 defaults and balanced detects 551. The balanced scores exceed observed default rates across all ten calibration bins. |
| 20 | 9 Nov | Fairness ranges and cutoff rationale | Compare error counts and uncertainty at the three candidate budgets | I'm keeping 0.5 as the development reference and will justify an acceptable false-flag budget before choosing the prototype cutoff | At 0.5, the unweighted model detects 88 more defaults than the 5% cap and creates 68 more false flags. Moving to the 10% cap detects another 81 defaults and creates 111 more false flags. |
| 21 | 16 Nov | Local applicant flow | Refit during scoring; reuse the saved pipeline | I reuse the existing logistic pipeline with the provisional 0.5 cutoff and explain that record's score | Keeps the fitted preprocessing and prediction together. The technical explanation uses the exact transformed inputs and coefficients, while the notice describes the largest positive reasons. Final policy choices remain open. |
| 22 | 16 Nov | Supported loan terms | Any positive whole-number term; the six terms in the dictionary | I offer 12, 24, 36, 48, 60 and 72 months and reject other terms in preprocessing | Keeps form and direct scoring within the supplied input domain. The saved artifact is unchanged, and all 4,800 development probabilities match before and after this restriction. |
| 23 | 16 Nov | Development failure example | Fictional illustration; a recorded held-out false flag | I reconstructed the validation-fold model for APP-004069 and explained its error at 0.5 | Its label is 0 and held-out risk is 50.008478%. The app shows 51.017036%, but its all-development fit includes the record. The held-out result supplies the error evidence. |
| 24 | 19 Nov | Live SHAP explanation | Existing exact calculation alone; SHAP; LIME | I added SHAP alongside the exact logistic calculation following the live-app requirement in informal feedback | LinearExplainer explains the saved linear model relative to transformed development means. This supersedes the earlier no-live-SHAP plan while retaining intrinsic interpretability. |
| 25 | 19 Nov | Lower-false-flag candidate | Original 50% reference; candidate with a 5% overall false-flag allowance | I added approximately 55.75% as the app's provisional default and kept 50% selectable | False flags fall by 68 but missed defaults rise by 88. The Female minus Male FPR gap rises slightly, so the policy needs justification rather than a claim of model or fairness improvement. |
| 26 | 19 Nov | LIME and explanation comparison | SHAP alone; LIME alongside SHAP | I added LIME for the same saved logistic model and compare approximation error, reason groups and sensitivity to random seed | LIME fits a local probability surrogate, while linear SHAP reconstructs log-odds. I keep the units, reference assumptions and approximation limits separate. |
| 27 | 20 Nov | Why I started with 0.5 | Common starting cutoff; cutoff selected using an agreed error allowance or costs | I clarified that 0.5 was my initial comparison reference and that the final cutoff still needs justification | At 0.5, estimated risk of 50% or more triggers a flag. I had not calculated lending costs or established it as the best cutoff. The higher candidate reduces false flags but adds missed defaults and slightly increases the FPR gap. |
| 28 | 20 Nov | Explanation method for the app | SHAP; LIME; both in the live interface | I selected SHAP for live explanations and kept LIME as an offline comparison | Linear SHAP reconstructs this logistic model's log-odds from an explicit reference. LIME's local probability approximation differs from the actual risk and its leading reasons vary across the selected seeds. The comparison has different units and baselines, so the conclusion is specific to this setup. |

| 29 | 20 Nov | Further cutoff and review options | Higher common cutoffs; model-specific false-flag budgets; possible human-review bands | I retained the current provisional app policy and recorded the error trade-offs | At 60%, false flags fall to 123 while missed defaults rise to 802. Review bands describe workload without measured reviewer outcomes. |
| 30 | 20 Nov | Nested logistic study | Six combinations of C and log-ratio terms | I kept the existing model after a small, mixed result | The selected-settings strategy gives 176 false flags and 475 detected defaults, compared with 175 and 474 for the fixed comparator with inner-selected cutoffs. |
| 31 | 20 Nov | Savings and missing-value features | Raw savings; log savings; missingness flags; both changes | I retained the existing baseline after comparing both inner allowances and probability metrics | Log savings makes six fewer false flags but misses one extra default at the primary allowance; the stricter allowance and probability metrics do not show a consistent gain. |
| 32 | 21 Nov; experiment run 20 Nov | Separate neural-network benchmark | Fixed small MLP at three training seeds; logistic and boosting comparators | I retained the network as separate comparison evidence without changing the app | The network makes 94–106 false flags but detects only 250–286 defaults at the primary allowance, with worse average precision and Brier scores than both comparators. |

### Still to decide

* **Categorical alternatives:** tested on 22 November (Entry 36). Ordered scores for credit history and current-account status gave small, mixed changes, and credit history's default rates rise in very unequal steps. The evidence supports keeping one-hot encoding with No account and No credits taken kept distinct. I'll confirm this when I freeze the model.
* **Missingness indicators:** tested in the 20 November savings study. The primary allowance gave one extra detected default with the same false-flag count, but the stricter allowance and probability metrics did not improve. I retained the existing imputation-only baseline; Entry 31 records the comparison.
* **Final ratio choice:** the joint comparison on 2 November supports retaining both for the current logistic model. Their separate contributions and their value for other model families have not been tested; final feature selection remains open.
* **Scaling alternatives:** the logistic baseline uses StandardScaler after imputation. The 20 November savings study tested a log transformation and found small, mixed trade-offs rather than a consistent improvement. The live model retains raw savings; tree models retain their unscaled numeric path.
* **Protected attributes in training:** the implemented baseline excludes the five dictionary-marked attributes and keeps separate audit columns. Inclusion remains a possible explicit comparison; exclusion does not eliminate proxy discrimination. Entry 41 shows the inputs reveal housing status strongly (held-out AUC 0.88) and sex only weakly (0.56).
* **Class imbalance:** the completed weighting and calibration comparisons support not reweighting the classes. I handle the imbalance through the cutoff, chosen with an explicit false-flag allowance (Entry 39).
* **Fairness:** the group tables include uncertainty ranges at all three candidate budgets. Entry 35 extends the review to all five audit attributes: the largest gap is by housing status, not sex, and the EBM narrows the sex gap but not the housing gap. Entry 39 records the group results for the selected model. Entry 41 records the proxy check, three responses tested before and after, and my response: one model and one cutoff for everyone, close and high-error declines checked by a person, and group gaps monitored against stated limits.
* **Git LFS for future artifacts:** the 3.5 KB baseline model is stored directly in Git using a file-specific attribute exception. I'll review the need for LFS if I add larger models or figures.
* **Binning:** I still need to decide whether to bin continuous variables or leave them raw.
* **Decision threshold:** fixed for the selected EBM at about 55.00%, the cutoff that flags no more than 5% of development non-defaulters in its held-out predictions (Entry 39). The 5% allowance is my policy choice, not a cost calculation; it will be confirmed on the reserved test split.
* **Precision-recall tolerance:** the new comparison uses average precision. The earlier "PR-AUC" tolerance still needs a defined measure before it can be applied; it has not been treated as an automatic acceptance rule.

---

The implemented baseline and outstanding alternatives are recorded in `notes/preprocessing_plan.md`. Validation results are in `reports/01_baseline/baseline_results.md`.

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

I'm using Python 3.12 (installed through Anaconda), with a standard `.venv` virtual environment created from it. This remains the environment for the tutor-approved local Gradio app. On 28 October I checked that the installed runtime packages match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. I also need to run the EDA notebook in this environment rather than Anaconda's base kernel.

---

#### Entry 5 (11 Oct): First deployment attempt

When I tried to deploy, the standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested trying a static Space with Gradio-Lite instead. The subsequent attempts are recorded in `notes/deployment_log.md`.

---

#### Entry 6 (20 Oct): Change of deployment route

The deployment route changed after three attempts: the standard Gradio SDK appeared to require payment, Gradio-Lite did not work, and ZeroGPU required PRO during setup. Dr Kovvuri confirmed that I can run the app locally and that this is marked the same as a hosted Space. Local Gradio is now the agreed route, rather than a backup.

The README gives local setup and launch instructions. I need to retain my tutor's original confirmation with the assessment evidence and prepare a screen recording as a demonstration backup.

*Viva note:* the final model must explain its decisions intrinsically, without live SHAP. SHAP for a separate black-box comparison remains optional and is not a reason to revisit hosting.

**19 November update:** this was my earlier explanation plan. Informal feedback now requires SHAP or LIME in the live app, so I have added SHAP to the existing logistic model. This supersedes the no-live-SHAP part of the note. The intrinsic-interpretability constraint and agreed local deployment route remain in place. Entry 24 records the method and limitations.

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

The first comparison is unweighted logistic regression against a dummy classifier, using the same five shuffled, stratified folds and seed 42. Mean ROC-AUC is 0.8257 for logistic regression and 0.5000 for the dummy. Mean average precision is 0.6526 and 0.2554 respectively. The full results are in `reports/01_baseline/baseline_results.md`.

At the starting threshold of 0.5, logistic regression detects 564 defaults, misses 662 and flags 246 applicants labelled non-defaulting within 24 months. This gave me a baseline to compare against. At this 30 October stage, I still needed to justify the threshold and test whether the two ratios helped. Entry 17 records the later ratio comparison.

#### Entry 14 (30 Oct): Validation and initial threshold

Each fold fits its own preprocessing. `baseline_oof_predictions.csv` has one prediction per training applicant from a model that didn't fit on that row, along with separate audit columns. The training command leaves the final test split alone. I'm keeping 0.5 as the starting threshold until I compare the trade-offs.

The saved pipeline is refitted on all training rows, and its predictions match after saving and loading. At this 30 October stage, I still needed to build the explanations and applicant notices, run the fairness audit and connect the app. Entries 18 to 21 record the later work.

**Artifact storage:** the baseline model is about 3.5 KB. A file-specific `.gitattributes` exception stores it directly in Git because Git LFS was unavailable during staging. Other artifact rules remain unchanged.

#### Entry 15 (1 Nov): Initial model-family comparison

I compared the dummy and logistic baselines with a shallow decision tree and histogram-based gradient boosting. All four use the same five stratified training-data folds and seed 42. The tree starts at depth 3 with at least 50 rows per leaf. Boosting starts with 100 iterations, learning rate 0.1, at most 15 leaves per tree and L2 regularisation of 1. These settings were fixed before inspecting this comparison; there was no tuning search.

The tree models use the same input features, account-holder savings imputation and category encoding without numeric scaling. Learned preprocessing is fitted within each training fold. IDs, the target and the five marked protected attributes remain outside prediction inputs. The comparison command did not load the final test split.

Logistic regression has mean ROC-AUC 0.8257 and average precision 0.6526. The depth-3 tree gives 0.7802 and 0.5401; boosting gives 0.8377 and 0.6767. At the provisional threshold of 0.5, boosting detects 82 more defaults than logistic regression and makes 28 more false default flags. This is an error trade-off to investigate, not a reason by itself to select a lending policy.

Average precision is the primary ranking measure for this comparison. I have not applied the earlier 0.04 "PR-AUC" tolerance because that note did not specify whether it meant average precision or trapezoidal PR-AUC. The existing tolerance has not been silently reinterpreted or changed after seeing these results.

Logistic regression and a suitably small tree remain candidates under the intrinsic-interpretability constraint. Conventional boosting is the performance benchmark. The saved comparison tree is refitted on all training rows and has eight leaves; the rules include its imputation values and distinguish training leaf probabilities from held-out results. At this 1 November stage, I still needed to review fairness, calibration, applicant explanations and threshold selection, and add the random-forest comparison. Entries 16 to 21 record the later work. Methods, settings and all scores are in `reports/02_model_comparison/model_comparison.md` and its supporting CSV and metadata files.

#### Entry 16 (2 Nov): Random-forest benchmark

I added random forest to the existing comparison using the same training data, five stratified folds and seed 42. The starting settings are 300 trees, maximum depth 8, at least 20 rows per leaf, square-root feature sampling, bootstrap sampling and no class weighting. I fixed these before viewing the forest's scores. There was no tuning or threshold search.

The forest uses the same imputation, ratios and category encoding as the other tree models, without numeric scaling. Learned preprocessing is fitted within each training fold. Protected attributes remain outside the prediction inputs and are retained separately for auditing. The command did not load the final test split.

Mean ROC-AUC is 0.8336 and average precision is 0.6611, compared with 0.8257 and 0.6526 for logistic regression. At the provisional cutoff of 0.5, the forest detects 403 defaults and makes 114 false default flags. Logistic regression detects 564 and makes 246 false flags. The forest therefore detects 161 fewer defaults while making 132 fewer false flags. Its Brier score is 0.1390, compared with 0.1358 for logistic regression. Higher ranking scores alone do not establish better probability estimates or a better lending policy.

Random forest joins conventional boosting as a performance benchmark. The final model must still meet the intrinsic-interpretability constraint. The existing four models keep their original settings. Their validation predictions and fold assignments are checked against the previous comparison. The updated report includes all five models and paired ranking-score differences against both ensemble benchmarks. At this 2 November stage, I still needed to compare class weighting and the ratios, then review calibration, fairness and threshold selection. Entries 17 to 20 record the later comparisons; my final threshold remains open.

#### Entry 17 (2 Nov): Income-ratio comparison

I compared the existing logistic regression with both ratios against the same model without either. Raw income, debt and expenses remain in both variants. The models use the same five shuffled, stratified training-data folds, seed 42 and fixed, unweighted logistic settings. Each fold fits its own imputation and scaling. The final test split was not loaded.

The model has 47 transformed inputs with the ratios and 45 without them. Mean average precision is 0.6526 with ratios and 0.6430 without them, an increase of 0.0096. The with-ratios variant has higher average precision in all five folds. Mean ROC-AUC is 0.8257 and 0.8242 respectively; Brier score is 0.1358 and 0.1371.

At the provisional cutoff of 0.5, including both ratios detects 564 defaults and makes 246 false default flags. Removing them detects 558 defaults and makes 256 false flags. These are pooled held-out fold predictions from the training split. Fold differences describe this development comparison; they are not a significance test or an independent final evaluation.

This supports keeping both ratios for further logistic-regression development. The experiment tests them together and does not establish their separate contributions or their value for another model family. The command saves separate reports and predictions without replacing earlier results or saved models. At this 2 November stage, I still needed to compare class weighting and review calibration, fairness and explanations. Entries 18 to 21 record that later work; my final model and threshold remain open. The results are in `reports/03_income_ratios/ratio_ablation.md`. I can reproduce them with `python -m src.studies.compare_ratios`.

#### Entry 18 (9 Nov) Class weighting and first fairness check

The same five stratified folds compare unweighted and balanced logistic regression. Both variants keep the two income ratios and fit preprocessing within each fold. At 0.5, balanced weighting detected 928 defaults and produced 921 false flags. The unweighted model detected 564 defaults and produced 246 false flags.

Mean average precision was 0.6526 for unweighted and 0.6460 for balanced. Mean Brier score rose from 0.1358 to 0.1711 with weighting. The balanced model's mean score was 41.91%, against a 25.54% observed default rate. I kept the unweighted model as the reference for the next calibration and cutoff checks.

In the first fairness table, the unweighted false-positive rate was 8.76% for Female applicants and 5.18% for Male applicants. With balanced weighting the rates were 28.53% and 23.27%. The gap in false-positive rates grew from 3.59 to 5.26 percentage points, calculated before rounding. The gap in missed-default rates narrowed from 1.92 to 0.21 percentage points. I needed to review both error rates, their denominators and uncertainty at candidate cutoffs before selecting a policy. Entries 19 and 20 record those comparisons. [Class-weighting report](reports/04_class_weighting/class_weighting.md)

#### Entry 19 (9 Nov) Calibration and candidate cutoffs

The calibration review uses the 4,800 saved validation predictions. The balanced mean score was 41.91% against the 25.54% observed default rate. Its mean score exceeded the observed rate in all ten bins. The unweighted mean score was 25.53%, with deviations within individual bins.

At a common budget of 246 false flags, unweighted logistic regression at 0.5 detected 564 defaults. Balanced logistic regression detected 551 at a cutoff of 0.7380552996. Unweighted also detected more defaults at the 5% and 10% false-flag caps. I'm keeping unweighted and 0.5 as development references while I review the cutoff and group error trade-offs.

The overall false-positive rate was 6.88% for both variants at the reference budget. The rates for Female and Male applicants were 8.76% and 5.18% for unweighted, and 9.00% and 4.96% for balanced. The group tables include the counts used to calculate both error rates. Cutoffs and results come from the same development predictions. [Calibration, cutoffs and fairness](reports/05_calibration_cutoffs/calibration_and_cutoffs.md)

The worked example uses a fictional application and the saved unweighted logistic pipeline. The intercept and contributions reproduce its score of 58.45%. The draft notice illustrates how the prototype might explain a flag at 0.5. [Worked applicant example](reports/10_explanations/applicant_example.md)

#### Entry 20 (9 Nov) Fairness ranges and cutoff rationale

The audit now includes 95% ranges for each group's false-positive and missed-default rates, plus ranges for the Female minus Male gaps. At the unweighted 0.5 cutoff, the false-positive rates are 8.76% and 5.18%. The gap is 3.59 percentage points, with an approximate range of 1.92 to 5.29 points. The missed-default gap is −1.92 points, with a range of −7.47 to +3.65. The ranges describe uncertainty in the development counts with the saved scores and cutoffs held fixed. [Calibration, cutoffs and fairness](reports/05_calibration_cutoffs/calibration_and_cutoffs.md)

At the tighter 5% cap, the unweighted model flags 178 non-defaults and detects 476 defaults. At 0.5, it flags 246 non-defaults and detects 564 defaults. That catches 88 more defaults for 68 extra false flags. Moving from 0.5 to the 10% cap catches another 81 defaults and adds 111 false flags. The 0.5 cutoff provides a reference between the two alternatives for the prototype discussion.

Before I choose the prototype cutoff, I need to justify how many false flags are acceptable among applicants labelled non-defaulting. I'll then look for the cutoff that catches the most defaults within that budget. I'll review the group error rates and their ranges, and check how well the predicted scores match observed default rates. I'll select the cutoff using development data, then freeze the model and cutoff for the final test evaluation. The observed 6.88% false-positive rate at 0.5 is a comparison point. An acceptable budget still needs to be justified for the prototype.

The revised draft notice groups the related repayment-history terms and describes the overdrawn account and debt relative to income. Each reason can be traced to a positive contribution in the fictional example. [Worked applicant example](reports/10_explanations/applicant_example.md)

#### Entry 21 (16 Nov) Local applicant flow

The local Gradio app now accepts the 20 prediction inputs and loads `models/logistic_baseline.joblib`. The saved object contains the fitted feature preparation, imputation, encoding, scaling and logistic regression. Scoring a new record uses that object without fitting again or loading the data splits.

The app returns the estimated risk of default within 24 months and a flag at the provisional 50% cutoff. The technical view shows all 47 transformed input contributions and the intercept. They add to the log-odds score, which is converted to the displayed probability. The plain-English draft notice selects positive reasons for the same record and groups the related repayment-history terms.

The two fictional examples use the earlier worked application with £19,000 existing debt and a version with £5,000 debt. Their saved-model scores are 58.45% and 43.27%. Changing debt also changes the debt-to-income ratio, so both inputs contribute to the difference.

Blank savings and address tenure use the saved fitted medians, with a note explaining which value was supplied. The form checks required fields and rejects unsupported categories and inconsistent or invalid entries. The scoring code does not save the entered applicant record to project files.

This connects the development model to the approved local demonstration route. Logistic regression and 0.5 remain provisional while I await tutor feedback on 18 November. I still need to justify the final model and cutoff, decide what further fairness work is appropriate, freeze those choices and evaluate the reserved test set. At this point I also needed a documented example of an applicant the system handles badly. **Later update on 16 November:** I prepared the development failure example recorded in Entry 23. I will review it again after fixing the final model and cutoff.

#### Entry 22 (16 Nov) Supported loan terms

The data dictionary lists 12, 24, 36, 48, 60 and 72 months. The form now offers those six terms and shared preprocessing rejects unsupported terms during fitting and scoring. Existing saved-model predictions are exactly unchanged on all 4,800 development rows, and the model artifact is unchanged. Earlier metadata source hashes remain the provenance of those earlier runs. The local test suite now passes all 100 checks, including the input-domain checks and failure reconstruction.

#### Entry 23 (16 Nov) Development failure example

APP-004069 is the held-out false flag closest to 0.5, selected by score with ID breaking ties. Its recorded outcome is no default within 24 months. Reconstructing fold 2 fits on the other 3,840 records and reproduces its saved risk of 50.008478%. Its intercept and 47 contributions reproduce that score. This deliberately chosen boundary error is not a representative sample.

The saved app model scores it at 51.017036%, but that model was fitted on all development rows, including this record. The report keeps the app illustration separate from the held-out error evidence. The reproduction command reads development data and existing outputs without loading the reserved test split or replacing the saved model. Final cutoff, fairness response and model selection remain open for feedback on 18 November. See `reports/11_failure_case/failure_case.md`.


---

#### Entry 24 (19 Nov): SHAP in the live app

My informal feedback asked for LIME or SHAP values in the live app. I chose SHAP because its LinearExplainer supports the existing logistic model. I kept the exact coefficient calculation alongside it so I can distinguish how the score is calculated from how its difference from a reference is attributed. Adding SHAP does not require a different model or change the saved model's probabilities.

I built the reference from the means of all 47 transformed columns across the 4,800 development records. The saved JSON contains those means, feature names and model provenance, rather than applicant rows. Scoring uses this saved reference without reading either data split or fitting a model. The reference is checked against the saved model and feature order.

Each SHAP value is a contribution relative to that reference. Its baseline plus all values reconstructs the log-odds score; the units are not percentage points. The baseline is expected log-odds, so converting it to a probability does not generally give the average predicted probability. The existing intercept plus coefficient terms reconstructs the same score from a different starting point.

I use the independent-feature assumption and show its limitation: inputs and derived ratios can be dependent. Combining terms into 19 reason groups preserves their total, but does not establish original-input SHAP values or causal effects. The background and interpretation need to remain explicit in the report and demonstration. [SHAP documentation](https://shap.readthedocs.io/en/stable/generated/shap.LinearExplainer.html) · [Project explanation report](reports/10_explanations/shap_explanations.md)

#### Entry 25 (19 Nov): Lower-false-flag candidate

I used the existing held-out development predictions to compare the 50% reference against a candidate with at most a 5% false-positive rate among applicants labelled non-defaulting. I chose this allowance for an initial discussion of the feedback; it has not been specified or endorsed by my tutor. The resulting exact cutoff is 0.5575354620, displayed as approximately 55.75% in the app.

At this candidate, false flags fall from 246 to 178, detected defaults fall from 564 to 476, and missed defaults rise from 662 to 750. Overall FPR falls from 6.88% to 4.98% and default recall falls from 46.00% to 38.83%. The Female minus Male FPR gap rises from 3.59 to 3.85 percentage points. Both fewer false flags and more missed defaults need to be considered; this change does not improve the underlying probabilities or establish a fairer policy.

The app uses this candidate by default and retains the 50% reference for comparison. The policy JSON records its exact cutoff, development evidence and saved-model hash. The scoring helper retains its explicit 0.5 reference default for existing analyses; the app passes the selected cutoff. APP-004069 is no longer flagged under the higher candidate, so I keep its historical error demonstration at 50% rather than presenting it as an error under the new default.

The cutoff was selected and measured on the same development predictions. I have not used the reserved test split to choose it. I will discuss the acceptable false-flag allowance, missed defaults, group errors and proposed review route during formal feedback on Monday 23 November before fixing the final policy. [False-flag review](reports/06_false_flags/false_flag_review.md)


#### Entry 26 (19 Nov): LIME alongside SHAP

I added LIME to compare a different explanation method for the same saved logistic model and applicant inputs. It fits a local linear surrogate to class-1 probabilities on synthetic perturbations of the same 47 transformed inputs used by SHAP. I keep all 47 surrogate terms before grouping them into the same 19 reason groups. The live view uses seed 42 and 5,000 neighbours. The saved comparison examines seeds 42 to 46 for the selected examples.

The LIME reference holds aggregate statistics from all 4,800 transformed development records, with feature names and model provenance. The live app validates it against the saved model. It does not read training or test CSVs or refit the credit predictor or preprocessing. LIME does fit a separate explanatory surrogate for the application; that fit does not change the saved logistic model.

LIME weights are surrogate coefficients. I multiply them by the application's interpretable feature values to obtain the contributions that sum with the surrogate intercept to its local estimate. That estimate may differ from the credit model's actual risk, so I show its approximation error. The weighted neighbourhood R² is measured on the same synthetic points used to fit the surrogate, not on an independent set of applicants.

The existing SHAP explanation reconstructs log-odds relative to a fixed reference. LIME approximates probability in a local synthetic neighbourhood. I compare their main positive reason groups, directions and sensitivity to seed, rather than comparing their numeric magnitudes directly. Their different reference points can produce different rankings without either changing the credit model's prediction.

Independent sampling can violate the relationships among one-hot columns or between ratios and the raw inputs used to construct them. The perturbations are a way to inspect the transformed model, not valid loan applications or causal interventions. I retain SHAP for the applicant notice and show LIME separately for comparison. The five-seed check on selected examples does not establish stability for every applicant. [LIME documentation](https://lime-ml.readthedocs.io/en/latest/lime.html) · [Explanation comparison](reports/10_explanations/explanation_comparison.md)

#### Entry 27 (20 Nov): Why I started with a 0.5 cutoff

My tutor asked why I used 0.5. I started there so I could compare the models using the same initial decision rule. In my code, a predicted default risk of 50% or more triggers a flag. The 50% refers to that application's estimated risk, not the model's accuracy. It is a standard starting cutoff for binary classification. [Scikit-learn threshold guidance](https://scikit-learn.org/stable/modules/classification_threshold.html)

I had not calculated the costs of false flags and missed defaults when I chose the starting cutoff. I kept it provisional while I examined the held-out development predictions. A common starting rule gave me a reference, but I had not shown that it was the best cutoff for the lending scenario.

I later tried a 5% false-positive allowance among observed non-defaults. This gave a candidate cutoff of about 55.75%, with 178 false flags and 750 missed defaults, compared with 246 and 662 at 50%. The reduction of 68 false flags therefore comes with 88 additional missed defaults. The Female minus Male FPR gap also rises from 3.59 to 3.85 percentage points.

The app currently starts with that higher candidate and keeps 50% available for comparison. The 5% allowance is still a discussion target, rather than a tutor-specified limit or one derived from a lending-cost calculation. At the formal feedback session on Monday 23 November, I will discuss the acceptable error balance and whether flags should lead to review or decline. I will fix the model and cutoff before evaluating the reserved test set. The explanation and error counts are in the [false-flag review](reports/06_false_flags/false_flag_review.md).

#### Entry 28 (20 Nov): Selecting SHAP for the app

I compared SHAP and LIME before choosing the explanation method for the app. For the saved logistic model, SHAP's reference value plus all 47 transformed-feature values reconstructs the log-odds score exactly, within numerical precision. I can trace the applicant notice to its largest positive grouped SHAP values while keeping the complete calculation available in the technical view.

For the fictional flagged example, the actual model risk is 58.4521%. LIME's local probability approximation ranges from 52.0078% to 55.3975% across seeds 42 to 46, and its leading positive reason groups vary. The three deliberately chosen examples do not establish how every application will behave. SHAP explains log-odds relative to a fixed reference, while this LIME setup approximates probability using a fitted local surrogate. The numerical contributions therefore have different units and starting points. I have treated the comparison as evidence for this model and setup, rather than proof that one method is always better.

I selected SHAP for the live interface and applicant notice. The app no longer runs LIME or displays its local approximation. I kept the LIME source, saved reference, tests, report, supporting CSVs and earlier screenshots so the comparison can still be inspected and reproduced. Ordinary app scoring uses the saved model and SHAP reference without fitting a local surrogate or reading either data split. [Explanation choice](reports/10_explanations/explanation_selection.md) · [Comparison evidence](reports/10_explanations/explanation_comparison.md)

Selecting SHAP does not improve the model's predicted probabilities or resolve its false flags and group errors. The independent-feature and reason-grouping limitations still apply. The model and cutoff remain provisional pending their separate justification and feedback, and I have not used the reserved test split to make this explanation choice.

#### Entry 29 (20 Nov): Further cutoff and review options

I compared higher cutoffs using the saved development predictions. At the current 55.75% candidate there are 178 false flags and 750 missed defaults. At 60%, those counts become 123 and 802; at 65%, they become 84 and 879. Raising the cutoff therefore reduces false flags while missing more observed defaults. I have not chosen a final cutoff just to minimise one error count. [Cutoff options](reports/07_cutoff_options/threshold_options.md)

I compared model-specific cutoffs at the same development allowance of 178 false flags. Logistic regression detects 476 defaults, random forest 483 and histogram gradient boosting 546. This makes boosting useful comparison evidence, but it remains a benchmark under the intrinsic-interpretability constraint. The cutoffs were selected and counted on the same development predictions, so these results are exploratory rather than independent final estimates.

I retained group results for all five audit attributes and described possible review bands. The bands show retrospective workload and recorded outcomes. They do not show how a reviewer would decide a case or establish that review would correct the model's errors. I will discuss the acceptable false-flag allowance, extra missed defaults, group differences and review route at formal feedback on Monday 23 November. The existing app policy stays provisional.

#### Entry 30 (20 Nov): Nested logistic study

Before the new fits, I recorded a six-candidate search: C values of 0.1, 1 and 10, each with either the existing features or two additional log1p income-ratio terms. The added terms allow a diminishing relationship with log-odds while retaining the original inputs and an additive logistic model. I used five outer folds and three inner folds. Each fit learned its own imputation and scaling. The inner comparison chose settings and a cutoff using the existing 5% prototype allowance; the outer fold assessed them without changing the cutoff using its outcomes. [Study protocol](reports/07_cutoff_options/false_flag_study_protocol.json)

The fixed C=1 comparator with inner-selected cutoffs produced 175 false flags, detected 474 defaults and missed 752. The selected-settings strategy produced 176 false flags, detected 475 defaults and missed 751. One extra detected default came with one extra false flag, giving little reason to replace the current model from this experiment. These counts use fold-specific inner-selected cutoffs, not one new universal app cutoff. [Nested logistic study](reports/08_nested_logistic/tuning_logistic_policy.md)

An inner allowance did not guarantee the same rate on the outer fold: both strategies exceeded 5% FPR in folds 1 and 5. Earlier exploration used the same development sample, so I treat this as further development evidence. I have not saved a tuned replacement model or changed the live cutoff or SHAP reference. The final model, error allowance and common cutoff still need justification before the reserved test evaluation.

#### Entry 31 (20 Nov): Savings transformation and missing-value flags

I tested four declared logistic versions with C fixed at 1: the baseline, log-transformed savings, two missing-value flags, and both changes together. The log version replaces the raw numeric savings term after account-holder median imputation in GBP. The flags record missing savings and address history before filling values, so genuine zeros remain distinct from missing data. All other inputs and the protected-attribute exclusions stay the same. [Protocol](reports/09_savings_features/savings_study_protocol.json)

I used the same five outer folds and three inner folds as the preceding study. Each variant's inner scores set cutoffs for a primary 5% false-positive allowance and a stricter 2.5% illustration. I fitted each outer variant once and applied both cutoffs unchanged to its validation scores. All four versions are reported; this study does not choose a winner using outer outcomes and then claim that choice was independently validated.

At the primary allowance, the baseline produced 175 false flags and detected 474 defaults. Log savings produced 169 false flags and detected 473 defaults: six fewer false flags, with one extra missed default. Missingness flags produced 175 false flags and detected 475 defaults. Combining the changes produced 170 false flags and detected 469 defaults. These results use fold-specific inner-selected cutoffs, not the app's single 55.75% candidate. [Full comparison](reports/09_savings_features/savings_feature_comparison.md)

At the stricter allowance, the baseline produced 83 false flags and detected 340 defaults. Every changed version had at least as many false flags and detected no more defaults. All three alternatives had lower pooled average precision and higher Brier scores than the baseline. The small primary changes therefore do not establish a consistent improvement across the two allowances and probability metrics. I kept the existing live model, app cutoff and SHAP reference.

I retained paired fold differences, calibration and results across all five audit attributes. The allowances remain discussion targets, and inner error caps do not guarantee outer or future rates. This is further development work informed by earlier exploration of the same sample. The final model, acceptable error balance and common cutoff remain open before the reserved test evaluation.


#### Entry 32 (21 Nov): Separate neural-network benchmark

I reviewed the separate neural-network experiment run on 20 November. Its source, fixed protocol and results are under `experiments/neural_network/`. The network has one hidden layer with eight tanh units and 393 fitted weights and biases. I used the declared L-BFGS settings and training seeds 42, 43 and 44, without choosing the best seed or combining their probabilities. [Experiment](experiments/neural_network/README.md)

All five series used the same five outer and three inner folds: the original logistic comparator, the established histogram gradient boosting and the three network seeds. Each series chose its own cutoffs on inner held-out scores at the 5% and 2.5% discussion allowances, then applied them unchanged after refitting on the outer training rows. All 100 fits completed without convergence warnings. Each seed assessed the same 4,800 development applications; the three runs are not 14,400 independent observations.

At the primary allowance, logistic regression made 175 false flags and detected 474 defaults, while boosting made 161 false flags and detected 505. Network seeds 42, 43 and 44 made 106, 95 and 94 false flags and detected 260, 250 and 286 defaults respectively. The network's lower false-flag counts came with substantially more missed defaults. Its pooled average precision ranged from 0.5646 to 0.5780, compared with 0.6498 for logistic regression and 0.6748 for boosting. Its Brier scores were also worse. [Full results](experiments/neural_network/results/report.md)

This fixed network did not establish an improvement worth replacing the live model. The result applies to the declared architecture and settings, rather than all neural networks. Boosting remains a benchmark under my intrinsic-interpretability constraint. I retained the live logistic model, SHAP reference and provisional 55.75% cutoff. A future neural deployment would require a separate design justification and compatible explanation and notice checks.

I retained both allowance scenarios, paired fold changes, training-seed variation, calibration and group errors across all five audit attributes. These are further development findings informed by earlier use of the same sample. Neither an inner allowance nor convergence guarantees future predictive performance. The reserved final evaluation remains separate, after the final choices are fixed.

#### Entry 33 (21 Nov): Neural tuning, calibration and additive EBM

I followed the fixed-network results with a limited study declared before the new fits: four or eight tanh units, each with alpha=1 or alpha=10; separate sigmoid calibration of the fixed eight-unit network; an additive Explainable Boosting Machine; and fixed-model learning curves. I retained the existing inputs, protected-attribute exclusions and five outer/three inner folds. [Protocol](experiments/neural_followup/protocol.json)

Within each outer training fold, I selected one neural configuration using mean detected defaults across all three seeds at the primary 5% inner allowance. Ties used fewer mean false flags, higher mean average precision, fewer units and then stronger regularisation. Every outer fold selected four units with alpha=10. Each seed retained its own inner-selected cutoffs for both allowances. The sigmoid comparison wrapped the full input pipeline within each inner fitting partition, with three further calibration folds and a full-partition refit. This avoided fitting the calibrator on its own evaluation outcomes.

All 570 actual base-model fits and 570 preprocessing fits completed without convergence warnings. Calibration's internal clones are included in these counts. The numerical stopping limits were fixed at 5,000 iterations and 100,000 function evaluations before fitting so smaller calibration and learning-curve subsets had room to converge. I retained the original tolerance and solver. This did not assume that longer training would improve generalisation.

At the primary allowance, the tuned network detected 510–525 defaults with 167–177 false flags across seeds, versus 474 and 175 for logistic regression. Its mean pooled average precision was 0.6797, compared with 0.6498 for logistic regression and 0.6748 for histogram gradient boosting. The additive EBM detected 524 defaults with 179 false flags and average precision 0.6786. Its additivity applies to the 47 transformed inputs, including the ratios; there were no interaction terms. [Results and supporting records](experiments/neural_followup/results/report.md)

Calibrating the fixed network improved its mean Brier score from 0.1680 to 0.1543, but its mean pooled average precision was 0.5609. Calibration therefore did not match the tuned network's ranking or probability-error results. The fixed network's learning curves showed a large training–validation gap, assessed using predictive metrics rather than its penalised training loss. The curves did not measure the tuned network's training–validation gap.

I retained every seed, both allowance scenarios, group errors for all five audit attributes, calibration bins, paired fold differences and fitting-row fingerprints. The Female minus Male FPR gap at the primary allowance was 1.21–1.97 percentage points across tuned seeds, versus 3.56 for the nested logistic comparator. These descriptive differences do not prove fairness, and some groups remain small. Inner caps can be exceeded on outer rows or future applicants. Previous work used the same development sample, so this is further development evidence.

I kept the live logistic model, provisional cutoff and SHAP reference. The conventional neural network remains a benchmark under my intrinsic-interpretability constraint. Deploying either alternative would need a separately justified choice and compatible explanation and notice checks. Final model and policy choices remain open for feedback before the reserved final evaluation. No replacement fitted model was saved.

#### Entry 34 (21 Nov): Reorganised the source and report folders

I grouped the 19 source modules into four subpackages so related code is easier to find: `src/core/` for settings, preparation and the split; `src/model/` for baseline training, applicant scoring and the app policy; `src/explain/` for SHAP and LIME; and `src/studies/` for the comparisons, reviews and failure case. Commands now name the subpackage, for example `python -m src.studies.compare_models`. The 68 report files moved into one numbered folder per study, from `reports/01_baseline/` to `reports/11_failure_case/`, and each chart moved into its study's `figures/` subfolder. The `.gitattributes` exceptions moved with the charts, so Git still stores them directly.

The saved models were pickled when `ApplicationFeatures` lived in `src/preprocessing.py`. That file remains as a compatibility alias, and the class keeps its recorded module name. Both model files therefore load unchanged, and their SHA-256 values, the SHAP and LIME references and the app policy remain valid. Retraining and saving the models would allow the alias to be removed.

The move changed imports, paths, commands and links only. The saved models, data splits, predictions and results are unchanged, and all 267 tests passed afterwards. Metadata from earlier runs still records the paths in use at the time. Updating the commands and links inside `threshold_options.md` and `savings_feature_comparison.md` means their recorded output hashes no longer match; rerunning either study regenerates the report and its metadata together. The other 43 recorded output hashes still match.

#### Entry 35 (22 Nov): Errors across all five audit groups and application segments

My fairness checks had concentrated on sex, which I chose as the primary audit attribute in Entry 10. The brief also asks me to tell the board where the system should not be trusted, so I reviewed errors for all five audit attributes and five application inputs. I used the outer held-out predictions already saved by the 21 November follow-up for logistic regression, the EBM and gradient boosting. No model was fitted, the app is unchanged and the reserved test split stayed unread. [Group and segment errors](reports/12_group_errors/group_errors.md)

At the 5% allowance, the largest gap is by housing status rather than sex. Logistic regression falsely flags 9.4% of non-defaulting renters against 1.6% of non-defaulting mortgage holders. It misses 51.5% of defaulting renters but 83.5% of defaulting mortgage holders, so the errors run in opposite directions. Renters' development default rate is 36.4%, against 12.9% for mortgage holders. The EBM narrows the Female minus Male FPR gap from 3.56 to 2.56 points, but widens the renter and mortgage-holder gap from 7.73 to 8.28 points. It also misses 17.4 points more of the defaults among applicants aged 55–64 than among those aged 35–44. More than 10% of non-defaulting unemployed (20.5%), zero-hours (16.3%) and past-delay (12.6%) applicants are falsely flagged. Applicants up to 10 points either side of the cutoff have observed default rates of 49.3% below it and 61.3% above it.

Housing status is not a model input, and these gaps largely follow different default rates. When groups default at different rates, equal error rates and equally calibrated scores cannot generally hold at the same time, so I need to decide which errors matter most rather than expect to remove every gap. Fairness alone does not decide between logistic regression and the EBM. The results near the cutoff support sending close decisions to a person. The intervals hold the saved scores and cutoffs fixed and are not adjusted for multiple comparisons, some groups are small, and these remain development results.

#### Entry 36 (22 Nov): Ordinal encoding comparison

The brief asks me to justify how I encode two genuinely ordinal categories and a level that sits outside its own scale. The data dictionary describes credit history as ordinal and current-account status as ordinal with a No account level that is not on the scale. I had argued for one-hot encoding in Entry 12 without testing the ordinal alternative.

I compared the one-hot baseline with ordered scores for current-account status, credit history and both. I took each scale's order from the category meanings and fixed it in the protocol before fitting. Each off-scale level, No account and No credits taken, gets score 0 and its own flag, so it is not forced onto the scale. The study uses the same five outer and three inner folds and the same two allowances as the savings study. [Ordinal encoding comparison](reports/13_ordinal_encoding/ordinal_encoding_comparison.md) · [Study protocol](reports/13_ordinal_encoding/ordinal_study_protocol.json)

The baseline reproduced the nested logistic result of 175 false flags and 474 detected defaults. Making both categories ordinal gave 164 false flags and 478 detected defaults at the 5% allowance, but 84 and 334 at 2.5%, against 83 and 340 for the baseline. Average precision barely changed. Credit history's default rates rise in very unequal steps, from +3.7 to +30.3 points between adjacent levels, which the ordinal version would treat as equal. No account has the lowest default rate of the current-account levels, so placing it at the bottom of the balance scale would misplace it. I'm keeping one-hot encoding, which gives each level its own effect, with the off-scale levels kept distinct.

#### Entry 37 (22 Nov): Suggested changes and a review route in the applicant notice

The brief asks for the notice an applicant would actually receive when declined. Listing the reasons alone does not tell the applicant what they could do or how to challenge the decision. I added two parts to the notice for flagged applications: what could change the result, and a line saying they can ask a member of staff to review the decision and tell us if any information is wrong.

Each suggestion re-scores the application through the saved pipeline with one input changed and everything else held fixed. I only use inputs an applicant could change when reapplying: the requested amount, the loan term, existing debt and adding a guarantor. Recorded history and the audit attributes are never suggested. Amounts are found by bisection, rounded down to a whole £100 and re-scored before they are shown. The search only calls the model's predicted probability, so it would also work for the EBM. The saved model, SHAP reference and app policy are unchanged, and new tests check that every suggestion brings the score below the cutoff and that one more £100 would not.

At the 55.75% candidate, the flagged example would fall below the cutoff with a loan of £10,700 or less, a 60-month term, existing debt of £16,400 or less, or a guarantor. The suggestions describe the model's calculation, not a promise of approval, and they cover single changes rather than combinations. They also show that the model scores a longer term as lower risk, possibly because the monthly cost is lower, so I need to be able to explain that pattern. The review line fits either a decline or a referral policy until I decide what a flag means.

#### Entry 38 (22 Nov): Affordability ratio and monotone EBM

The brief names affordability ratios as feature engineering to justify. My two ratios compare existing debt and expenses with income, but neither includes the loan being applied for. When I checked the EBM's learned curves, I also found that its loan-amount effect changed direction about 40 times across its bins, which would be hard to defend in an applicant's explanation. I tested both problems in one study with six prespecified series, fixing the plan before fitting. [Experiment](experiments/affordability_monotone/README.md) · [Results](experiments/affordability_monotone/results/report.md)

The new ratio is the loan's monthly principal repayment (amount ÷ term) as a share of monthly gross income. No interest rate is supplied, so it understates the real repayment. For the monotone EBM, I applied interpret's `monotonize` after fitting, as the library recommends. Risk may only rise with late payments, existing debt, both existing ratios, monthly expenses, loan amount and the new ratio, and may only fall with income and savings. Loan term, tenure and the categories stay free because their direction is not clear from their meaning. Both baselines reproduced the earlier nested results exactly: 175 false flags and 474 detected defaults for logistic regression, and 179 and 524 for the EBM.

The ratio gave logistic regression 8 fewer false flags and 11 more detected defaults at the 5% allowance, a slightly better Brier score and slightly smaller sex and housing gaps, but almost no change at 2.5%. For the EBM, the changes were within a few applicants at both allowances. Monotone constraints removed every direction change in the constrained terms while changing errors by no more than 5 applicants and average precision by 0.0023. The EBM with both changes gave 181 false flags and 523 detected defaults at 5%, and 85 and 404 at 2.5%, matching the unconstrained EBM. Its Female minus Male FPR gap was 3.02 points, against 2.56 for the unconstrained EBM and 3.56 for the logistic baseline; all three intervals overlap.

The ratio also explains a pattern I needed to justify. With it present, the loan-term effect shrinks from −0.366 to −0.121 in logistic regression and from −1.156 to −0.447 in the EBM, and the loan-amount effect falls close to zero in both. Much of what looked like a longer term lowering risk is the smaller monthly repayment it brings, which the ratio now measures directly. My leading candidate for the final model is the EBM with the affordability ratio and monotone constraints: it keeps the EBM's error results, every constrained effect moves in a defensible direction, and it includes the loan in affordability. I will confirm the choice after formal feedback and before evaluating the reserved test split.

#### Entry 39 (23 Nov): Formal feedback and selecting the final model

Formal feedback on 23 November said the results support considering the EBM, but that I needed to explain why I preferred the monotone version when the unconstrained EBM with the ratio caught the same 523 defaults with five fewer false flags at the 5% allowance. It also asked me to simplify the applicant notice, explain the practical consequences of the cutoff, base the fairness analysis on the selected model with its limitations, keep software testing separate from predictive performance, and make the app and documentation consistent with the selected model.

I selected the additive EBM with the repayment-to-income ratio and monotone constraints. I stated my constraint as a test the saved model has to pass: every prediction is an intercept plus one contribution per input with no interaction terms; the nine listed inputs move risk in one stated direction only; and the contributions reproduce the score exactly. The saved model has 48 single-input terms and none of the constrained terms changes direction. [Final model and cutoff](reports/14_final_model/final_model.md)

On the trade-off: at 2.5% the constrained version made one fewer false flag than the unconstrained one, and fold by fold the difference at 5% ranged from one fewer to three more false flags, with identical detected defaults at both allowances. That gap is within the variation between folds. The constraint has a small but consistent cost in ranking, with average precision 0.0044 lower on average and lower in all five folds. In return, no constrained effect changes direction; without the constraint, the curve for monthly expenses changed direction 74 times and the curve for loan amount 32 times, so an applicant could be told that borrowing less or spending less raised their risk. When two models are within fold-to-fold variation, I prefer the one whose logic can be stated as rules.

I kept the earlier cutoff rule: flag no more than 5% of development non-defaulters in the held-out predictions. For this model that gives a cutoff of 0.5500, with 511 defaults caught, 178 false flags and 715 missed defaults. Logistic regression's candidate, chosen by the same rule, caught 476 with the same 178 false flags. The 178 false flags are people who would have repaid; together they asked for £1,403,400 and would lose access to that credit. The 715 missed defaults borrowed £7,741,600, which the lender would partly lose and the applicants could not manage. Compared with a 50% cutoff, mine declines 52 fewer people who would repay and misses 68 more defaults. I weight false flags more because a wrongful decline falls on someone who did nothing wrong and is the decision the firm must explain.

For the selected model at its final cutoff, renters are declined at 25.7% against 3.5% for mortgage holders, and wrongly declined at 9.8% against 1.5% of their non-defaulters. Women are wrongly declined at 6.5% against 3.6% for men, a gap of 2.95 points (1.52 to 4.43). I prioritise the false-positive rate because it measures wrongful declines. The under-25, over-65 and widowed groups are small, the intervals hold the scores and cutoff fixed, the cutoff was chosen on the same predictions, and the synthetic data may carry its own bias. I have not yet checked which inputs act as proxies for the audit attributes.

The held-out scores reproduce the nested study's saved outer predictions for this model to within 2.2e-16, which confirms the training script uses the same preparation, folds and settings. The 1,200 reserved test records are still unused.

#### Entry 40 (23 Nov): Explanations and notice for the selected model

The EBM explains itself. Its technical explanation states the output scale (log-odds of default within two years, converted to a probability), the baseline and every input's contribution. The baseline is the model's intercept, which is the score of an average development applicant because each input's contributions average exactly zero across the 4,800 development records. Because the model is additive, the contributions are also its SHAP values against that average applicant. The app checks that the baseline plus the contributions reproduces the model's score before showing anything, and states that the contributions describe the model's calculation, not causes of default.

I rewrote the applicant notice to follow the guidance. It gives the decision first in plain words, then up to three reasons in everyday language, with no scores, probabilities or field names. It then says how to correct wrong information, how to ask a member of staff to review the decision and which single changes would have been enough for approval, each checked by re-scoring the application. A test checks the notice for percentages, technical words and raw field names.

To report only stable reasons, I refitted the model with four other seeds and compared their reasons. For the 687 development applicants the saved model declines, the first reason was the same under every seed for 98.1%, the full set for 87.5%, and 95.7% of individual reasons were in every version's top three. The app now lists a reason only if all five versions agree on it. The decision itself was the same under every seed for 98.4% of development applicants. [Reason stability](reports/15_explanation_stability/explanation_stability.md)

The two fictional examples now come from the selected model: the declined example scores 59.16% and the approved example, with £5,000 instead of £19,000 of existing debt, scores 42.01%. The earlier logistic examples, notice and failure case remain as evidence for that stage. The test suite now has 310 checks; they verify the software's behaviour, while model performance comes from the held-out results and, at the end, the reserved test split.

#### Entry 41 (23 Nov): Proxy check and my fairness response

The guidance asks me to check for proxy features and, if I mitigate, to show fairness and performance before and after. I fixed the plan before refitting anything, including the rule for which input I would remove and the test it had to pass to be adopted. Before writing the plan I had looked once, informally, at how strongly single inputs were associated with sex and with renting, and the protocol says so. [Proxy check and fairness response](reports/16_proxy_fairness/proxy_fairness.md) · [Protocol](reports/16_proxy_fairness/proxy_fairness_protocol.json)

Leaving the audit attributes out of the model does not hide them. Together the inputs identify housing status with a held-out AUC of 0.88, age with 0.78 and residency status with 0.75, but sex with only 0.56. The strongest single proxy for housing is expenses compared with income (0.76); for age and residency it is time in the current job. Because the EBM is additive, I could split the score gaps exactly. Among applicants who repaid, renters score 0.91 log-odds higher than mortgage holders on average, and 88% of that comes from expenses compared with income and 15% from income. Renters who repaid declared outgoings at a median of 82% of their monthly income, against 57% for mortgage holders. The gap between women and men is much smaller, 0.18 log-odds, and comes mainly from income and outgoings.

The model does not overstate renters' or women's risk: predicted and observed default rates are 35.6% and 36.4% for renters, and 27.0% and 27.2% for women. The gaps follow from different default rates, which is why equal false-positive rates and calibration cannot both hold here.

I tested three responses on the same folds and cutoff rule. Removing years at the current address, the strongest housing proxy I could justify removing, moved the housing gap by only 0.15 points (8.31 to 8.16) and widened the sex gap (2.95 to 3.29). It failed my adoption test, so I kept the selected model. Separate cutoffs by sex would close that gap and even catch 13 more defaults, but deciding by sex is direct discrimination under the Equality Act 2010, so I rejected it in the plan. Separate cutoffs by housing would close the housing gap, but would catch 46 fewer defaults, approve 103 more renters who go on to default and raise false flags among mortgage holders from 18 to 61.

My response is to keep one model and one cutoff for everyone, and to keep income and outgoings because the lender must assess affordability. Declines within 10 points of the cutoff, and declines of unemployed and zero-hours applicants, should go to a person before the applicant is told. In the development data that is 351 of 689 declines, and it includes 119 of the 178 false flags. The reviewer should confirm declared outgoings with the applicant, because that one self-declared input drives most of the housing gap. I would monitor decline rates by sex and housing status every month and false-positive rates as outcomes arrive, and review the model if either gap goes above the top of its development range (4.4 points for sex and 10.0 for housing). This makes it less likely that a wrongful decline reaches an applicant without a person checking it. It does not remove the gaps, and I have no reviewer outcomes to measure its effect. The saved model, its cutoff and the app are unchanged, and the reserved test split is still unused.

#### Entry 42 (23 Nov): Notes in the code

Before my tutor reviews the code, I made sure every file has an opening note and every function and class has a description, and I added notes explaining why each step is done, especially in the preparation, cross-validation, model-selection and cutoff code. This covers all 70 code files, including the 27 test files, where each test now says what it checks; 579 of 579 functions and classes are described. I also trimmed the one note that was too long. I checked that only comments and docstrings changed by comparing each file's parsed code, with comments and docstrings removed, before and after. The one exception is the final-model report wording, which still said the proxy check was to do; I updated it to point to Entry 41 and edited the saved report to match, without retraining the model. Several saved results record a fingerprint of the source files used when they ran, so those fingerprints now describe the files as they were at the time rather than the annotated versions. On 24 November I rewrote every note in my own voice, so each says what that part of the code is for, for example "I check no applicant appears in both files" or "This gives me the unfitted pipeline", rather than reading as an instruction. All 321 tests pass.
