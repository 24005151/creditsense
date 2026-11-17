# Decision log

Updated 16 November 2026. Entry dates show when decisions were first recorded. Later status notes are dated separately. Entries 12 to 14 cover the first baseline; Entries 15 and 16 record the initial model-family comparisons. Entry 17 records the income-ratio comparison. Entry 18 covers class weighting and the first fairness check by sex. Entry 19 records the calibration and cutoff review. Entry 20 adds the fairness ranges and cutoff rationale. Entry 21 records the local applicant flow. Entries 22 and 23 record the supported loan terms and the held-out failure example.

Current status on 16 November. The local app uses the saved logistic pipeline and produces a score, provisional flag, technical calculation and draft applicant notice. The model and 50% cutoff remain development references pending tutor feedback on 18 November. Final selection, any further fairness action and the reserved test evaluation remain open.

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

### Still to decide

* **Categorical alternatives:** the baseline one-hot encodes categories and keeps No account and No credits taken distinct. I still need to compare justified ordinal alternatives before treating the baseline as a final selection.
* **Missingness indicators:** I still need to compare these with the implemented account-holder savings median and address-history median.
* **Final ratio choice:** the joint comparison on 2 November supports retaining both for the current logistic model. Their separate contributions and their value for other model families have not been tested; final feature selection remains open.
* **Scaling alternatives:** the logistic baseline uses StandardScaler after imputation. A savings transform remains untested; tree models do not need numeric scaling for threshold splits.
* **Protected attributes in training:** the implemented baseline excludes the five dictionary-marked attributes and keeps separate audit columns. Inclusion remains a possible explicit comparison; exclusion does not eliminate proxy discrimination.
* **Class imbalance:** the completed weighting and calibration comparisons support keeping unweighted logistic regression as my development reference. My final cutoff remains open.
* **Fairness:** the group tables include uncertainty ranges at all three candidate budgets. I'll review the size of the group gaps and discuss which errors matter for the prototype before deciding on mitigation.
* **Git LFS for future artifacts:** the 3.5 KB baseline model is stored directly in Git using a file-specific attribute exception. I'll review the need for LFS if I add larger models or figures.
* **Binning:** I still need to decide whether to bin continuous variables or leave them raw.
* **Decision threshold:** I'll justify an acceptable overall false-flag budget and check the group error trade-offs before fixing the prototype cutoff. The 0.5 cutoff is the current development reference.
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

I'm using Python 3.12 (installed through Anaconda), with a standard `.venv` virtual environment created from it. This remains the environment for the tutor-approved local Gradio app. On 28 October I checked that the installed runtime packages match `requirements.txt`, including scikit-learn 1.7.2 and Gradio 6.27.0. I also need to run the EDA notebook in this environment rather than Anaconda's base kernel.

---

#### Entry 5 (11 Oct): First deployment attempt

When I tried to deploy, the standard Gradio SDK appeared to require payment on my account. I reported this and Dr Kovvuri suggested trying a static Space with Gradio-Lite instead. The subsequent attempts are recorded in `notes/deployment_log.md`.

---

#### Entry 6 (20 Oct): Change of deployment route

The deployment route changed after three attempts: the standard Gradio SDK appeared to require payment, Gradio-Lite did not work, and ZeroGPU required PRO during setup. Dr Kovvuri confirmed that I can run the app locally and that this is marked the same as a hosted Space. Local Gradio is now the agreed route, rather than a backup.

The README gives local setup and launch instructions. I need to retain my tutor's original confirmation with the assessment evidence and prepare a screen recording as a demonstration backup.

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

Logistic regression and a suitably small tree remain candidates under the intrinsic-interpretability constraint. Conventional boosting is the performance benchmark. The saved comparison tree is refitted on all training rows and has eight leaves; the rules include its imputation values and distinguish training leaf probabilities from held-out results. At this 1 November stage, I still needed to review fairness, calibration, applicant explanations and threshold selection, and add the random-forest comparison. Entries 16 to 21 record the later work. Methods, settings and all scores are in `reports/model_comparison.md` and its supporting CSV and metadata files.

#### Entry 16 (2 Nov): Random-forest benchmark

I added random forest to the existing comparison using the same training data, five stratified folds and seed 42. The starting settings are 300 trees, maximum depth 8, at least 20 rows per leaf, square-root feature sampling, bootstrap sampling and no class weighting. I fixed these before viewing the forest's scores. There was no tuning or threshold search.

The forest uses the same imputation, ratios and category encoding as the other tree models, without numeric scaling. Learned preprocessing is fitted within each training fold. Protected attributes remain outside the prediction inputs and are retained separately for auditing. The command did not load the final test split.

Mean ROC-AUC is 0.8336 and average precision is 0.6611, compared with 0.8257 and 0.6526 for logistic regression. At the provisional cutoff of 0.5, the forest detects 403 defaults and makes 114 false default flags. Logistic regression detects 564 and makes 246 false flags. The forest therefore detects 161 fewer defaults while making 132 fewer false flags. Its Brier score is 0.1390, compared with 0.1358 for logistic regression. Higher ranking scores alone do not establish better probability estimates or a better lending policy.

Random forest joins conventional boosting as a performance benchmark. The final model must still meet the intrinsic-interpretability constraint. The existing four models keep their original settings. Their validation predictions and fold assignments are checked against the previous comparison. The updated report includes all five models and paired ranking-score differences against both ensemble benchmarks. At this 2 November stage, I still needed to compare class weighting and the ratios, then review calibration, fairness and threshold selection. Entries 17 to 20 record the later comparisons; my final threshold remains open.

#### Entry 17 (2 Nov): Income-ratio comparison

I compared the existing logistic regression with both ratios against the same model without either. Raw income, debt and expenses remain in both variants. The models use the same five shuffled, stratified training-data folds, seed 42 and fixed, unweighted logistic settings. Each fold fits its own imputation and scaling. The final test split was not loaded.

The model has 47 transformed inputs with the ratios and 45 without them. Mean average precision is 0.6526 with ratios and 0.6430 without them, an increase of 0.0096. The with-ratios variant has higher average precision in all five folds. Mean ROC-AUC is 0.8257 and 0.8242 respectively; Brier score is 0.1358 and 0.1371.

At the provisional cutoff of 0.5, including both ratios detects 564 defaults and makes 246 false default flags. Removing them detects 558 defaults and makes 256 false flags. These are pooled held-out fold predictions from the training split. Fold differences describe this development comparison; they are not a significance test or an independent final evaluation.

This supports keeping both ratios for further logistic-regression development. The experiment tests them together and does not establish their separate contributions or their value for another model family. The command saves separate reports and predictions without replacing earlier results or saved models. At this 2 November stage, I still needed to compare class weighting and review calibration, fairness and explanations. Entries 18 to 21 record that later work; my final model and threshold remain open. The results are in `reports/ratio_ablation.md`. I can reproduce them with `python -m src.compare_ratios`.

#### Entry 18 (9 Nov) Class weighting and first fairness check

The same five stratified folds compare unweighted and balanced logistic regression. Both variants keep the two income ratios and fit preprocessing within each fold. At 0.5, balanced weighting detected 928 defaults and produced 921 false flags. The unweighted model detected 564 defaults and produced 246 false flags.

Mean average precision was 0.6526 for unweighted and 0.6460 for balanced. Mean Brier score rose from 0.1358 to 0.1711 with weighting. The balanced model's mean score was 41.91%, against a 25.54% observed default rate. I kept the unweighted model as the reference for the next calibration and cutoff checks.

In the first fairness table, the unweighted false-positive rate was 8.76% for Female applicants and 5.18% for Male applicants. With balanced weighting the rates were 28.53% and 23.27%. The gap in false-positive rates grew from 3.59 to 5.26 percentage points, calculated before rounding. The gap in missed-default rates narrowed from 1.92 to 0.21 percentage points. I needed to review both error rates, their denominators and uncertainty at candidate cutoffs before selecting a policy. Entries 19 and 20 record those comparisons. [Class-weighting report](reports/class_weighting.md)

#### Entry 19 (9 Nov) Calibration and candidate cutoffs

The calibration review uses the 4,800 saved validation predictions. The balanced mean score was 41.91% against the 25.54% observed default rate. Its mean score exceeded the observed rate in all ten bins. The unweighted mean score was 25.53%, with deviations within individual bins.

At a common budget of 246 false flags, unweighted logistic regression at 0.5 detected 564 defaults. Balanced logistic regression detected 551 at a cutoff of 0.7380552996. Unweighted also detected more defaults at the 5% and 10% false-flag caps. I'm keeping unweighted and 0.5 as development references while I review the cutoff and group error trade-offs.

The overall false-positive rate was 6.88% for both variants at the reference budget. The rates for Female and Male applicants were 8.76% and 5.18% for unweighted, and 9.00% and 4.96% for balanced. The group tables include the counts used to calculate both error rates. Cutoffs and results come from the same development predictions. [Calibration, cutoffs and fairness](reports/calibration_and_cutoffs.md)

The worked example uses a fictional application and the saved unweighted logistic pipeline. The intercept and contributions reproduce its score of 58.45%. The draft notice illustrates how the prototype might explain a flag at 0.5. [Worked applicant example](reports/applicant_example.md)

#### Entry 20 (9 Nov) Fairness ranges and cutoff rationale

The audit now includes 95% ranges for each group's false-positive and missed-default rates, plus ranges for the Female minus Male gaps. At the unweighted 0.5 cutoff, the false-positive rates are 8.76% and 5.18%. The gap is 3.59 percentage points, with an approximate range of 1.92 to 5.29 points. The missed-default gap is −1.92 points, with a range of −7.47 to +3.65. The ranges describe uncertainty in the development counts with the saved scores and cutoffs held fixed. [Calibration, cutoffs and fairness](reports/calibration_and_cutoffs.md)

At the tighter 5% cap, the unweighted model flags 178 non-defaults and detects 476 defaults. At 0.5, it flags 246 non-defaults and detects 564 defaults. That catches 88 more defaults for 68 extra false flags. Moving from 0.5 to the 10% cap catches another 81 defaults and adds 111 false flags. The 0.5 cutoff provides a reference between the two alternatives for the prototype discussion.

Before I choose the prototype cutoff, I need to justify how many false flags are acceptable among applicants labelled non-defaulting. I'll then look for the cutoff that catches the most defaults within that budget. I'll review the group error rates and their ranges, and check how well the predicted scores match observed default rates. I'll select the cutoff using development data, then freeze the model and cutoff for the final test evaluation. The observed 6.88% false-positive rate at 0.5 is a comparison point. An acceptable budget still needs to be justified for the prototype.

The revised draft notice groups the related repayment-history terms and describes the overdrawn account and debt relative to income. Each reason can be traced to a positive contribution in the fictional example. [Worked applicant example](reports/applicant_example.md)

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

The saved app model scores it at 51.017036%, but that model was fitted on all development rows, including this record. The report keeps the app illustration separate from the held-out error evidence. The reproduction command reads development data and existing outputs without loading the reserved test split or replacing the saved model. Final cutoff, fairness response and model selection remain open for feedback on 18 November. See `reports/failure_case.md`.
