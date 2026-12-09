# CreditSense

This is my credit default risk project for COM300 Applied Artificial Intelligence. I'm predicting whether an applicant defaults within 24 months. A non-default label only covers that period, not the whole loan term.

**Quick links:** [Technical report](TECHNICAL_REPORT.md) · [Screenshots of the running app](#what-the-app-looks-like) · [All screenshots, newest first](reports/22_feedback/evidence-captures/README.md) · [Decision log](DECISIONS.md) · [For markers](#for-markers)

## Deployment route

I'm running the app locally in Gradio because of the Hugging Face issues. Dr Kovvuri approved this and confirmed that it is marked the same as a hosted Space. The three attempts are in `notes/deployment_log.md`.

I compared a dummy benchmark, logistic regression, a shallow tree, random forest, gradient boosting, neural networks and an additive Explainable Boosting Machine (EBM) using cross-validation on the development data, with data preparation fitted inside each fold. After formal feedback on 23 November I selected the EBM with a loan affordability ratio and monotone constraints. The local app uses that saved model, exact SHAP explanations, a separate native calculation check and an approximate LIME diagram. Following the 27 November feedback, the customer result is Approved or Declined with reasons for either outcome. A separate narrow repayment guard can decline a request even when the model score is below its fixed cut-off; on 6 December it replaced the broader cash-flow rule added on 27 November. The app no longer has staff-review controls. The earlier logistic model and its SHAP/LIME comparison remain historical evidence. The reserved split was excluded from fitting, model selection and cut-off tuning. On 26 November I froze the saved decisions and evaluated its 1,200 records once. [Development selection](reports/14_final_model/final_model.md) · [Final reserved evaluation](reports/19_final_test/final_evaluation.md)

## For markers

[Technical report with current app screenshots](TECHNICAL_REPORT.md)

This follows the checklist in the assessment guidance. Each row points to where the evidence is; the decision log gives the reasons and what I rejected.

| Checklist item | Where the evidence is |
| --- | --- |
| `application_id` is not a feature; preprocessing sits in a pipeline fitted on training data only | [Entry 2](DECISIONS.md) · [preprocessing](src/core/preprocessing.py) · [final model pipeline](src/model/final_model.py) · [leakage tests](tests/test_post_freeze_checks.py) · [test that ID and audit fields cannot change a prediction](reports/22_feedback/evidence-captures/2026-12-08/07-model-design-tests-vscode.png) |
| Stratified split with a recorded seed; test set used once | [Entry 1](DECISIONS.md) · [split script](src/core/make_split.py) (seed 42) · [freeze protocol](reports/19_final_test/freeze_protocol.json) · [reserved evaluation, 26 November](reports/19_final_test/final_evaluation.md) |
| Encoding, missing values, structural zeros, scaling and imbalance justified | Entries 11, 12, 18, 31 and 36 in the [decision log](DECISIONS.md) · [ordinal encoding study](reports/13_ordinal_encoding/ordinal_encoding_comparison.md) · [model card: data and preparation](reports/20_responsible_ai/model_card.md) |
| Debt-to-income and affordability features engineered and explained | Entries 17 and 38 · [affordability ratio and monotone EBM](experiments/affordability_monotone/results/report.md) |
| Decision on protected attributes argued | Entries 10 and 49 · [proxy check](reports/16_proxy_fairness/proxy_fairness.md) · [adding the audit attributes](experiments/guidance_checks/results/report.md) |
| One design constraint stated, measured and its cost shown | Intrinsic interpretability: an additive EBM with one input per term and nine monotone curves. Entries 7 and 39 · [selected model and constraint cost](reports/14_final_model/final_model.md) · [the model's own curves](reports/technical-report-assets/04-ebm-term-curves.png) · [constraint test passing](reports/22_feedback/evidence-captures/2026-12-08/07-model-design-tests-vscode.png) |
| Compared with a naive baseline and alternatives on the same folds | [Model comparison with the dummy baseline](reports/02_model_comparison/model_comparison.md) · Entries 15, 16 and 33 · [paired EBM against logistic regression](experiments/guidance_checks/results/report.md) |
| Honest answer on whether machine learning is the right tool | [Regulatory assessment, first section](reports/20_responsible_ai/regulatory_assessment.md) · Entries 48 and 49 · [learning curves](experiments/learning_curves/results/report.md) |
| Confusion matrix, with what each error means for applicant and lender | [Reserved evaluation](reports/19_final_test/final_evaluation.md) · [model card: affected people](reports/20_responsible_ai/model_card.md) · Entry 50 |
| Technical explanation and plain notice for any applicant, stability checked, limits stated | The app's two tabs · [assessment and notice code](src/model/assess_final.py) · [explanation stability](reports/15_explanation_stability/explanation_stability.md) · Entries 40, 43, 55 and 61 · [explanation tests](tests/test_ui_charts.py) · [screenshots](#what-the-app-looks-like) |
| Fairness audit by group, with mitigation before and after | [Fairness extensions](reports/17_fairness_extensions/fairness_extensions.md) · [proxy and address-tenure mitigation](reports/16_proxy_fairness/proxy_fairness.md) · [repayment rule before and after](reports/26_repayment_guard/repayment_guard.md) · Entries 41, 48 and 57 · Entry 62 · [cut-off trade-off and housing control](experiments/post_freeze_checks/results/exp6_renter_false_flags/report.md) · screenshots of the [sex](reports/22_feedback/evidence-captures/2026-12-08/12-app-fairness-sex.png), [housing](reports/22_feedback/evidence-captures/2026-12-08/13-app-fairness-housing.png) and [sex-by-housing](reports/22_feedback/evidence-captures/2026-12-08/14-app-fairness-intersections.png) results |
| Regulatory position (EU AI Act Annex III and UK) | [Regulatory assessment](reports/20_responsible_ai/regulatory_assessment.md) · [sources](reports/20_responsible_ai/regulatory_sources.md) |
| Model card complete | [Model card](reports/20_responsible_ai/model_card.md) · [monitoring plan](reports/20_responsible_ai/monitoring_plan.md) |
| Working app: recording of three minutes or less, with running instructions | [Setup](#setup-macos) and [Local application](#local-application) below · [Current app screenshots](#what-the-app-looks-like) · [Current software evidence](reports/22_feedback/evidence-captures/2026-12-08/README.md) |
| Requirements file and README; installs cleanly | [requirements.txt](requirements.txt) · [fresh-environment check](reports/21_reproducibility/reproducibility.md) · Entry 45 · [8 December fresh installation](reports/22_feedback/evidence-captures/2026-12-08/06-fresh-install-vscode.png) |
| No credentials in the commit history | History scan in Entry 52 |
| Demonstration of an applicant the system handles badly | The "Try a case the model gets wrong" button loads APP-005602 · Entry 47 · [its calculation](reports/22_feedback/evidence-captures/2026-12-08/03-app-failure-case-calculation.png), [seed check](reports/22_feedback/evidence-captures/2026-12-08/09-app-failure-case-seeds.png) and [LIME comparison](reports/22_feedback/evidence-captures/2026-12-08/10-app-failure-case-lime.png) |

## Setup (macOS)

Open the repository folder in VS Code and run these steps from its integrated terminal. Activate `.venv` in each new terminal session.

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt -r requirements-dev.txt`
3. `python -m src.core.make_split`
4. `python -m pytest`
5. `python app.py`, then open http://127.0.0.1:7860

The saved final model is in `models/`; ordinary app use loads it without training. The frozen final assessment is in `reports/19_final_test/`. The training utility refuses existing model, seed-model and report outputs before reading data or fitting. For a separate development version, choose fresh locations, for example:

```bash
OMP_NUM_THREADS=1 python -m src.model.train_final_model --model-path models/development-v2/ebm_final.joblib --report-dir reports/development-v2
```

This creates an offline development version; the app continues loading its existing artefacts. A future replacement needs matching model, cut-off, seed models, SHAP/LIME references and validation evidence. The current explanation commands default to the existing app model, so they must not be assumed to build references for a separately named version. A changed artefact must not be presented as an untouched final test on the same 1,200 records. The utility uses the current Europe/London review date unless `--review-date YYYY-MM-DD` is supplied explicitly. See the [pipeline review](reports/25_pipeline_review/pipeline_review.md) for the separate training experiments and safeguards.

The 26 November fresh-environment check passed **399 software tests**, all **10 EDA code cells**, five real HTTP/API cases and five direct workflow checks. The recorded environment, notebook outputs and notice checks are in [the reproducibility report](reports/21_reproducibility/reproducibility.md). The existing `.venv` and frozen model/cut-off were preserved. The 30 November quality check passed **601 software tests**. After simplifying the SHAP chart, a clean project copy rebuilt the split and passed **602 software tests** using the pinned project environment. On 6 December all **612 software tests** passed after the seed-sensitivity plot and leakage checks. After the narrow repayment guard, the LIME and global SHAP label fixes and the constraint-test assertion fix, the [current-version check](reports/22_feedback/evidence-captures/2026-12-06/current-version-check/README.md) recorded **625 software tests** with source fingerprints. After the employment-status range check (Entry 59), all **635 software tests** passed in the project environment, shown in the [6 December captures](reports/22_feedback/evidence-captures/2026-12-06/README.md), and in a fresh environment installed from `requirements.txt`; rebuilding the model from scratch reproduced the saved model and seed refits byte for byte. After every explanation chart was set to list the same 20 reasons (Entry 61), all **636 software tests** passed, shown in the [7 December captures](reports/22_feedback/evidence-captures/2026-12-07/README.md), and again in a fresh environment installed from `requirements.txt`, with the data split rebuilt identically. On 8 December, after the fairness and explanation additions to the app (Entry 64), all **643 software tests** passed in the project environment and again in a fresh install. On 9 December, after adding the report's all-terms figure and its three tests, all **646 software tests** passed in the project environment. After the form's upper limits and a notice-wording fix, all **649 software tests** passed.

## Local application

Enter the 20 applicant inputs or try one of three examples: an approval, a decline, and APP-005602, a development applicant with no recorded default whom the model declines (the case it handles badly). The app loads `models/ebm_final.joblib`, which holds the fitted data preparation and the selected EBM, and its cutoff policy from `reports/14_final_model/final_model_policy.json`. The policy records the model's SHA-256 value, and the app refuses a cutoff saved for a different model. Scoring does not fit a model or read either data split.

The selected model is an additive EBM with the repayment-to-income ratio and monotone constraints. My design constraint is intrinsic interpretability, stated as a test the saved model passes: every prediction is an intercept plus one contribution per input with no interaction terms; risk can only rise with late payments, existing debt, the two existing ratios, monthly expenses, the loan amount and the repayment ratio, and can only fall with income and savings; and the contributions reproduce the score exactly. The cutoff of about 55.00% flags no more than 5% of development non-defaulters in the held-out predictions: 511 of 1,226 defaults caught and 178 of 3,574 non-defaulters wrongly declined. [Final model and cutoff](reports/14_final_model/final_model.md)

The technical view executes SHAP's additive explainer for the selected EBM with all 4,800 transformed development records as its independent background. The masker keeps every background row rather than silently subsampling it. Its baseline is the mean fitted development log-odds, not the mean probability or a prediction for an actual average applicant. The 48 SHAP values plus that baseline must reproduce the selected model's log-odds, and their logistic conversion must match its probability. The native `eval_terms` calculation is retained as an independent numerical check. The local chart shows all 20 reason groups, largest first, as signed contributions to log-odds. The technical calculation gives the baseline, final score and cut-off, and the full SHAP table lists all 48 contributions. Independent masking of transformed category columns and ratios does not preserve their dependencies; these values describe the fitted predictor and are not causal effects.

The applicant notice gives Approved or Declined first and explains either result in everyday words, without model scores, probabilities or field names. It distinguishes reasons from the credit model from a failure of the separate repayment guard. A declined notice also says that, in a real application, the applicant could ask for a person to review the decision. Technical detail remains optional in the technical tab. The earlier four-seed decline-reason study remains [historical stability evidence](reports/15_explanation_stability/explanation_stability.md); its 95.7% finding concerns those development decline reasons, not every new approval explanation.

The separate repayment guard in `src/model/application_policy.py` declines a request in two cases: the monthly loan principal alone (amount divided by term) reaches gross monthly income, so the loan could not be repaid even with no other spending; or the income or loan amount is outside the development data (income £6,500 to £171,520, loan up to £45,000), overall or for the applicant's employment status (for example, no unemployed applicant declared more than £28,560), where the model's estimate is not supported. A real lender would pass such a case to a person; the app declines it, because my feedback asked for Approved or Declined with no review stage, and its notice says so. Equality counts as reaching income. It is not an affordability assessment: it ignores tax, interest, fees and declared expenses. I declared this rule before seeing its results (Entry 48) and adopted it on 6 December (Entry 57).

From 27 November to 6 December the app used a broader rule that also counted declared expenses. Its [development audit](reports/22_feedback/application_policy_development.md) gave 810 detected defaults and 704 false flags against 511 and 178 for the model alone, raising the false-flag rate from 4.98% to 19.70%, and it declined 54.3% of renters. The [before-and-after audit](reports/26_repayment_guard/repayment_guard.md) shows the narrow guard adds no declines among the 4,800 development applications, so the app's development results equal the model's (511 and 178, 4.98%) and the renting minus mortgage false-flag gap returns from 33.10 to 8.31 points. That is by construction, and I cannot measure how the guard behaves on requests outside the development range, because there are none to test it on.

A synthetic regression exposed the original issue: a £13,000 annual income and a £1 million request could receive an approving model score. The guard still declines it at every supported term while leaving that model score unchanged. Development loans range from £800 to £45,000 and annual incomes from £6,500 to £171,520; a predictor score outside that support is not validated extrapolation. The saved model uses end bins beyond its observed ranges, so its risk need not keep rising as a very large request increases. [Regression inputs and calculations](reports/22_feedback/affordability_examples/regression_examples.md)

The model recommendation remains visible separately in the technical explanation. The customer receives one binary application result; there is no pending-review outcome or staff decision form. The earlier review policy, tests and coverage studies remain dated design evidence, not the active customer workflow. Removing those controls from a classroom demonstration does not establish that an automated real lending process would have the required human-intervention, challenge or complaints safeguards.

The interface has Application, Technical explanation and Fairness evidence tabs. It provides checked examples, field guidance, a downloadable customer notice and suggested single changes checked against the application decision. Editing inputs clears the previous result and downloads. A seed-sensitivity plot shows the risk and the six largest reasons in the saved model and its four seed refits, so you can see whether the decision and its reasons hold across versions; this is sensitivity to training, not a confidence interval. The SHAP chart explains the saved credit model, while the technical repayment-guard section explains any additional application veto. The SHAP, native EBM and LIME charts each list all 20 reasons, the same 20 as the global SHAP chart (Entry 61). LIME has no separate value for loan repayment compared with income, because it changes the amount, loan length and income directly. The technical tab also shows six of the model's own learned curves and a summary in labelled sections, every notice says the result was automatic, and the fairness tab opens with the measure I prioritise, the renter gap before and after the guard change, the reserved-test gaps and the proxy check, with default and decline rates for every group (Entry 64). No predictor was refitted for these changes.

The technical tab also offers LIME for the selected EBM through `src/explain/explain_ebm_lime.py`. It uses 5,000 generated neighbours from the 20 raw inputs, projects them into supported application values and sends them through the saved preparation and predictor. Its local surrogate is approximate; neighbourhood fit and separate held-out-neighbourhood error describe the surrogate, not predictive accuracy on real applicants. It explains model risk rather than the separate application rule. Its probability-scale contributions are not interchangeable with SHAP's log-odds contributions.

Global SHAP evidence in `src/explain/global_ebm_shap.py` summarises all 4,800 development records using mean absolute grouped contributions. It describes which reason groups influence this fitted model across that reference sample. It is neither the reason for every individual outcome nor independent model-performance or fairness evidence. The original model-only development and reserved fairness tables remain labelled accordingly; the 27 November application-policy development audit is separate in [study 22](reports/22_feedback/feedback_changes.md).

Leave savings blank only for an account holder whose balance is unknown. Blank savings and address tenure use the typical values fitted in the saved pipeline, and the notice says which value was used. Applicants without a savings account need a recorded zero balance, and unemployed applicants need zero current-job tenure. Required fields, unsupported categories and invalid numbers produce a validation message, and loan terms are restricted to 12, 24, 36, 48, 60 or 72 months.

Software tests check behaviour such as explanation reconstruction, notices, validation and the application rule. They do not measure predictive performance. Study 21 records the 26 November fresh-environment run. Study 22 holds the dated 27 November app checks. The latest run, on 8 December, passed all 643 tests in the project environment and in a fresh install; the [8 December captures](reports/22_feedback/evidence-captures/2026-12-08/README.md) show both runs and the current app. The [7 December captures](reports/22_feedback/evidence-captures/2026-12-07/README.md) show the 636-test run and the explanation charts, the [6 December captures](reports/22_feedback/evidence-captures/2026-12-06/README.md) show the rest of the app, and the earlier [current-version check](reports/22_feedback/evidence-captures/2026-12-06/current-version-check/README.md) records a 625-test run with source fingerprints.

### What the app looks like

Captures of the current app taken on 8 December. The [capture record](reports/22_feedback/evidence-captures/2026-12-08/README.md) describes each one and how it was taken.

| Applicant notice (approved example) | Exact calculation for APP-005602 |
| --- | --- |
| <a href="reports/22_feedback/evidence-captures/2026-12-08/08-app-approved-notice.png"><img src="reports/22_feedback/evidence-captures/2026-12-08/08-app-approved-notice.png" width="420" alt="Approved notice saying the result was produced automatically, with plain reasons"></a> | <a href="reports/22_feedback/evidence-captures/2026-12-08/03-app-failure-case-calculation.png"><img src="reports/22_feedback/evidence-captures/2026-12-08/03-app-failure-case-calculation.png" width="420" alt="Technical tab: baseline plus 48 contributions gives 60.58%, above the cut-off"></a> |
| **The model's own curves** | **Fairness evidence** |
| <a href="reports/22_feedback/evidence-captures/2026-12-08/11-app-model-curves.png"><img src="reports/22_feedback/evidence-captures/2026-12-08/11-app-model-curves.png" width="420" alt="Six learned EBM terms, each moving risk in one direction only"></a> | <a href="reports/22_feedback/evidence-captures/2026-12-08/04-app-fairness-overview.png"><img src="reports/22_feedback/evidence-captures/2026-12-08/04-app-fairness-overview.png" width="420" alt="Fairness tab overview: the measure prioritised, the gap before and after the guard, and the reserved results"></a> |

## Frozen final assessment and responsible use

The final reserved assessment used the saved EBM and cut-off `0.5499752098111433`, with model, preprocessing, policy, source, environment and dataset fingerprints recorded before the reserved CSV was parsed for predictive evaluation. The existing logistic comparator and development-derived majority reference were also declared in advance. No predictor was refitted and no cut-off was tuned.

On the 1,200 reserved records, the selected EBM caught **130 of 307 defaults**, made **49 false flags among 893 recorded non-defaults**, missed 177 defaults and correctly accepted 844 non-defaults. Precision is **72.63%**, recall **42.35%** and FPR **5.49%**. The reserved FPR exceeds the 5% development allowance; that allowance was never a guarantee on new records. Logistic regression at its frozen cut-off caught 116 defaults with 54 false flags. These are frozen model-only recommendations on synthetic records, with uncertainty and group limitations documented in the report. They do not independently validate either the historical broad 27 November rule or the current narrow repayment guard.

The historical 26 November review rule would have referred 105 of the 179 EBM declines, including 33 false flags and 72 recorded defaults. No reviewer outcomes were measured; these are not corrected errors, and that referral route is no longer active in the customer app. The original fairness tables remain model-only evidence. Reserved findings are separate in study 19; the later application rules must not be tuned against them or described as independently validated by them.

- [Final evaluation and uncertainty](reports/19_final_test/final_evaluation.md)
- [Model card](reports/20_responsible_ai/model_card.md)
- [UK and EU regulatory assessment](reports/20_responsible_ai/regulatory_assessment.md) and [checked primary sources](reports/20_responsible_ai/regulatory_sources.md)
- [Proposed monitoring plan](reports/20_responsible_ai/monitoring_plan.md)

The saved start/completion markers prevent accidental rescoring in the same report directory. To regenerate the written final report from saved outputs without scoring applicants again, run `python -m src.studies.evaluate_final_test render`. The original freeze and evaluation commands are recorded in the report and protocol; they are not part of routine app startup.

## EDA in VS Code

1. Open this project folder and `notebooks/01_eda.ipynb`.
2. Select the project `.venv` Python environment using the notebook kernel picker. If it is missing, select the interpreter at `.venv/bin/python`.
3. Restart the kernel and run all cells. The first cell prints the executable path so the environment can be checked.
4. Use only the training split for exploration and preprocessing choices. Keep the test split for the final evaluation after model and threshold selection.

The workspace settings point Python at `.venv/bin/python`; an existing notebook kernel selection may still need changing in the picker.

## Project files

| Location | Contents |
| --- | --- |
| `app.py` | Local applicant form and displayed results |
| `src/core/` | Settings, data preparation and the reproducible train/test split |
| `src/model/` | The selected EBM, its training and cutoff, applicant scoring and notices, and the earlier logistic baseline |
| `src/explain/` | SHAP and LIME explanations and their comparison |
| `src/studies/` | Model comparisons, cutoff and fairness reviews and the development failure case |
| `tests/` | Checks for the split, pipelines, comparisons and app |
| `notebooks/` | Exploration of the development data |
| `data/raw/` | Supplied synthetic applications and data dictionary |
| `data/processed/` | Reproducible training and reserved test splits |
| `models/` | Saved fitted pipelines used for predictions and comparisons |
| `experiments/` | Separate offline benchmarks and their own results |
| `reports/` | One numbered folder per study, each holding its report, supporting files and any chart |
| `notes/` | Preprocessing and deployment records |
| `DECISIONS.md` | Dated decisions and current open choices |

Use the [report index](reports/README.md) to find the latest analysis and its supporting outputs.

`src/preprocessing.py` is a small compatibility alias. The saved models were created when that module lived there, and the alias lets them load unchanged. Keep it until the models are retrained and saved again.

## Working notes

- `DECISIONS.md`: decisions, evidence and outstanding choices.
- `notes/preprocessing_plan.md`: implemented preprocessing, supporting evidence and comparisons still to run.
- `notes/deployment_log.md`: deployment history and agreed local route.

## Baseline training and reproduction

From the project root, with `.venv` activated:

```bash
python -m src.model.train_baseline
python -m pytest
```

The command only reads `data/processed/train.csv`. It compares a dummy classifier with logistic regression using the same five shuffled, stratified folds. Each fold fits its own preprocessing. I used 0.5 as the development reference; I justified the final cut-off before the reserved evaluation (Entry 50).

The command saves:

- `reports/01_baseline/baseline_results.md`: methods, validation scores, errors and limitations.
- `reports/01_baseline/baseline_cv_folds.csv` and `reports/01_baseline/baseline_cv_summary.csv`: fold metrics and their summaries.
- `reports/01_baseline/baseline_oof_predictions.csv`: one held-out fold prediction per training applicant, with separate audit columns.
- `reports/01_baseline/baseline_calibration.csv`: fixed probability bins for a later calibration assessment.
- `reports/01_baseline/baseline_metadata.json`: settings, input and source hashes, package versions and fitted feature names.
- `models/logistic_baseline.joblib`: the preprocessing and logistic model refitted on all training rows. This small baseline artefact is stored directly in Git and can be regenerated by the training command.
- `models/logistic_baseline_shap_reference.json`: transformed development means and provenance for the historical logistic SHAP explanation, generated after that fitted model was saved.
- `models/logistic_baseline_lime_reference.json`: transformed development statistics and provenance for reproducing the offline LIME comparison.

This earlier logistic pipeline is fitted on all development rows and retained as a comparator. The live app now uses the selected EBM described above. The reported validation scores use held-out fold predictions. I keep the final test split out of preprocessing, model and threshold selection.

## Model family comparison

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_models
```

This compares the dummy, logistic regression, a shallow decision tree, random forest and histogram-based gradient boosting on the same five training-data folds. Each fold fits its own imputation. Logistic regression uses scaling; the tree models use the same features and category encoding without numeric scaling. The initial settings are fixed, with no tuning search. The final test split is not used.

The command saves:

- `reports/02_model_comparison/model_comparison.md`: methods, scores, errors and the interpretation limits.
- `reports/02_model_comparison/comparison_cv_folds.csv` and `reports/02_model_comparison/comparison_cv_summary.csv`: fold scores and summaries.
- `reports/02_model_comparison/comparison_oof_predictions.csv`: held-out predictions and separate audit columns.
- `reports/02_model_comparison/comparison_calibration.csv`: probability bins for calibration analysis.
- `reports/02_model_comparison/comparison_metadata.json`: model settings, preprocessing details, source and data hashes.
- `reports/02_model_comparison/decision_tree_rules.txt`: the full refitted tree rules in original numeric units, with imputation details.
- `models/decision_tree_comparison.joblib`: the refitted comparison tree and its preprocessing.

Average precision is the primary ranking measure for this comparison, alongside ROC-AUC and the error metrics. The earlier "PR-AUC" tolerance has not been applied because its definition still needs clarification. Logistic regression and the shallow tree are eligible candidates under the intrinsic-interpretability constraint; random forest and conventional boosting are performance benchmarks. At this initial comparison stage, no final model or lending threshold had been selected. The later selected EBM and frozen final assessment are recorded above. The original baseline outputs remain separate.

## Selected EBM live SHAP reference

```bash
OMP_NUM_THREADS=1 python -m src.explain.explain_ebm_shap
```

This reads only the development split and the existing saved EBM to produce `models/ebm_final_shap_reference.npz`. It does not refit a predictor. The reference records the transformed feature order, full background, source and model hashes and the output scale. Live scoring loads that reference without reading either applicant dataset and refuses a mismatched fitted pipeline.

## Historical logistic SHAP reference

The saved reference can be rebuilt from the existing development model without retraining it:

```bash
python -m src.explain.explain_shap --train-file data/processed/train.csv --model-path models/logistic_baseline.joblib --reference-path models/logistic_baseline_shap_reference.json
```

This historical command reads development data only. The earlier logistic scorer loads the resulting reference and checks its model hash and feature order. It is separate from the selected EBM reference. A missing or mismatched reference needs rebuilding for its matching saved model. [Historical SHAP explanation report](reports/10_explanations/shap_explanations.md)

## Historical logistic LIME comparison

```bash
python -m src.explain.explain_lime
python -m src.explain.compare_explanations
```

I have retained these commands, the LIME reference, tests and saved results so the explanation choice can be reviewed and reproduced. These commands reproduce the historical logistic comparison. The selected EBM now has a separate optional live LIME route in `src/explain/explain_ebm_lime.py`; it does not use this logistic reference. The first command rebuilds its aggregate reference from the saved model and development split without refitting the predictor. The comparison uses the same saved logistic model, applicant inputs and 47 transformed features for both methods. It checks LIME's local approximation error, agreement on the main positive reason groups and variation across seeds 42 to 46, with an additional check on fresh mathematical neighbours. Five seeds on three selected examples are a sensitivity check, not a guarantee of explanation stability across all applicants. The reserved test split is not used. [Comparison methods, results and limitations](reports/10_explanations/explanation_comparison.md)

LIME fits a local linear surrogate to class-1 probabilities using 5,000 synthetic neighbours per run. Its weighted fitting-neighbourhood score measures fit to those generated points, not held-out credit-risk accuracy. SHAP values use log-odds, while LIME contributions use probability units and a different starting point. I compare reason groups and directions without treating their numerical sizes as interchangeable. Independent perturbations can break one-hot category and income-ratio relationships; the generated vectors are not necessarily valid loan applications or causal interventions.

## Income ratio comparison

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_ratios
```

This compares the same logistic regression with both income ratios and without either ratio. Raw income, debt and expenses stay in both variants. The five training-data folds, preprocessing and model settings are otherwise identical; imputation and scaling are fitted inside each fold.

The command saves `reports/03_income_ratios/ratio_ablation.md`, `ratio_cv_folds.csv`, `ratio_cv_summary.csv`, `ratio_oof_predictions.csv`, `ratio_calibration.csv` and `ratio_metadata.json` in `reports/03_income_ratios/`. It uses only the training split and does not refit or replace a saved model.

Mean average precision is 0.6526 with both ratios and 0.6430 without them; ROC-AUC is 0.8257 and 0.8242 respectively. This supports keeping the ratios for further logistic-regression development. It tests them together, so it does not show which ratio contributes more. I made the final feature, model and cut-off choices later (Entries 39 and 44).

## Baseline design

For this baseline, I'm leaving out the ID, target and the five attributes marked protected in the data dictionary. I keep those attributes separately for the fairness audit. Missing savings use the median among account holders in the training fold, while genuine zeros are preserved before scaling. Missing address history uses the training-fold median. The pipeline adds two income ratios, scales numeric features, maps Yes/No to 1/0 and one-hot encodes the other categories. Unsupported categories raise an error.

`No account` and `No credits taken` stay as separate categories. The reference levels are listed in `src/core/preprocessing.py` and the metadata. The joint ratio comparison is recorded above. This initial baseline kept one-hot encoding. The later ordinal comparison in study 13 supported retaining it.

## Class weighting and group errors

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_class_weights
```

This compares unweighted and balanced logistic regression on the same five training-data folds, with both income ratios. The report records ranking scores, probability error and the first fairness check by sex. Unweighted logistic regression is the reference for further calibration and cutoff comparisons. [Class-weighting report](reports/04_class_weighting/class_weighting.md)

## Calibration and cutoff review

```bash
MPLBACKEND=Agg python -m src.studies.review_validation
```

This reads the saved class-weighting validation predictions and produces a calibration chart, cutoff comparisons at common false-flag budgets and group errors by sex. [Validation review](reports/05_calibration_cutoffs/calibration_and_cutoffs.md)

## Lower-false-flag candidate

```bash
python -m src.studies.review_false_flags
```

I compared the 50% reference with a candidate limiting false flags to no more than 5% of the development applicants labelled non-defaulting. This 5% allowance is an exploratory policy choice for discussion, not a requirement supplied by the tutor. The command uses saved held-out fold predictions and writes `reports/06_false_flags/false_flag_review.md` and `reports/06_false_flags/false_flag_policy.json` without loading the reserved test split.

At approximately 55.75%, false flags fall from 246 to 178, while detected defaults fall from 564 to 476 and missed defaults rise from 662 to 750. The overall false-positive rate falls from 6.88% to 4.98%, but the Female minus Male false-positive-rate gap rises from 3.59 to 3.85 percentage points. This is a cutoff trade-off, not a predictive improvement or an improvement in the measured fairness gap. The cutoff was selected and assessed on the same development predictions, so these are not independent final results. [False-flag review](reports/06_false_flags/false_flag_review.md)

The fictional applicant example shows how the saved logistic model's transformed inputs add up to its score. It includes a draft notice for the prototype. [Worked applicant example](reports/10_explanations/applicant_example.md)

The model-comparison and experiment reports record the stage at which each comparison was run. The ratio comparison, class weighting, calibration review and initial fairness audit have since been completed. The selected model and cut-off are recorded in the later reports. The reserved model-only evaluation was completed once on 26 November. The 27 November binary application policy and its separate development audit are in study 22; new independent validation of that changed policy remains outstanding. Current decisions are in `DECISIONS.md`.

## Further false-flag experiments

```bash
MPLBACKEND=Agg python -m src.studies.review_threshold_options
OMP_NUM_THREADS=1 python -m src.studies.tune_logistic_policy --review-date 2026-11-20
```

I compared the current cutoff with 60%, 65%, 70% and 80%, recording false flags, missed defaults and errors across the five audit attributes. I also compared the saved model scores at a common false-flag budget. Those cutoffs were selected and described on the same development predictions, so this is exploratory evidence. The proposed review bands describe workload and recorded outcomes; they do not establish that human review would correct the errors. [Cutoff options and proposed review route](reports/07_cutoff_options/threshold_options.md)

I tested a small logistic-regression search with five outer folds and three inner folds. The six candidates combine C values of 0.1, 1 and 10 with either the existing features or two additional log-transformed income ratios. Settings and a cutoff targeting a 5% inner false-positive rate are chosen using only each outer fold's training rows. The outer assessment applies that cutoff without retuning it on the outer outcomes. The comparator uses the original C=1 model and its own inner-selected cutoff. [Nested logistic study](reports/08_nested_logistic/tuning_logistic_policy.md)

The plan is recorded in [the study protocol](reports/07_cutoff_options/false_flag_study_protocol.json). The 5% target remains a discussion allowance. Earlier exploration used the same development sample, and the transferred cutoff does not guarantee a 5% error rate on the outer folds or future records. These experiments left the saved live model, its SHAP reference and the app cutoff at that time unchanged. I settled the error allowance, model and cut-off before evaluating the reserved test split (Entries 39 and 44).

## Savings and missing-value experiments

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_savings_features
```

I compared four logistic versions with C fixed at 1: the existing features, a log-transformed savings term, two missing-value flags, and both changes together. The log version replaces the numeric savings term after the account-holder median has filled missing balances in GBP. The flags record missing savings and address history before imputation. Recorded zeros and the account-presence input retain their existing meanings.

Each version uses the same five outer folds and three inner folds. Inner held-out predictions set cutoffs for the 5% discussion allowance and a stricter 2.5% illustration. Each outer fit then applies those cutoffs without using its validation outcomes to change them. I assess all four declared versions; the outer results do not select and independently validate a final winner. [Savings and missing-value comparison](reports/09_savings_features/savings_feature_comparison.md) · [Study protocol](reports/09_savings_features/savings_study_protocol.json)

At the primary allowance, log savings produced 169 false flags and detected 473 defaults, compared with 175 and 474 for the baseline. Missingness flags detected one extra default with the same false-flag count. At the stricter allowance, none of the changes improved on the baseline's false flags and default detection. All alternatives had lower pooled average precision and higher Brier scores. I retained the current model rather than treating the small primary differences as a consistent improvement.

The reports retain errors, calibration, paired fold differences and results across all five audit attributes. Both allowances remain exploratory, and their rates can be exceeded on the outer folds or future applications. These experiments do not replace the saved live model, its SHAP reference or the app policy.

## Separate neural network benchmark

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m experiments.neural_network.run
```

I compare a small, fixed neural network at three training seeds with the original logistic and gradient-boosting settings. All series use the same nested development folds and inner-selected false-positive allowances. The experiment has its own source, protocol and results folder and does not replace the live model or SHAP explanation. A conventional neural network remains a benchmark under the intrinsic-interpretability constraint. [Experiment and results](experiments/neural_network/README.md)

All 100 planned fits completed. At the primary allowance the network detected 250–286 defaults across the seeds, compared with 474 for logistic regression and 505 for boosting. It made fewer false flags but missed substantially more defaults, and its ranking and probability-error metrics were worse. I retained it as separate comparison evidence for this fixed configuration.

## Neural tuning, calibration and additive EBM

```bash
python -m pip install -r requirements-experiments.txt
OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=2 MPLBACKEND=Agg python -m experiments.neural_followup.run --output-dir /tmp/creditsense-followup-reproduction
```

I completed a four-configuration neural search, separate sigmoid calibration of the original fixed network, an additive EBM comparison and fixed-model learning curves. All 570 base-model fits completed. The same five outer and three inner folds kept settings, preprocessing and cutoff selection within the fitting partitions. Every fold selected four hidden units with alpha=10 across the three training seeds. [Method and reproduction](experiments/neural_followup/README.md) · [Results](experiments/neural_followup/results/report.md)

At the primary allowance, the tuned network detected 510–525 defaults with 167–177 false flags across seeds, compared with 474 and 175 for logistic regression. The EBM detected 524 defaults with 179 false flags. Calibration improved the original network's mean Brier score from 0.1680 to 0.1543, but remained weaker than the tuned network. The original network's learning curves showed a substantial training–validation gap. These are further development findings, not final-test results or an automatic change to the app.

## Affordability ratio and monotone EBM

```bash
OMP_NUM_THREADS=1 python -m experiments.affordability_monotone.run
```

I tested a repayment-to-income ratio, (loan amount ÷ term) ÷ monthly income, for both models, and monotone shape constraints for the EBM. The six series reuse the follow-up's nested folds, EBM settings and cutoff rule, and both baselines reproduced its results exactly. [Experiment](experiments/affordability_monotone/README.md) · [Results](experiments/affordability_monotone/results/report.md)

The ratio gave logistic regression 8 fewer false flags and 11 more detected defaults at the 5% allowance, with little change at 2.5%. Monotone constraints made every constrained EBM effect move in one direction while changing its errors by a few applicants. The EBM with both changes gave 181 false flags and 523 detected defaults at 5%, matching the unconstrained EBM. With the ratio present, the loan-term effect shrinks by about two-thirds in both models, so the earlier longer-term pattern mostly reflected smaller monthly repayments.

## Errors across audit groups and application segments

```bash
python -m src.studies.review_group_errors
```

This reads the saved outer held-out predictions from the follow-up above for logistic regression, the EBM and gradient boosting. It fits no model. It reports false-positive and false-negative rates with Wilson intervals for all five audit attributes, gaps against the largest group with Newcombe intervals, errors within five application inputs and outcomes close to the cutoff. [Group and segment errors](reports/12_group_errors/group_errors.md)

At the 5% allowance, the largest gap is by housing status, not sex. Logistic regression falsely flags 9.4% of non-defaulting renters against 1.6% of mortgage holders, while it misses 83.5% of defaulting mortgage holders against 51.5% of defaulting renters. Renters' development default rate is 36.4%, against 12.9% for mortgage holders. The EBM narrows the sex gap from 3.56 to 2.56 points but widens the renter and mortgage-holder gap from 7.73 to 8.28 points. More than 10% of non-defaulting unemployed, zero-hours and past-delay applicants are falsely flagged. Applicants just either side of the cutoff have observed default rates of 49.3% and 61.3%.

## Proxy check and fairness response

```bash
OMP_NUM_THREADS=1 python -m src.studies.review_proxy_fairness
```

This checks which inputs reveal the five audit attributes, splits the selected model's score gaps exactly into reason groups, compares predicted and observed default rates by group and tests three responses before and after on the same folds and cutoff rule. The plan, including the rule for removing an input and the test it had to pass, was fixed before any refit. It reads development data only, and the saved model and app are unchanged. [Proxy check and fairness response](reports/16_proxy_fairness/proxy_fairness.md) · [Protocol](reports/16_proxy_fairness/proxy_fairness_protocol.json)

Together the inputs identify housing status with a held-out AUC of 0.88 but sex with only 0.56. Among applicants with no recorded default within 24 months, 88% of the score gap between renters and mortgage holders comes from expenses compared with income. Removing years at the current address, the strongest proxy that is not an affordability or credit-record input, moved the housing gap by only 0.15 points, so I kept the selected model. I rejected separate cutoffs by group. My response is a person checking close declines and declines of unemployed and zero-hours applicants, which would refer 119 of the 178 development false flags, plus monitoring of group gaps. This is proposed review coverage; no corrected outcomes have been measured.

## Ordinal encoding comparison

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_ordinal_encoding
```

The data dictionary describes credit history as ordinal and current-account status as ordinal with a No account level that is not on its scale. I compared my one-hot baseline with ordered scores for either or both categories, giving each off-scale level its own flag. The scales follow the dictionary meanings and were fixed in the protocol before fitting. The study uses the same nested design as the savings comparison. [Ordinal encoding comparison](reports/13_ordinal_encoding/ordinal_encoding_comparison.md) · [Study protocol](reports/13_ordinal_encoding/ordinal_study_protocol.json)

The changes were small and mixed. Making both categories ordinal gave 11 fewer false flags and 4 more detected defaults at the 5% allowance, but 6 fewer detected defaults at 2.5%, with almost no change in average precision. Credit history's default rates rise in very unequal steps, from +3.7 to +30.3 points, which the ordinal version would treat as equal. The live model keeps one-hot encoding.

## Development failure example

```bash
OMP_NUM_THREADS=1 python -m src.studies.review_failure_case
```

This reconstructs the validation-fold model for the false flag closest to the provisional 50% cutoff. It reads development data, saved baseline outputs and the saved app model. It does not load the reserved test split. The report separates the held-out prediction from the current app score, whose fitted model includes this record. It saves the selected inputs, all 47 contributions and reconstruction metadata without replacing the saved model. APP-004069 is below the new 55.75% candidate in both views, so I select the 50% reference when demonstrating this historical false flag. [Development failure example](reports/11_failure_case/failure_case.md)


## Fairness extension and review demonstration

```bash
OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m src.studies.review_fairness_extensions
```

The extension uses saved out-of-fold development scores without fitting a predictor. It adds sex by housing intersections, calibration within fixed risk bands for all five audit attributes, class-count warnings and coverage of the shared review policy. Intervals hold the fitted scores and cut-off fixed. Common-cut-off comparisons remain exploratory, and the many band comparisons are not adjusted for multiplicity. The two owner intersection groups each have fewer than 50 recorded defaults and are marked inconclusive. [Fairness extension](reports/17_fairness_extensions/fairness_extensions.md)

This records the 26 November staff-review demonstration, which required an explicit outcome and reason but sent no notification and measured no reviewer outcomes. That form was removed from the current customer application on 27 November. The historical module and evidence remain available for discussion; the underlying EBM probabilities and cut-off are unchanged.

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B reports/18_app_improvements/check_live_explanation.py
```

This check executes the actual SHAP explainer for all three demonstration cases while refusing CSV reads and predictor fitting, and checks reconstruction and saved-model fingerprints. The older study sections above retain their original comparison context; their earlier candidate choices do not replace the current selected policy.

## Reproduce the 27 November explanation and policy evidence

```bash
python -m src.explain.explain_ebm_lime
MPLBACKEND=Agg python -m src.explain.global_ebm_shap
python -m src.studies.review_application_policy
```

These commands build a selected-EBM LIME summary reference, global SHAP chart and development-only application-policy audit. They do not fit the credit predictor or open the reserved split. The audit uses saved development out-of-fold scores, so it is not independent validation of the later rule. Do not rebuild the frozen predictor or rerun the reserved evaluation as part of app startup. [27 November changes and checks](reports/22_feedback/feedback_changes.md)

## Post-freeze side experiments

```bash
python experiments/post_freeze_checks/run_all.py
```

These side experiments were run on 3 December 2026 (experiments 5 and 6 on 7 December), after the model was frozen and the reserved test set was used on 26 November. They use only the 4,800 development rows and compare other approaches with the selected EBM on the project folds plus five extra fold splits, at the same 5% false-flag budget (178 false flags). They do not change the saved model, cut-off, reports or app. `data/processed/test.csv` is never opened, and a before-and-after fingerprint of the other 514 project files showed no changes. Experiment 0 reproduced the saved development scores exactly before any comparison was made. [Experiments, method and cautions](experiments/post_freeze_checks/README.md) · [Run record](experiments/post_freeze_checks/results/RUN_RECORD.md)

| Approach (averages over 6 fold splits) | AUC | Average precision | Defaults caught at 178 false flags | Passes the one-input-per-term test |
| --- | ---: | ---: | ---: | --- |
| Selected EBM | 0.8377 | 0.6793 | 519.7 | Yes |
| Add income ÷ regional median | 0.8387 | 0.6810 | 525.3 | Yes |
| Weakest 3 inputs removed (chosen inside each fold) | 0.8381 | 0.6795 | 519.5 | Yes |
| Add (expenses + new repayment) ÷ income | 0.8384 | 0.6807 | 515.7 | Yes |
| Combined changes | 0.8399 | 0.6830 | 518.3 | Yes |
| 10 automatic feature pairs | 0.8427 | 0.6907 | 539.8 | No |
| Combined changes + 10 feature pairs | 0.8439 | 0.6927 | 541.2 | No |
| Without credit history, previous declines and current account (looked up by a real lender) | 0.8337 | 0.6709 | 527.2 | Yes |
| Without all 5 self-declared fields | 0.8333 | 0.6695 | 520.0 | Yes |
| Reweighed by housing and default in training (housing not used to decide) | 0.8269 | 0.6577 | 490.7 | Yes |
| Housing as a training input, removed when scoring | 0.8358 | 0.6752 | 521.2 | Yes |

Several changes (the outgoings ratio, the two removed inputs and the combined set) were chosen after seeing results on these same rows, so their scores are optimistic. These are development results only; they do not replace the frozen evaluation in study 19, and no new version has been tested on independent data.
