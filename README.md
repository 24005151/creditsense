---
title: CreditSense
sdk: gradio
sdk_version: "6.27.0"
app_file: app.py
python_version: "3.12"
pinned: false
---

# CreditSense

This is my credit default risk project for COM300 Applied Artificial Intelligence. I'm predicting whether an applicant defaults within 24 months. A non-default label only covers that period, not the whole loan term.

## Deployment route

I'm running the app locally in Gradio because of the Hugging Face issues. Dr Kovvuri approved this and confirmed that it is marked the same as a hosted Space. The three attempts are in `notes/deployment_log.md`.

I compared a dummy benchmark, logistic regression, a shallow tree, random forest, gradient boosting, neural networks and an additive Explainable Boosting Machine (EBM) using cross-validation on the development data, with data preparation fitted inside each fold. After formal feedback on 23 November I selected the EBM with a loan affordability ratio and monotone constraints. The local app now uses that model to score an applicant, show its exact calculation and produce a plain-English notice. The earlier logistic model, its SHAP explanation and the LIME comparison remain as comparison evidence. The reserved test split is still unused. [Final model and cutoff](reports/14_final_model/final_model.md)

## Setup (macOS)

Open the repository folder in VS Code and run these steps from its integrated terminal. Activate `.venv` in each new terminal session.

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt -r requirements-dev.txt`
3. `python -m src.core.make_split`
4. `python -m pytest`
5. `python app.py`, then open http://127.0.0.1:7860

The saved final model is in `models/`. To rebuild it and its cutoff from the development split, run `OMP_NUM_THREADS=1 python -m src.model.train_final_model` before starting the app.

## Local application

Enter the 20 applicant inputs or load one of the two fictional examples. The app loads `models/ebm_final.joblib`, which holds the fitted data preparation and the selected EBM, and its cutoff policy from `reports/14_final_model/final_model_policy.json`. The policy records the model's SHA-256 value, and the app refuses a cutoff saved for a different model. Scoring does not fit a model or read either data split.

The selected model is an additive EBM with the repayment-to-income ratio and monotone constraints. My design constraint is intrinsic interpretability, stated as a test the saved model passes: every prediction is an intercept plus one contribution per input with no interaction terms; risk can only rise with late payments, existing debt, the two existing ratios, monthly expenses, the loan amount and the repayment ratio, and can only fall with income and savings; and the contributions reproduce the score exactly. The cutoff of about 55.00% flags no more than 5% of development non-defaulters in the held-out predictions: 511 of 1,226 defaults caught and 178 of 3,574 non-defaulters wrongly declined. [Final model and cutoff](reports/14_final_model/final_model.md)

The app shows each result two ways. The technical explanation states the output scale (log-odds of default within two years, converted to a probability), the baseline (the model's intercept, which is the score of an average development applicant because every input's contributions average zero across the development records) and the exact contribution of each of the 48 transformed inputs. Because the model is additive, these contributions equal its SHAP values against the average applicant. They describe how the model scores an application, not what causes default.

The applicant notice gives the decision first, then the main reasons in everyday words, with no scores, probabilities or field names. A reason is listed only if four refits of the model with other seeds also put it in their top three; 95.7% of the reasons for declined development applicants pass that check. The notice then explains how to correct wrong information, how to ask a member of staff to review the decision, and which single changes would have been enough for approval, each checked by re-scoring the application. [Reason stability](reports/15_explanation_stability/explanation_stability.md)

The fictional declined example scores 59.16% and is declined. Its reasons are the credit record, debt compared with income and the loan purpose. The approved example differs only in existing debt (£5,000 instead of £19,000) and scores 42.01%.

Leave savings blank only for an account holder whose balance is unknown. Blank savings and address tenure use the typical values fitted in the saved pipeline, and the notice says which value was used. Applicants without a savings account need a recorded zero balance, and unemployed applicants need zero current-job tenure. Required fields, unsupported categories and invalid numbers produce a validation message, and loan terms are restricted to 12, 24, 36, 48, 60 or 72 months.

The software tests check the code's behaviour, such as exact explanations, notice wording rules and the cutoff policy. They do not measure how well the model predicts; that comes from the held-out results and, at the end, the reserved test split.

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

The command only reads `data/processed/train.csv`. It compares a dummy classifier with logistic regression using the same five shuffled, stratified folds. Each fold fits its own preprocessing. I use 0.5 as the development reference and will justify the final cutoff before the reserved evaluation.

The command saves:

- `reports/01_baseline/baseline_results.md`: methods, validation scores, errors and limitations.
- `reports/01_baseline/baseline_cv_folds.csv` and `reports/01_baseline/baseline_cv_summary.csv`: fold metrics and their summaries.
- `reports/01_baseline/baseline_oof_predictions.csv`: one held-out fold prediction per training applicant, with separate audit columns.
- `reports/01_baseline/baseline_calibration.csv`: fixed probability bins for a later calibration assessment.
- `reports/01_baseline/baseline_metadata.json`: settings, input and source hashes, package versions and fitted feature names.
- `models/logistic_baseline.joblib`: the preprocessing and logistic model refitted on all training rows. This small baseline artifact is stored directly in Git and can be regenerated by the training command.
- `models/logistic_baseline_shap_reference.json`: transformed development means and provenance for the live SHAP explanation, generated after the fitted model is saved.
- `models/logistic_baseline_lime_reference.json`: transformed development statistics and provenance for reproducing the offline LIME comparison.

The saved pipeline is fitted on all training rows and is used by the local app. The reported validation scores use held-out fold predictions. I keep the final test split out of preprocessing, model and threshold selection.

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

Average precision is the primary ranking measure for this comparison, alongside ROC-AUC and the error metrics. The earlier "PR-AUC" tolerance has not been applied because its definition still needs clarification. Logistic regression and the shallow tree are eligible candidates under the intrinsic-interpretability constraint; random forest and conventional boosting are performance benchmarks. No final model or lending threshold has been selected. The original baseline outputs remain separate.

## Live SHAP reference

The saved reference can be rebuilt from the existing development model without retraining it:

```bash
python -m src.explain.explain_shap --train-file data/processed/train.csv --model-path models/logistic_baseline.joblib --reference-path models/logistic_baseline_shap_reference.json
```

This command reads development data only. The app loads the resulting reference and checks its model hash and feature order before explaining a score. A missing or mismatched reference needs rebuilding for the matching saved model. The exact coefficient calculation and SHAP calculation use different starting points and are labelled separately. [SHAP explanation report](reports/10_explanations/shap_explanations.md)

## Offline LIME comparison

```bash
python -m src.explain.explain_lime
python -m src.explain.compare_explanations
```

I have retained these commands, the LIME reference, tests and saved results so the explanation choice can be reviewed and reproduced. LIME runs through this separate experiment rather than during ordinary app scoring. The first command rebuilds its aggregate reference from the saved model and development split without refitting the predictor. The comparison uses the same saved logistic model, applicant inputs and 47 transformed features for both methods. It checks LIME's local approximation error, agreement on the main positive reason groups and variation across seeds 42 to 46, with an additional check on fresh mathematical neighbours. Five seeds on three selected examples are a sensitivity check, not a guarantee of explanation stability across all applicants. The reserved test split is not used. [Comparison methods, results and limitations](reports/10_explanations/explanation_comparison.md)

LIME fits a local linear surrogate to class-1 probabilities using 5,000 synthetic neighbours per run. Its weighted fitting-neighbourhood score measures fit to those generated points, not held-out credit-risk accuracy. SHAP values use log-odds, while LIME contributions use probability units and a different starting point. I compare reason groups and directions without treating their numerical sizes as interchangeable. Independent perturbations can break one-hot category and income-ratio relationships; the generated vectors are not necessarily valid loan applications or causal interventions.

## Income ratio comparison

```bash
OMP_NUM_THREADS=1 python -m src.studies.compare_ratios
```

This compares the same logistic regression with both income ratios and without either ratio. Raw income, debt and expenses stay in both variants. The five training-data folds, preprocessing and model settings are otherwise identical; imputation and scaling are fitted inside each fold.

The command saves `reports/03_income_ratios/ratio_ablation.md`, `ratio_cv_folds.csv`, `ratio_cv_summary.csv`, `ratio_oof_predictions.csv`, `ratio_calibration.csv` and `ratio_metadata.json` in `reports/03_income_ratios/`. It uses only the training split and does not refit or replace a saved model.

Mean average precision is 0.6526 with both ratios and 0.6430 without them; ROC-AUC is 0.8257 and 0.8242 respectively. This supports keeping the ratios for further logistic-regression development. It tests them together, so it does not show which ratio contributes more. Final feature, model and threshold choices remain open.

## Baseline design

For this baseline, I'm leaving out the ID, target and the five attributes marked protected in the data dictionary. I keep those attributes separately for the fairness audit. Missing savings use the median among account holders in the training fold, while genuine zeros are preserved before scaling. Missing address history uses the training-fold median. The pipeline adds two income ratios, scales numeric features, maps Yes/No to 1/0 and one-hot encodes the other categories. Unsupported categories raise an error.

`No account` and `No credits taken` stay as separate categories. The reference levels are listed in `src/core/preprocessing.py` and the metadata. The joint ratio comparison is recorded above. Ordinal encoding remains open.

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

The model-comparison and experiment reports record the stage at which each comparison was run. The ratio comparison, class weighting, calibration review and initial fairness audit have since been completed. The final model and cutoff, any further fairness action and the reserved test evaluation remain open. Current development decisions are in `DECISIONS.md`.

## Further false-flag experiments

```bash
MPLBACKEND=Agg python -m src.studies.review_threshold_options
OMP_NUM_THREADS=1 python -m src.studies.tune_logistic_policy --review-date 2026-11-20
```

I compared the current cutoff with 60%, 65%, 70% and 80%, recording false flags, missed defaults and errors across the five audit attributes. I also compared the saved model scores at a common false-flag budget. Those cutoffs were selected and described on the same development predictions, so this is exploratory evidence. The proposed review bands describe workload and recorded outcomes; they do not establish that human review would correct the errors. [Cutoff options and proposed review route](reports/07_cutoff_options/threshold_options.md)

I tested a small logistic-regression search with five outer folds and three inner folds. The six candidates combine C values of 0.1, 1 and 10 with either the existing features or two additional log-transformed income ratios. Settings and a cutoff targeting a 5% inner false-positive rate are chosen using only each outer fold's training rows. The outer assessment applies that cutoff without retuning it on the outer outcomes. The comparator uses the original C=1 model and its own inner-selected cutoff. [Nested logistic study](reports/08_nested_logistic/tuning_logistic_policy.md)

The plan is recorded in [the study protocol](reports/07_cutoff_options/false_flag_study_protocol.json). The 5% target remains a discussion allowance. Earlier exploration used the same development sample, and the transferred cutoff does not guarantee a 5% error rate on the outer folds or future records. These experiments leave the saved live model, its SHAP reference and the provisional app cutoff unchanged. I will settle the error allowance, model and review route before evaluating the reserved test split.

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

Together the inputs identify housing status with a held-out AUC of 0.88 but sex with only 0.56. Among applicants who repaid, 88% of the score gap between renters and mortgage holders comes from expenses compared with income. Removing years at the current address, the strongest proxy that is not an affordability or credit-record input, moved the housing gap by only 0.15 points, so I kept the selected model. I rejected separate cutoffs by group. My response is a person checking close declines and declines of unemployed and zero-hours applicants, which would reach 119 of the 178 development false flags, plus monitoring of group gaps.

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
