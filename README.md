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

I have compared the logistic baseline, shallow tree, random forest and gradient-boosting benchmark using training-data cross-validation, with data preparation fitted inside each fold. The local app now uses the saved logistic pipeline to score an applicant and show the technical calculation and a draft applicant notice. Logistic regression and the 50% cutoff remain development choices while I await tutor feedback on 18 November. Final model and cutoff selection are still open.

## Setup (macOS)

Open the repository folder in VS Code and run these steps from its integrated terminal. Activate `.venv` in each new terminal session.

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt -r requirements-dev.txt`
3. `python -m src.make_split`
4. `python -m pytest`
5. `python app.py`, then open http://127.0.0.1:7860

## Local application

Enter the 20 applicant inputs or load one of the fictional examples. The app loads `models/logistic_baseline.joblib`, which includes the fitted data preparation and logistic regression. Scoring an applicant uses that saved pipeline and does not fit a new model or read either data split.

The result shows the estimated risk of default within 24 months and whether it meets the provisional 50% cutoff. The technical explanation includes all 47 transformed feature contributions, their total and the intercept. Contributions add to the log-odds score before it is converted to a probability. The applicant notice uses the positive contributions for that record to describe the main reasons for a flag.

The fictional flagged example scores 58.45%. Changing its existing debt from £19,000 to £5,000 gives 43.27%, with all other entered details unchanged. Both are demonstrations using the saved development model.

Leave savings blank only for an account holder whose balance is unknown. Blank savings and address tenure use the medians already fitted in the saved pipeline, and the result explains when those values were used. Applicants without a savings account need a recorded zero balance, and unemployed applicants need zero current-job tenure. Required fields, unsupported categories and invalid numeric entries produce a validation message. Loan terms are restricted to the dictionary values of 12, 24, 36, 48, 60 or 72 months in both the form and pipeline validation.

The scoring code does not write applicant records to project files. Use fictional records for this local coursework prototype. The final model, cutoff and decline policy still need justification before the reserved test evaluation.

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
| `src/` | Data preparation, model comparisons and individual predictions |
| `tests/` | Checks for the split, pipelines, comparisons and app |
| `notebooks/` | Exploration of the development data |
| `data/raw/` | Supplied synthetic applications and data dictionary |
| `data/processed/` | Reproducible training and reserved test splits |
| `models/` | Saved fitted pipelines used for predictions and comparisons |
| `reports/` | Results, supporting CSVs, metadata and figures |
| `notes/` | Preprocessing and deployment records |
| `DECISIONS.md` | Dated decisions and current open choices |

Use the [report index](reports/README.md) to find the latest analysis and its supporting outputs.

## Working notes

- `DECISIONS.md`: decisions, evidence and outstanding choices.
- `notes/preprocessing_plan.md`: implemented preprocessing, supporting evidence and comparisons still to run.
- `notes/deployment_log.md`: deployment history and agreed local route.

## Baseline training and reproduction

From the project root, with `.venv` activated:

```bash
python -m src.train_baseline
python -m pytest
```

The command only reads `data/processed/train.csv`. It compares a dummy classifier with logistic regression using the same five shuffled, stratified folds. Each fold fits its own preprocessing. I use 0.5 as the development reference and will justify the final cutoff before the reserved evaluation.

The command saves:

- `reports/baseline_results.md`: methods, validation scores, errors and limitations.
- `reports/baseline_cv_folds.csv` and `reports/baseline_cv_summary.csv`: fold metrics and their summaries.
- `reports/baseline_oof_predictions.csv`: one held-out fold prediction per training applicant, with separate audit columns.
- `reports/baseline_calibration.csv`: fixed probability bins for a later calibration assessment.
- `reports/baseline_metadata.json`: settings, input and source hashes, package versions and fitted feature names.
- `models/logistic_baseline.joblib`: the preprocessing and logistic model refitted on all training rows. This small baseline artifact is stored directly in Git and can be regenerated by the training command.

The saved pipeline is fitted on all training rows and is used by the local app. The reported validation scores use held-out fold predictions. I keep the final test split out of preprocessing, model and threshold selection.

## Model family comparison

```bash
OMP_NUM_THREADS=1 python -m src.compare_models
```

This compares the dummy, logistic regression, a shallow decision tree, random forest and histogram-based gradient boosting on the same five training-data folds. Each fold fits its own imputation. Logistic regression uses scaling; the tree models use the same features and category encoding without numeric scaling. The initial settings are fixed, with no tuning search. The final test split is not used.

The command saves:

- `reports/model_comparison.md`: methods, scores, errors and the interpretation limits.
- `reports/comparison_cv_folds.csv` and `reports/comparison_cv_summary.csv`: fold scores and summaries.
- `reports/comparison_oof_predictions.csv`: held-out predictions and separate audit columns.
- `reports/comparison_calibration.csv`: probability bins for calibration analysis.
- `reports/comparison_metadata.json`: model settings, preprocessing details, source and data hashes.
- `reports/decision_tree_rules.txt`: the full refitted tree rules in original numeric units, with imputation details.
- `models/decision_tree_comparison.joblib`: the refitted comparison tree and its preprocessing.

Average precision is the primary ranking measure for this comparison, alongside ROC-AUC and the error metrics. The earlier "PR-AUC" tolerance has not been applied because its definition still needs clarification. Logistic regression and the shallow tree are eligible candidates under the intrinsic-interpretability constraint; random forest and conventional boosting are performance benchmarks. No final model or lending threshold has been selected. The original baseline outputs remain separate.

## Income ratio comparison

```bash
OMP_NUM_THREADS=1 python -m src.compare_ratios
```

This compares the same logistic regression with both income ratios and without either ratio. Raw income, debt and expenses stay in both variants. The five training-data folds, preprocessing and model settings are otherwise identical; imputation and scaling are fitted inside each fold.

The command saves `reports/ratio_ablation.md`, `ratio_cv_folds.csv`, `ratio_cv_summary.csv`, `ratio_oof_predictions.csv`, `ratio_calibration.csv` and `ratio_metadata.json` in `reports/`. It uses only the training split and does not refit or replace a saved model.

Mean average precision is 0.6526 with both ratios and 0.6430 without them; ROC-AUC is 0.8257 and 0.8242 respectively. This supports keeping the ratios for further logistic-regression development. It tests them together, so it does not show which ratio contributes more. Final feature, model and threshold choices remain open.

## Baseline design

For this baseline, I'm leaving out the ID, target and the five attributes marked protected in the data dictionary. I keep those attributes separately for the fairness audit. Missing savings use the median among account holders in the training fold, while genuine zeros are preserved before scaling. Missing address history uses the training-fold median. The pipeline adds two income ratios, scales numeric features, maps Yes/No to 1/0 and one-hot encodes the other categories. Unsupported categories raise an error.

`No account` and `No credits taken` stay as separate categories. The reference levels are listed in `src/preprocessing.py` and the metadata. The joint ratio comparison is recorded above. Ordinal encoding remains open.

## Class weighting and group errors

```bash
OMP_NUM_THREADS=1 python -m src.compare_class_weights
```

This compares unweighted and balanced logistic regression on the same five training-data folds, with both income ratios. The report records ranking scores, probability error and the first fairness check by sex. Unweighted logistic regression is the reference for further calibration and cutoff comparisons. [Class-weighting report](reports/class_weighting.md)

## Calibration and cutoff review

```bash
MPLBACKEND=Agg python -m src.review_validation
```

This reads the saved class-weighting validation predictions and produces a calibration chart, cutoff comparisons at common false-flag budgets and group errors by sex. [Validation review](reports/calibration_and_cutoffs.md)

The fictional applicant example shows how the saved logistic model's transformed inputs add up to its score. It includes a draft notice for the prototype. [Worked applicant example](reports/applicant_example.md)

The model-comparison and experiment reports record the stage at which each comparison was run. The ratio comparison, class weighting, calibration review and initial fairness audit have since been completed. The final model and cutoff, any further fairness action and the reserved test evaluation remain open. Current development decisions are in `DECISIONS.md`.

## Development failure example

```bash
OMP_NUM_THREADS=1 python -m src.review_failure_case
```

This reconstructs the validation-fold model for the false flag closest to the provisional 50% cutoff. It reads development data, saved baseline outputs and the saved app model. It does not load the reserved test split. The report separates the held-out prediction from the current app score, whose fitted model includes this record. It saves the selected inputs, all 47 contributions and reconstruction metadata without replacing the saved model. [Development failure example](reports/failure_case.md)
