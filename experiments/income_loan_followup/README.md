# Income and loan-size follow-up

This separate development experiment compares predictors after the repayment-rule change. It does not replace the live model, cut-off, SHAP/LIME references or application policy. The original reserved sample is excluded. The results are subsequent development, not another independent final evaluation.

The [readable report](../../reports/23_model_followup/model_followup.md) explains the results, individual changes, group consequences and limitations. The [assessment check](../../reports/23_model_followup/assessment_check.md) lists the submission work still to finish.

## Commands

From the project root, with the project virtual environment activated:

```bash
python -m pytest tests/test_income_loan_followup.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.income_loan_followup.run --results-dir experiments/income_loan_followup/rerun_results
```

The training command refuses an existing output directory. `rerun_results` is an example of a new directory; keep the recorded `results` intact. Settings were fixed before this run, after earlier development exploration and the earlier reserved evaluation. The 260 base fits took about 137 seconds on the recorded machine; timing will vary.

The following commands use the recorded `results` directory. They do not fit a predictor:

```bash
python -m experiments.income_loan_followup.verify
python -m experiments.income_loan_followup.diagnostics
MPLCONFIGDIR=/tmp/creditsense-mpl python -m experiments.income_loan_followup.report
```

`diagnostics` deliberately selects a current development error and explores higher cut-offs after the main comparison. It regenerates only those diagnostic files, not the fitting results. `report` regenerates the Markdown report and scientific figures; the assessment check is maintained separately. None of these commands pushes to GitHub.

## Where the code and evidence are

| File | Purpose |
| --- | --- |
| `protocol.json` | Comparison settings, primary allowance, selection rules and limits recorded before fitting |
| `models.py` | Two cashflow calculations and all fixed estimator settings |
| `run.py` | Outer/inner folds, training-only preprocessing and selection, stress checks and saved metrics |
| `history.py` | Re-check earlier saved development predictions by ID, label and fold; no fitting |
| `diagnostics.py` | Post-run current-EBM cut-off exploration and current failure example |
| `verify.py` | Independently reconstruct fit-row memberships and verify saved arithmetic |
| `report.py` | Read saved results and produce the report and figures |
| `../../tests/test_income_loan_followup.py` | Cashflow, preprocessing, tie handling, ID alignment, reserved-path rejection and rule-floor tests |
| `results/run_started.json` | Before-fit source/protocol hashes and protected artifact hashes |
| `results/metadata.json` | Packages, input read log, timing, control reproduction and scope |
| `results/fit_events.csv` | Candidate, fold, original fitting-row hash, feature count, time and warnings |
| `results/inner_thresholds.csv` | Each outer fit's inner allowance, denominator, cut-off and inner metrics |
| `results/selection.csv` | EBM configuration chosen separately inside each outer training partition |
| `results/oof_predictions.csv` | 4,800 outer predictions per procedure with all three decision regimes |
| `results/summary.csv` | Pooled outcomes, fold mean/SD and paired differences from the EBM control |
| `results/fold_metrics.csv` | Each procedure, regime and policy in each outer fold |
| `results/group_metrics.csv` | All five audit attributes, denominators, default/decline/FPR/FNR and uncertainty |
| `results/stress_results.csv` | Fictional loan sweeps and exact-boundary behaviour, separate model and rule decisions |
| `results/historical_comparison.csv` | Earlier saved comparisons, with original threshold scopes explicitly labelled |
| `results/current_ebm_cutoff_diagnostics.csv` | Post-run exploratory cut-off changes on reused development scores |
| `results/current_bad_case.md` | Current non-default decline, score scopes, consequences and limitations |
| `results/current_bad_case_inputs.csv` | Exactly 20 app inputs for that current failure; ID and label excluded |
| `results/current_bad_case.json` | Current score, notice, technical explanation and cashflow calculation |
| `results/verification.json` | Reconstruction-check outcome; separate from predictive model performance |

The fixed-input EBM control matches the saved earlier outer-fold predictions to numerical precision. Cashflow variants add two features; other estimator changes are complete procedure comparisons. Each new candidate is experimental. Replacing a saved model would also require matching explanation references, cut-off, documentation and validation.

The [evidence index](../../reports/23_model_followup/evidence/index.md) links the focused test log and three generated figures. The focused integration suite passed 55 tests, including the 18 new experiment checks; this is separate from the earlier 481-test full application run.
