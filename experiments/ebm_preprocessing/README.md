# EBM preprocessing checks

This is a separate six-variant development experiment. It does not replace the saved app pipeline, predictor, cut-off, SHAP/LIME references or repayment rule. It uses 4,800 development records; no new reserved evaluation is performed.

Read [the results report](../../reports/24_preprocessing_check/preprocessing_check.md) for the current-code audit, missingness diagnosis, primary/secondary errors, individual reversals, group consequences and limitations.

The [evidence index](../../reports/24_preprocessing_check/evidence.md) links the generated figure, real training/test logs and verification receipt. A new terminal capture was unavailable; the plot and logs are labelled accurately.

| File | Purpose |
| --- | --- |
| `models.py` | Six fixed EBM preprocessing representations, preserving original financial directions and raw-input checks |
| `protocol.json` | Settings and comparisons recorded before fitting |
| `run.py` | Five outer / three inner folds, fitting-only medians, inner cut-offs, group metrics and fictional stress cases |
| `audit.py` | Current-model missingness/error counts and actual application-boundary checks; no predictor fitting |
| `verify.py` | Independent reconstruction of saved fit memberships, inner cut-offs and reported arithmetic |
| `report.py` | Generate the readable report and figure from saved results; no fitting |
| `../../tests/test_ebm_preprocessing_experiment.py` | Twelve representation, imputation, schema, clone and reserved-input isolation checks |
| `results/inner_oof_predictions.csv` | All inner held-out probabilities for reproducible threshold selection |
| `results/oof_predictions.csv` | One outer held-out probability per development row per variant, with three decision regimes |
| `results/fit_events.csv` | Fitting-row hashes, learned medians, feature counts, direction checks, warnings and times |
| `results/inner_thresholds.csv` | Each inner cut-off, denominator, budget and inner metrics |
| `results/summary.csv` | Pooled outcomes plus fold means/SDs and paired differences from the EBM control |
| `results/fold_metrics.csv` | Per-fold outcomes for each variant, policy and allowance |
| `results/group_metrics.csv` | Five-attribute sizes/default/decline/error rates, denominators and uncertainty |
| `results/stress_results.csv` | Fictional cases with separate model and repayment-rule decisions; no accuracy labels |
| `results/current_missingness_audit.csv` | Where missing inputs occur among current default-label false flags |
| `results/validation_boundaries.json` | Fractional counts and boolean numeric inputs rejected by the actual current application |
| `results/individual_changes.csv` | Applicant decision reversals rather than only net totals |
| `results/run_started.json` | Before-fit source/protocol and protected-artifact fingerprints |
| `results/metadata.json` | Recorded input reads, versions, timing and control reproduction |
| `results/verification.json` | Independent saved-result reconstruction outcome |

With the existing virtual environment active, from the project root:

```bash
python -m pytest -p no:cacheprovider tests/test_preprocessing.py tests/test_ebm_preprocessing_experiment.py -q
python -m experiments.ebm_preprocessing.verify
python -m experiments.ebm_preprocessing.audit
MPLCONFIGDIR=/tmp/creditsense-mpl python -m experiments.ebm_preprocessing.report
```

To refit the entire comparison, use a separate project copy with the recorded `experiments/ebm_preprocessing/results` folder omitted. Keep the existing results and saved models intact. Run:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m experiments.ebm_preprocessing.run
```

The training command refuses an existing results directory. The before-fit hash receipt identifies the exact training source. The audit, verifier and reporting scripts are subsequent checks; adding them did not alter the already-recorded fitting source. No command above publishes to GitHub.
