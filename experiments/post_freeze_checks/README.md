# Post-freeze side experiments

Extra experiments run after the selected model was frozen and tested (26 November 2026). They record which other
approaches were tried and what they showed. **They do not change the submitted model, its cutoff, the reports or the
app.**

## What it touches

| | |
|---|---|
| Reads | `data/processed/train.csv` (the 4,800 development rows) and, for one check, `reports/14_final_model/final_model_oof_predictions.csv` |
| Never opens | `data/processed/test.csv` (the reserved test set) |
| Imports, unchanged | `src/core/config.py`, `src/core/preprocessing.py`, `src/model/final_model.py` |
| Writes | only inside `experiments/post_freeze_checks/results/` |
| Proves it | `run_all.py` fingerprints every project file outside this folder before and after, and reports any change |

## The experiments

| Script | Question |
|---|---|
| `exp0_baseline_check.py` | Is this folder's baseline exactly the project's selected model? (Must pass before anything else is trusted.) |
| `exp1_region_income.py` | Does adjusting income for region help? (Data dictionary: income is not adjusted for region.) |
| `exp2_feature_removal.py` | Does removing low-value inputs help? One at a time; the weakest 3/5/8 chosen inside each fold; and the two weak proxy inputs (address tenure, dependents) with their effect on the audited gaps. |
| `exp3_new_features.py` | Do new features built from existing columns help? Includes a 10-pair model as a reference. |
| `exp4_combined_models.py` | All helpful changes combined, run through the EBM, the EBM with pairs, logistic regression and boosting. |
| `exp5_self_declared_fields.py` | Would the model be better without the fields the app takes on the applicant's word (credit history, previous declined application, current account status, loan purpose, guarantor)? One at a time, the three a lender would look up together, and all five. Run on 7 December 2026. |
| `exp6_renter_false_flags.py` | What would a lower cut-off cost, and can renters who would repay be declined less often without deciding by housing? The current model at other cut-offs and where standard rules would put it, then reweighing and controlling for housing in training, judged at the same number of false flags. Run on 7 December 2026. |

Every comparison uses the project's folds (seed 42) plus five extra fold splits (seeds 1-5), the project's 5%
false-flag rule (178 false flags) and the project's EBM settings and direction rules.

## How to run (VS Code on a Mac)

1. Put this folder at `experiments/post_freeze_checks/` inside the project, so that
   `experiments/post_freeze_checks/common.py` exists.
2. Open the VS Code terminal (Ctrl + `) and check you are in the project folder: `pwd` should end in `creditsense`.
3. Activate the project environment: `source .venv/bin/activate`
4. Optional, keeps `main` untouched: `git switch -c post-freeze-checks`
5. Quick run first (project folds only): `python experiments/post_freeze_checks/run_all.py --quick`
   (about 7 minutes on a 2-core test machine; usually faster on a recent Mac)
6. Full run (all six fold splits): `python experiments/post_freeze_checks/run_all.py`
   (fits about four times as many models as the quick run; previously saved scores are reused)
7. Check the last lines say `OK: all ... project files outside this folder are unchanged`, and that `git status`
   lists only `experiments/post_freeze_checks/`.
8. Run the project's tests to confirm nothing broke: `python -m pytest`

Each experiment can also be run on its own, for example `python experiments/post_freeze_checks/exp1_region_income.py --quick`.
Saved scores are cached in `results/cache/` (ignored by Git), so re-running is quick. Delete that folder to start fresh.

## Results

- `results/RUN_RECORD.md`: when it ran, package versions, fold splits, and whether the project was unchanged.
- `results/expN_.../report.md`: a table per experiment, with `summary.csv` and `per_split.csv` beside it.
- `results/fingerprint_before.json` and `fingerprint_check.json`: the before-and-after file check.

## Cautions when using the results

- These are development results only. The reserved test set has already been used once and is not reopened, so
  no new version can be fairly confirmed here.
- Several changes (removing two inputs, the outgoings ratio, the combined set) were chosen after looking at results on
  these same rows, so their scores are optimistic.
- Models with feature pairs break the project's one-input-per-term design constraint; they are references only.
- The "defaults caught" count moves a lot between fold splits; AUC, average precision and Brier score are steadier.

## Leakage and consistency checks

Added on 6 December after tutor feedback. `tests/test_post_freeze_checks.py` checks that the baseline reproduces the saved final model's held-out results on the same folds, that regional medians are learned from each fold's training rows only, that each fold scores only its held-out rows, that the income-to-regional-median variant keeps one input per term and passes the constraint test, and that no experiment script opens the reserved test split. See Entry 56 in the decision log.

## How to remove it

Delete the `experiments/post_freeze_checks/` folder. Nothing else needs undoing. If a branch was made in step 4:
`git switch main`, then `git branch -D post-freeze-checks`.
