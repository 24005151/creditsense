# Current-version software evidence — 6 December 2026

This local run checks the working tree after the narrow repayment guard, LIME reason-name changes, hidden global SHAP image label and corrected constraint-test assertion. It supersedes the earlier 612-test run as software evidence for this version. No app screenshots were taken for this check. The [6 December captures](../README.md) were retaken afterwards and show the current app and a separate 625-test run, so the capture fingerprints in `verification.json` describe the set they replaced.

| Check | Result | Evidence |
| --- | --- | --- |
| Full software suite | 625 passed in 106.66s (0:01:46); exit status 0 | [Raw terminal output](full-suite-terminal.txt) |
| Source preservation during the run | 0 changed files among 148 fingerprinted software/configuration files | [Verification record](verification.json) |
| Frozen artifacts, data and earlier captures | 0 changed files among 47 fingerprinted files | [Verification record](verification.json) |

The command ran from the project root in the existing `.venv`, with Python 3.12.2:

```bash
LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg .venv/bin/python -m pytest -q --no-header --color=no
```

`verification.json` records package versions, the raw log's SHA-256, source fingerprints, before/after preservation results and the local working-tree status. The base commit was the 30 November commit, now `a33449e`; the tested changes were uncommitted, so that commit alone does not identify the tested version. The recorded source hashes identify it. The review date follows the project's Europe/London session date, and runtime is measured by the test runner.

The corrected regional-income test asserts the constraint result's `passed` field and shows the full result on failure. It no longer accepts a non-empty result dictionary as proof of success. The full suite includes the five focused leakage and consistency checks; their counts must not be added to the suite total.

This is an existing-environment software check, not a fresh installation, new screenshot session or measurement of predictive performance. No reserved predictive evaluation was invoked. The frozen model, references, cut-off, saved final evaluation, data and earlier captures were checked as unchanged bytes across the run.

All changes and evidence remain local; nothing was committed or uploaded to GitHub.
