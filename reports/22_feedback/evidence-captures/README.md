# Screenshot evidence — 27 November 2026

**Newest first:** [8 December](2026-12-08/README.md) (the current app, 643 tests in the project and a fresh installation; my report's appendix uses these) · [7 December](2026-12-07/README.md) (the explanation charts) · [6 December](2026-12-06/README.md) · [30 November](2026-11-30/README.md). The rest of this page records the 27 November captures, which show the broad repayment rule replaced on 6 December.

Two screenshots, numbered 11 and 12, accompany the earlier six app screenshots. The text logs record the tests run in VS Code on 27 November. These are historical captures of the broad repayment rule, replaced by the narrow guard on 6 December.

| Evidence | What it records |
| --- | --- |
| [Full test suite](terminal-logs/full-tests-terminal.txt) | Complete software suite: 481 passed in 89.07 seconds. The command uses the project .venv interpreter. |
| [Repayment regression tests](terminal-logs/repayment-tests-terminal.txt) | Nine repayment regressions passed, including £13,000 income / £1 million loans at all six terms and exact-equality boundaries. |
| [Customer workflow tests](terminal-logs/workflow-tests-terminal.txt) | Seven selected workflow checks passed: input validation, clearing old results, binary decisions without staff controls, and current-notice downloads. |
| [Explanation tests](terminal-logs/explanation-tests-terminal.txt) | 31 LIME and global-SHAP software checks passed. These check explanation behaviour and safeguards, not predictive accuracy. |
| [11-current-policy-fairness.jpg](11-current-policy-fairness.jpg) | Historical 27 November combined-policy development audit: 810 detected defaults, 704 false flags, FPR 19.70%, recall 66.07%, group denominators and small-class warnings. |
| [12-invalid-income-field.jpg](12-invalid-income-field.jpg) | The app rejects zero income and displays a message beside the income field. The guidance identifies gross yearly income before tax. |
| [Application policy source](../../../src/model/application_policy.py) | Updated since capture: contains the current narrow guard and the retained historical broad check, with exact-fraction boundary calculations and separate model and repayment reasons. |

## Reading the results

The focused groups are selected tests from the same suite; do not add their counts to 481 as if they were different tests. The full run passed in 89.07 seconds; the selected repayment, workflow and explanation runs passed in 0.91, 3.02 and 2.22 seconds respectively. Runtime differences are not a model-performance comparison.

The terminal prompt shows Anaconda base, but the command explicitly uses `.venv/bin/python`; the verbose repayment and workflow headers confirm Python 3.12.2 from the project environment. No environment packages were changed for these runs.

The fairness screen is subsequent development evidence for the broad combined application policy introduced on 27 November. It is not independent final validation. The frozen model-only development figures remain 511 detected defaults / 178 false flags, and the reserved model-only figures remain 130 / 49. That broad rule materially increased development false flags; the narrow guard adopted on 6 December adds no development declines, as recorded in [study 26](../../26_repayment_guard/repayment_guard.md). The captures do not establish that the prototype is suitable for real lending.

The earlier app captures 01–06 remain in `../browser-evidence/` in the project, and in the same dated University Screenshots folder as these additions. They show the approved notice, exact calculation, waterfall, LIME residual, global SHAP and excessive-loan decline. Project source, trained models, data and frozen results were verified unchanged during the 27 November evidence capture.

Later evidence is in [2026-11-30/](2026-11-30/README.md) (601 tests after the SHAP bar chart replaced the waterfall) [2026-12-06/](2026-12-06/README.md) (635 tests and the app on 6 December) [2026-12-07/](2026-12-07/README.md) (636 tests and the explanation charts listing the same 20 reasons) and [2026-12-08/](2026-12-08/README.md) (643 tests in the project and a fresh installation, and the current app, used in the report's appendix). The [current-version check](2026-12-06/current-version-check/README.md) records an earlier 625-test run as raw output with source fingerprints.

The accompanying `terminal-logs/` directory holds the four recorded test outputs. Machine-specific path prefixes are shown as `$PROJECT_ROOT` in these copies of the logs and capture manifest. `capture_manifest.json` records the dimensions and SHA-256 hashes of the two retained JPEGs.
