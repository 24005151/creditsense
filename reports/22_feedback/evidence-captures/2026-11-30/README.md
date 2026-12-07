# Software test evidence, 30 November 2026

The full-suite run used CreditSense commit `2f33ed1`. That was an earlier local version of commit `9240df4`, the one on GitHub; the amendment only replaced local folder paths in the study 21 evidence, so the tested code is identical (Entry 53). The focused repayment rerun on 30 November 2026 used the local working tree after the SHAP chart change. Both runs used the project's Python 3.12 environment and exited successfully. The screenshots show the saved terminal output open in VS Code.

| Run | Result | Evidence |
| --- | --- | --- |
| Full software suite | 601 passed in 106.04 seconds | [Screenshot](full-suite-vscode.jpg) · [Terminal output](full-suite-terminal.txt) |
| Focused repayment and app workflow checks | 10 passed in 11.92 seconds, 55 deselected | [Screenshot](repayment-regressions-vscode.jpg) · [Terminal output](repayment-regressions-terminal.txt) |

The focused run covers a £1 million request on £13,000 yearly income across all six loan terms, cases that land exactly on the repayment boundary, and the reason displayed when the repayment rule declines a request that the model would approve. The focused tests are included in the full suite.

The focused run uses `--no-header` to keep local account paths out of the evidence. Both runs used `LOKY_MAX_CPU_COUNT=1`, `OMP_NUM_THREADS=1` and `PYTHONDONTWRITEBYTECODE=1`. These runs check software behaviour. The separate [reserved-test evaluation](../../../19_final_test/final_evaluation.md) records predictive performance.
