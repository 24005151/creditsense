# Screenshot evidence — 7 December 2026

Six native window captures taken on 7 December after every explanation chart was set to list the same 20 reasons (decision log Entry 61). Images 01–02 show the saved test output opened in VS Code, in the same format as 6 December. Images 03–06 show the app running locally at 127.0.0.1:7871 in a Chrome window, for the declined example. They update 6 December images 09 and 11, which showed the eight largest SHAP reasons and LIME's ten largest inputs; the [6 December captures](../2026-12-06/README.md) are kept as the record of that day.

| Image | What it records |
| --- | --- |
| [01-charts-and-reasons-vscode.jpg](01-charts-and-reasons-vscode.jpg) | The fifteen chart checks in `tests/test_ui_charts.py` and `tests/test_chart_reset.py`, including the new check that the SHAP, native EBM and LIME charts each list the global chart's 20 reasons, largest first: 15 passed in 13.06 seconds, exit status 0. |
| [02-full-suite-vscode.jpg](02-full-suite-vscode.jpg) | Complete software suite after the change: 636 passed in 103.39 seconds, exit status 0. |
| [03-app-shap-all-reasons.png](03-app-shap-all-reasons.png) | Declined example (£13,000 over 48 months on £32,000 income), technical tab: the local SHAP chart now lists all 20 reason groups, largest first, led by repayment history (+0.73), debt compared with income (+0.40) and expenses compared with income (−0.31); the caption below says they are the same 20 as the native EBM, LIME and global SHAP charts. |
| [04-app-native-ebm-all-reasons.png](04-app-native-ebm-all-reasons.png) | Native EBM calculation for the same application, now drawn like the SHAP chart: all 20 reason groups with the same values and in the same order, because the native terms equal the SHAP values for this additive model. The table below lists the 48 native terms. |
| [05-app-lime-all-reasons.png](05-app-lime-all-reasons.png) | LIME comparison for the same application: all 20 reasons, largest first, with credit record and late payments added into repayment history (+0.117 in probability) and loan repayment compared with income marked as having no separate LIME value. The text gives LIME's fit: local estimate 61.66% against the model's 59.16%. |
| [06-app-global-shap.png](06-app-global-shap.png) | Global SHAP, unchanged: mean absolute grouped SHAP for the same 20 reason groups across the 4,800 development applications. Above it, the section that re-scores the notice's suggested changes now reads "Check the changes suggested in the notice". |

## Reading the results

The focused run is part of the full suite; do not add 15 to 636. Both runs used `LOKY_MAX_CPU_COUNT=1`, `OMP_NUM_THREADS=1` and `PYTHONDONTWRITEBYTECODE=1`, and the focused run used `--no-header` to keep local account paths out. They ran on my working tree on top of my 6 December commit (`f346486`), before these changes were committed. Later the same day the same 636 tests also passed in a fresh environment installed from `requirements.txt`, after the data split was rebuilt and matched the project's files, and the app answered a request; that run was not captured as an image. Software tests check behaviour, not predictive performance.

Only how the charts are drawn and one section heading changed. The model, its cut-off, the SHAP and LIME references, the applicant notice and the reserved result (130 defaults caught, 49 false flags, model only) are unchanged, and the reserved split was not run again. The app examples are development records scored by the model fitted on all development data, so they are not independent predictions.

## How these were captured

For 01–02, the saved logs were opened in a separate VS Code window with a fresh profile and no extensions, and only that window was captured with macOS `screencapture`. For 03–06, a script started the app and opened it in a fresh Chrome window that was not signed in; it loaded the declined example, opened the technical tab and each section in turn and scrolled, and only that window was captured. The Chrome window was taller than on 6 December so that each 20-reason chart fits in one image. No account details appear in any image.

The raw outputs are in `terminal-logs/`, and `capture_manifest.json` records image sizes and SHA-256 hashes. The images are the original captures; their pixels have not been edited. The temporary app server, browser and VS Code profile were closed afterwards, and nothing was committed or uploaded to GitHub.
