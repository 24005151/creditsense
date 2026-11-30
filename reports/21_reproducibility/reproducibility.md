# EDA and fresh environment verification

Verification date: 26 November 2026

The notebook output and run records replace the absolute path to the temporary verification directory with `<verification-root>`. The rest of each path and the recorded results are preserved. Checksums in the later experiment preservation records refer to the original files.

The corrected EDA notebook and current project were checked in a separate Python 3.12.2 environment on macOS arm64. The environment did not inherit system or user site packages. Runtime and development dependencies were installed from the project's unchanged requirements files using the public PyPI index. The original project `.venv` was not modified.

## Notebook correction and execution

The first code cell looked for `src/config.py`, which no longer exists after the source reorganisation. It now checks `src/core/config.py`. The corrected locator finds the project when the notebook starts from either the repository root or its `notebooks/` folder.

All 10 code cells executed in order in the new environment, with no error outputs and two actual plot outputs. The notebook read only the 4,800-row development split and the data dictionary; the execution guard rejected every other CSV path. No reserved predictive assessment was run. Markdown, dated observations, cell IDs and notebook metadata were preserved; only the locator source line, execution counts and actual cell outputs changed. The executed notebook was then copied back to the original project.

A private temporary kernel specification pointed to the verification interpreter; no global kernel registration was added. The notebook retains the normal project kernel metadata, and its first cell prints the interpreter actually used. For normal work in VS Code, select the project `.venv` kernel and use Run All. The verification outputs accurately show the separate interpreter used for this check.

[Execution receipt](eda-execution.json) · [Execution output](eda-run.txt) · [Numeric distributions](eda-cell-7-plot.png) · [Age distribution](eda-cell-11-plot.png)

The PNG files are actual notebook plot outputs, not screenshots of VS Code.

## Fresh installation and software tests

The separate environment was created without system site packages, and only the declared runtime and development requirements were installed. The installation completed successfully. The [dependency check](pip-check.json) reported no broken requirements. The installed-package record contains 98 distributions; all 11 checked project/library modules loaded from the isolated environment. The full suite passed **399 tests in 143.68 seconds**.

The full suite tests software behaviour and includes temporary model-fitting tests and structural split checks. It did not retrain or replace the saved predictor, tune the frozen cut-off or repeat the real reserved predictive evaluation.

[Installation log](install.log) · [Full test output](software-tests.txt) · [Installed environment and module locations](installed-environment.json) · [Verified package versions](requirements-verified-macos-arm64-py312.txt)

The package-version file records this complete observed macOS arm64/Python 3.12.2 environment. It is an optional reproduction reference, not proof of installation on Windows, Linux or other Python versions. The original runtime and development requirements remain unchanged.

## Application startup and behaviour

The unchanged app was launched locally from the clean project copy on `127.0.0.1:7864`, with external sharing disabled. Its home page returned HTTP 200. The official Gradio client called the actual queued application endpoint. Separate guards in both the server and checker blocked applicant CSV reads and pipeline/credit-model fitting; both recorded zero attempts.

| Check | Route | Observed result |
| --- | --- | --- |
| Approved fictional example | Real HTTP/API | 42.01%; Approved; plain applicant notice |
| Review fictional example | Real HTTP/API | 59.16%; Awaiting staff review; no premature refusal |
| Known development false flag | Real HTTP/API | 55.54%; Awaiting staff review; plain pending notice |
| Zero income | Real HTTP/API | Clear validation message; no score, notice or stale plot |
| Corrected valid input after error | Real HTTP/API | Approved result restored at 42.01% |
| Fixed fictional high-risk case | Direct workflow callback | 99.72%; Declined; plain notice with correction/review route |
| Unsupported 18-month term | Direct callback | Rejected; no assessment or stale notice |
| Input edits | Direct clear callback and event-wiring inspection | Score, plots, notice, download and staff result cleared |
| Explicit staff decline | Direct review callback | A reason was required; final decline notice issued only after that action; model score unchanged |
| Requested notice file | Direct request-only callback | Text file matched the current notice; temporary check file removed |

The API returned 35 data outputs from the 38 UI outputs because session state and ordinary buttons are not exposed in that response. The callback checks are separately identified: they are not browser interaction or a public end-to-end file-download test. Six captured notices were checked for technical terms, percentages, scores and raw feature names. Passing these checks does not establish applicant comprehension or real review effectiveness.

[Application check output](app-smoke.txt) · [Detailed results and notices](app-smoke/app-check.json) · [Server guards](server-guard.json)

The temporary verification server was stopped after the checks. Existing user application sessions were not stopped.

## Preservation and limits

The saved EBM, seed refits, SHAP background, policies, decision source and final-evaluation records remain unchanged. Both copies of the data match their starting hashes. The original interpreter, virtual-environment configuration and installed-package set match the pre-check record. No GitHub commit or push was made.

[Preservation check](preservation-check.json)

These checks establish reproducibility of the EDA and the tested local application behaviours in the recorded environment. They are separate from the [already completed frozen reserved evaluation](../19_final_test/final_evaluation.md) and do not change its 130 detected defaults, 49 false flags, 177 missed defaults or 844 correct non-default decisions. The model card, regulatory assessment and proposed monitoring plan remain in [study 20](../20_responsible_ai/model_card.md).
