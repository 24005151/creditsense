---
title: CreditSense
sdk: gradio
sdk_version: "6.27.0"
app_file: app.py
python_version: "3.12"
pinned: false
---

# CreditSense

Credit default risk prototype for COM300 Applied Artificial Intelligence.

## Deployment route

The assessment app will run locally in Gradio. Dr Kovvuri approved this route because of the Hugging Face deployment issues and confirmed that it is marked the same as a hosted Space. See `notes/deployment_log.md` for the attempts and current plan.

The current `app.py` is a smoke-test interface that echoes income. It does not yet predict default risk or generate explanations or decline notices.

## Setup (macOS)

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt -r requirements-dev.txt`
3. `python -m src.make_split`
4. `python -m pytest`
5. `python app.py`, then open http://127.0.0.1:7860


## EDA in VS Code

1. Open this project folder and `notebooks/01_eda.ipynb`.
2. Select the project `.venv` Python environment using the notebook kernel picker. If it is missing, select the interpreter at `.venv/bin/python`.
3. Restart the kernel and run all cells. The first cell prints the executable path so the environment can be checked.
4. Use only the training split for exploration and preprocessing choices. Keep the test split for the final evaluation after model and threshold selection.

The workspace settings point Python at `.venv/bin/python`; an existing notebook kernel selection may still need changing in the picker.

## Working notes

- `DECISIONS.md`: decisions, evidence and outstanding choices.
- `notes/preprocessing_plan.md`: proposed preprocessing and validation steps.
- `notes/deployment_log.md`: deployment history and agreed local route.

Next implementation step: build a preprocessing pipeline and compare a dummy classifier with logistic regression using cross-validation on the training split.
