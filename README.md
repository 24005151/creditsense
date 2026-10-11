---
title: CreditSense
sdk: gradio
sdk_version: "6.30.0"
app_file: app.py
python_version: "3.12"
pinned: false
---

# CreditSense

Credit default risk prototype for COM300 Applied Artificial Intelligence.

## Setup (macOS)

1. `python3.12 -m venv .venv && source .venv/bin/activate`
2. `pip install -r requirements.txt -r requirements-dev.txt`
3. `python -m src.make_split`
4. `pytest`
5. `python app.py`, then open http://127.0.0.1:7860
