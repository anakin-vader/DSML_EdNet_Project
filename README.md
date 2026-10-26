# Early Student Disengagement Prediction (EdNet-KT4)

Predicts **future inactivity** (a behavioural proxy for disengagement; EdNet has no confirmed dropout labels) from a student's early activity, compares Logistic Regression, Random Forest and Gradient Boosting against a simple recency baseline, and serves results in a Streamlit dashboard.

> Status: Phase 0 (scaffolding) complete. See `HANDOFF.md` for current state and `CLAUDE.md` for conventions.

## Setup (Windows PowerShell; Python ≥3.11)
```powershell
.\tasks.ps1 setup          # creates .venv and installs requirements.txt
.\tasks.ps1 test           # runs pytest
$env:EDNET_ZIP = "path/to/EdNet-KT4.zip"   # only needed for data phases
```
Linux/macOS: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && PYTHONPATH=src .venv/bin/pytest`.
Run modules with `.\tasks.ps1 run -m ednet_risk.<module>` (puts `src/` on `PYTHONPATH`).

## Layout
`src/ednet_risk/` library · `config/` settings · `tests/` pytest · `app/` Streamlit · `docs/` methodology · `data/`, `models/` (git-ignored, never committed) · `reports/` small run outputs.

## Data & licence
EdNet is released under CC BY-NC 4.0 for research (https://github.com/riiid/ednet). The dataset is not included in this repository; obtain `EdNet-KT4.zip` yourself.
