# Early Student Disengagement Prediction (EdNet-KT4)

Predicts **future inactivity** (a behavioural proxy for disengagement; EdNet has no confirmed dropout labels) from a student's early activity, compares Logistic Regression, Random Forest and Gradient Boosting against a simple recency baseline, and serves results in a Streamlit dashboard.

> Status: pipeline, cohort/target (K=7, H=30, >=5 events, >=2 active days), payment-free models, one-time held-out test evaluation and the Streamlit dashboard are done; final documentation and demo preparation remain. See `HANDOFF.md` for current state, `docs/methodology.md` for the method and its limitations, and `CLAUDE.md` for conventions.

## Setup (Windows PowerShell; Python ≥3.11)
```powershell
.\tasks.ps1 setup          # creates .venv and installs requirements.txt
.\tasks.ps1 test           # runs pytest
$env:EDNET_ZIP = "path/to/EdNet-KT4.zip"   # only needed for data phases
```
Linux/macOS: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && PYTHONPATH=src .venv/bin/pytest`.
Run modules with `.\tasks.ps1 run -m ednet_risk.<module>` (puts `src/` on `PYTHONPATH`).

## Run the dashboard
```powershell
.\tasks.ps1 app            # -> http://localhost:8501
```
Five pages: Overview · Student Engagement Analytics · Model Comparison · Fairness & Limitations · Student Risk Prediction.
Every number is read from the saved reports in `reports/` (genuine pipeline outputs); the Predict page runs the **frozen
payment-free models** from `models/final/` (git-ignored; copy them from the training machine). If they are missing, that page
says so and the rest of the dashboard still works. Upload one student's EdNet-KT4 CSV (header
`timestamp,action_type,item_id,cursor_time,source,user_answer,platform`) or use the clearly badged synthetic demo; uploads are
processed in memory only. Tests: `.\tasks.ps1 test` (set `EDNET_ZIP` to also run the real-data feature/prediction parity test).

## Layout
`src/ednet_risk/` library · `config/` settings · `tests/` pytest · `app/` Streamlit · `docs/` methodology · `data/`, `models/` (git-ignored, never committed) · `reports/` small run outputs.

## Data & licence
EdNet is released under CC BY-NC 4.0 for research (https://github.com/riiid/ednet). The dataset is not included in this repository; obtain `EdNet-KT4.zip` yourself.
