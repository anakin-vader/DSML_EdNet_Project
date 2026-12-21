# Early Student Disengagement Prediction (EdNet-KT4)

Predicts **future inactivity** (a behavioural proxy for disengagement; EdNet has no confirmed dropout labels) from a student's first
7 days of activity, compares Logistic Regression, Random Forest and Gradient Boosting against a simple recency baseline, and serves the
results in a Streamlit dashboard.

> Status: pipeline, cohort/target (K=7, H=30, >=5 events, >=2 active days), payment-free models, one-time held-out test evaluation,
> dashboard and documentation are done. Headline test result (primary payment-free HistGradientBoosting, n = 7,071): PR-AUC 0.750,
> ROC-AUC 0.808, F1 0.736 vs recency baseline PR-AUC 0.681 / F1 0.713. See `HANDOFF.md` for current state.

## Documentation
| File | Contents |
|---|---|
| `docs/project_report.md` | Problem, dataset, preprocessing, features, target, models, methodology, results, fairness, limitations, dashboard |
| `docs/methodology.md` | Method detail, leakage controls, timestamp assumption, payment ablation |
| `docs/results.md` | Held-out test tables and interpretation |
| `docs/accuracy_investigation.md` | Why test accuracy is ~71%, the validation-only threshold sweep and the cross-validated pace-feature experiment (not held-out results; the official model is unchanged) |
| `docs/demo_guide.md` | Professor-facing demonstration script, page-by-page notes, troubleshooting |
| `docs/viva_qa.md` | Likely viva questions with concise answers |
| `HANDOFF.md`, `CLAUDE.md` | Cross-device state, project conventions |

## Setup (Windows PowerShell; Python >=3.11)
```powershell
.\tasks.ps1 setup          # creates .venv and installs requirements.txt
.\tasks.ps1 test           # runs pytest
.\tasks.ps1 app            # dashboard -> http://localhost:8501
```
Linux/macOS: `python -m venv .venv && .venv/bin/pip install -r requirements.txt && PYTHONPATH=src .venv/bin/pytest`.
Run modules with `.\tasks.ps1 run -m ednet_risk.<module>` (puts `src/` on `PYTHONPATH`). If `git` is not on PATH
(GitHub Desktop install), run `.\tasks.ps1 git-path` in the session first.

### Execution environments
| | Demo and documentation | Full pipeline |
|---|---|---|
| Needed | clone + `.\tasks.ps1 setup`; `models/final/` copied over for live predictions | the above plus `EdNet-KT4.zip` (`$env:EDNET_ZIP`), optional `$env:EDNET_DATA_DIR` |
| Works without extra files | all reports, four dashboard pages, the report-only tests (model- and ZIP-dependent tests skip automatically) | everything: 138 tests pass (verified on the desktop with `models/final/` and `EDNET_ZIP`; 137 pass + 1 skip without the ZIP) |
| Do **not** do | extract the archive, retrain, or re-run the test evaluation | re-run the test evaluation (locked) |

**Git-ignored artifacts** (copy from a trusted local installation, never commit): `models/final/` (`manifest.json` + `hist_gb_nopay.joblib`,
`random_forest_nopay.joblib`, `logreg_nopay.joblib`; hash-checked on load), `models/primary_v1/` and `models/ablation_nopay/`
(only for the 72-feature reference and ablation), `data/` (event cache and feature tables). Only `models/final/` is needed to demo.

**Final release check (run where `models/final/` exists):**
```powershell
.\tasks.ps1 verify                                   # add: --out reports\release_verification  (writes verification.json/.md)
$env:EDNET_ZIP = "path/to/EdNet-KT4.zip"; .\tasks.ps1 verify --require-real-parity   # also compares the upload path with the stored training features
```
It verifies the freeze file hash, the model files' SHA-256, feature order and thresholds, loads all three models, runs real
inference on synthetic students and compares the dashboard path with direct model inference, then runs the model-dependent
tests. Verdict `PASS` (exit 0), `FAIL` (1) or `INCOMPLETE` (2, e.g. models missing: never reported as a pass). It trains and
evaluates nothing.

Full-data pipeline (order): `phase1 --all` -> `phase2_full` -> `phase3_features` -> `phase4_train` ->
`phase4a_ablation` -> `phase5_freeze` -> `phase5_test_eval` (one time; locked) -> `phase6_aggregates`, each via
`.\tasks.ps1 run -m ednet_risk.pipeline.<name>` (see `HANDOFF.md` for arguments).

## Run the dashboard
Five pages: Overview · Student Engagement Analytics · Model Comparison · Fairness & Limitations · Student Risk Prediction.
Every number is read from the saved reports in `reports/` (genuine pipeline outputs); the Predict page runs the **frozen
payment-free models** from `models/final/`. If they are missing, that page says so, shows no prediction, and the rest of the
dashboard still works. Upload one student's EdNet-KT4 CSV (header `timestamp,action_type,item_id,cursor_time,source,user_answer,platform`)
or use the clearly badged synthetic demo; uploads are processed in memory only. Set `EDNET_ZIP` to also run the real-data
feature/prediction parity test.

## Layout
`src/ednet_risk/` library · `config/` settings · `tests/` pytest · `app/` Streamlit · `docs/` documentation · `data/`, `models/`
(git-ignored, never committed) · `reports/` small run outputs.

## Data provenance and licence
This research project uses EdNet-KT4 from Riiid AI Research. Download the archive from the [official EdNet repository](https://github.com/riiid/ednet) and set the local `EDNET_ZIP` environment variable. EdNet is released under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Use the dataset and any licensed derivatives in accordance with those terms.

**Citation:** Choi, Y., Lee, Y., Shin, D., Cho, J., Park, S., Lee, S., Baek, J., Bae, C., Kim, B., & Heo, J. (2020). *EdNet: A Large-Scale Hierarchical Dataset in Education*. AIED 2020. [arXiv:1912.03072](https://arxiv.org/abs/1912.03072).

**Project transformations:** The pipeline streams KT4 interactions, verifies the schema and event timestamps, encodes event categories, removes exact duplicate events, builds relative-time cohort labels and first-week behavioural features, and applies user-level train/validation/test splits. Final model inputs exclude payment events. See [methodology](docs/methodology.md) for the full preprocessing and evaluation protocol.

Raw records, user-level feature tables, predictions and trained models are kept outside the published Git history. The repository contains aggregate reports and generated synthetic demonstration/test data. The privacy workflow checks Git history for credentials and tests the repository exclusion rules.
