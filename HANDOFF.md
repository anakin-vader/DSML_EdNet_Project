# HANDOFF.md — cross-device continuation

_Last updated: 2026-10-26 (laptop). Deadline: **2026-10-31**. Read `CLAUDE.md` first._

## Status
| Phase | State |
|---|---|
| 0 Setup / scaffolding | **Done & verified on laptop** (committed locally; see "Sync" for push state) |
| 1 Verification + clock test | not started |
| 2 Pilot (lock K,H) | not started |
| 3 Cohort + features | not started |
| 4 Baselines + models | not started |
| 5 Dashboard | not started |
| 6 Tests/docs hardening | scaffold only |

Verified: venv created, deps installed (numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, pyarrow 26, streamlit 1.66.1, plotly 7.1, pytest 9.1), `pytest` = 4 passed (config + repo-hygiene), `.gitignore` confirmed to ignore `.venv`, `data/`, `models/`, `*.zip`, `*.parquet`, `*.joblib`, `.env`. The full dataset was **not** extracted; nothing trained.

Known note: `pip install -e .` failed (offline build isolation); it is not needed — tests use `pythonpath=src`, scripts use `.\tasks.ps1 run -m ednet_risk.<module>`.

## Desktop setup (first time)
1. Install/open GitHub Desktop, clone `the project repository`; Python ≥3.11 installed.
2. In the repo: `.\tasks.ps1 setup` then `.\tasks.ps1 test` (expect 4 passed).
3. `$env:EDNET_ZIP = "<path to EdNet-KT4.zip>"` (copy the 1.09 GB zip to the desktop; it is never in git).
4. Optional: set `EDNET_DATA_DIR` to a fast NVMe folder for derived data.

## Sync workflow
Laptop: commit + push (GitHub Desktop or `.\tasks.ps1 git-path` then `git push`). Desktop: Fetch/Pull before work, push before leaving. Only code, configs, docs, and small `reports/` metrics/figures are tracked.

## Efficiency design (read before Phase 1)
Read the zip **once**: a single streamed pass writes a compact per-user event cache (`user, ts, action_code, source_code, platform_code`) to Parquet shards in `data/`. K/H grid, pilot, clock test and features are all computed from that cache — never re-reading 298k CSVs. Full pass runs on the desktop with multiprocessing (resumable shards); laptop uses a ~3k-user sample of the same code path.

## Revised schedule (Oct 26–31)
| Day | Machine | Goals | Exit criterion |
|---|---|---|---|
| **Mon 26** | laptop | Finish Phase 0 (done). Phase 1 code: zip streaming, event-cache builder, verifier, synthetic fixture + tests; run on ~3k sample; clock test + pilot code on sample | tests green, sample verification report, pushed to GitHub |
| **Tue 27** | desktop | Clone/setup; full integrity pass + one-pass event cache; full clock test; pilot grid on full cache; **lock K,H,m** (descriptive criteria only) | `reports/pilot/` + locked config committed |
| **Wed 28** | desktop | Cohort/labels, features, leakage tests, user-level split; recency + baseline LR; Logistic Regression, Random Forest, HistGradientBoosting trained (val tuning small, bounded grids) | metrics.json for all models on val |
| **Thu 29** | desktop | Frozen threshold, single test evaluation, all required metrics + confusion matrices, bootstrap vs recency baseline, 3-setting sensitivity, save model | final `reports/<run>/metrics.json`, model in `models/` (untracked) |
| **Fri 30** | desktop/laptop | Streamlit 5 pages on real outputs + provenance badges + Predict; tests; screenshots | dashboard runs end-to-end on real model |
| **Sat 31** | any | Docs (methodology, results, limitations), README run steps, rehearsal, final tests, push; buffer | tagged final commit |
Slip rule: if a day slips, cut from the stretch list (temporal holdout, SHAP, ablation polish, XGBoost, correctness features) — never the leakage controls, baseline comparison, or real-metrics-only rule. Dashboard Fri 30 can start Thu evening from partial outputs.

## Open items / blockers
- Contents file (`correct_answer`) not available -> engagement-only features (acceptable).
- Timestamp clock unverified: `timestamps_shared_clock: null` in `config/default.yaml` until Phase 1 evidence.
- Desktop must have the zip copied over (1.09 GB).
- pip needs network on the desktop for `.\tasks.ps1 setup`.
