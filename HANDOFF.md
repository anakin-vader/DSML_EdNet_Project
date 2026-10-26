# HANDOFF.md — cross-device continuation

_Last updated: 2026-10-26 (laptop). Deadline: **2026-10-31**. Read `CLAUDE.md` first._

## Status
| Phase | State |
|---|---|
| 0 Setup / scaffolding | **Done & verified** (pushed state: see "Sync") |
| 1 Verification + event cache + clock-test inputs | **Code done, 16 tests pass, run on 3,000-user sample (seed 42, 24 s). Full-archive run NOT done — desktop task** |
| 2 Pilot (lock K,H) | not started |
| 3 Cohort + features | not started |
| 4 Baselines + models | not started |
| 5 Dashboard | not started |
| 6 Tests/docs hardening | scaffold only |

Verified: venv created, deps installed (numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, pyarrow 26, streamlit 1.66.1, plotly 7.1, pytest 9.1), `pytest` = 4 passed (config + repo-hygiene), `.gitignore` confirmed to ignore `.venv`, `data/`, `models/`, `*.zip`, `*.parquet`, `*.joblib`, `.env`. The full dataset was **not** extracted; nothing trained.

Known note: `pip install -e .` failed (offline build isolation); it is not needed — tests use `pythonpath=src`, scripts use `.\tasks.ps1 run -m ednet_risk.<module>`.

## Phase 1 results (3,000-user sample; aggregate only, see `reports/phase1_sample_n3000_seed42/verification.json`)
Code: `data/{schema,archive,events,verify}.py`, `pipeline/{event_cache,phase1}.py`, `tests/{conftest,test_data_pipeline}.py`. Reads zip entries in memory, never extracts; 3k users = 1.36 M events, cache 9.9 MB, 24 s.
- **Integrity:** 0 empty/bad-header/unparseable users, 0 bad timestamps, 0 unsorted users in the sample; 2,540 exact duplicate rows (0.19%) — decide handling in Phase 3 (drop exact duplicates).
- **Schema/vocab:** 13 action types incl. **`quit` (12% of events; was missing from docs list — added)**, 8 sources incl. `review` (added), platforms mobile/web. Nulls: cursor_time 69%, user_answer 80%; `respond` rows always have an answer. No vocabulary gaps remain in the sample (`unseen_* = 0`); re-check on full data.
- **Activity is extremely heavy-tailed and mostly single-session:** median events/user 31; **median span 0.003 days (~5 min)**; share of users with span ≥1d 23%, ≥7d 17%, **≥14d 14%**, ≥30d 10%; active_days ≥2: 25%, ≥5: 11%.
- **Timestamp clock (descriptive, not a verdict):** earliest first event = 2018-08-27 exactly (documented KT4 start; 0% earlier); first/last events span 2018-08 → 2019-11; first-event volume has coherent multi-month seasonality; weekday-cycle CV 0.12. This leans toward a shared calendar but is **not conclusive** (sample only; no sharp right edge because most users are one-session). `timestamps_shared_clock` stays `null` until the full-data run.

### ⚠ Design issue for Phase 2 (needs your decision)
With 77% of users active for under a day, a fixed K=14 observation window makes "label = 1" mostly mean "one-session user who never came back", and the recency baseline will probably be near-perfect — a weak, uninteresting task. Options to pilot (descriptive criteria only): (a) cohort eligibility requiring ≥2 active days (or activity within the last 2-3 days of the window) so the label is about *returning* engaged users; (b) shorter K grid {3, 7, 14} instead of {7, 14, 21}; (c) report both an "all users" and an "engaged-cohort" task. Recommended: (a)+(b), with (c) as a sensitivity result.

## Desktop setup (first time)
1. Install/open GitHub Desktop, clone `the project repository`; Python ≥3.11 installed.
2. In the repo: `.\tasks.ps1 setup` then `.\tasks.ps1 test` (expect 4 passed).
3. `$env:EDNET_ZIP = "<path to EdNet-KT4.zip>"` (copy the 1.09 GB zip to the desktop; it is never in git).
4. Optional: set `EDNET_DATA_DIR` to a fast NVMe folder for derived data.

## Desktop: run Phase 1 on the full archive
`.\tasks.ps1 run -m ednet_risk.pipeline.phase1 --all --workers 10` (resumable; re-run to continue after interruption; writes `data/full/` and `reports/phase1_full/verification.json`). Then `git add reports` and commit the aggregate JSON only.

## Sync workflow
**Remote workflow:** Synchronize only after the repository owner reviews the publication content.
Review the repository state before synchronizing work. Only code, configs, docs, and small `reports/` metrics/figures are tracked.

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
