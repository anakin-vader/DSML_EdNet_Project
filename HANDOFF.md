# HANDOFF.md — cross-device continuation

_Last updated: 2026-10-26 (laptop). Deadline: **2026-10-31**. Read `CLAUDE.md` first._

## Status
| Phase | State |
|---|---|
| 0 Setup / scaffolding | **Done & verified** (pushed state: see "Sync") |
| 1 Verification + event cache + clock-test inputs | **Code done, 16 tests pass, run on 3,000-user sample (seed 42, 24 s). Full-archive run NOT done — desktop task** |
| 2 Pilot (cohort/target on 3k sample) | **Done on sample; recommendation awaiting your approval; K,H not locked (lock after full-data re-run)** |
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

## Phase 2 pilot results (3,000-user cache; 12 configs; `reports/phase2_pilot/{pilot.md,pilot.json}`; code `features/cohort.py`, `modeling/baselines.py`, `pipeline/phase2_pilot.py`)
**Definitions:** anchor = first event + K days (relative time only). Eligible = ≥5 events in `ts<=anchor` (+ for cohort B: ≥2 distinct active days, counted as `floor((ts-first)/1 day)` in the window) and anchor+H ≤ sample-max − 7 d. Label 1 = no event in `(anchor, anchor+H]`. Features/eligibility use `ts<=anchor` only (tests: perturbing the future leaves window features unchanged; per-user constant shifts change nothing).

| K | H | cohort | eligible | excluded | no follow-up | % inactive | recency ROC-AUC [95% CI] | inactive who return later |
|---|---|---|---|---|---|---|---|---|
| 7 | 14 | all | 2747 | 8.4% | 163 | 88.6% | 0.899 [.88-.92] | 6.6% |
| 7 | 14 | ≥2 days | 468 | 84.4% | 17 | 49.4% | 0.762 [.72-.80] | 22.1% |
| **7** | **30** | **≥2 days** | **455** | 84.8% | 30 | **45.9%** | **0.750 [.71-.80]** | **14.4%** |
| 3 | 30 | ≥2 days | 342 | 88.6% | 21 | 30.7% | 0.701 [.65-.76] | 12.4% |
| 14 | 30 | ≥2 days | 512 | 82.9% | 38 | 58.6% | 0.802 [.76-.84] | 15.0% |
(All 12 rows are in `pilot.md`; all have ≥50 per class in the sample and project to ≥1,000 per class on the full archive — 455 eligible ≈ 45k users.)

**Findings**
1. **The all-users cohort is degenerate:** 84–92% are "inactive" (mostly one-session users), so always predicting "inactive" scores F1 ≈ 0.94 and recency alone reaches ROC-AUC 0.85–0.91. A model beating it there would mean little. Keep as a *secondary* comparison, judged by PR-AUC against the prevalence floor and the always-positive F1, not by accuracy.
2. **The ≥2-active-day cohort is a real task:** balanced (31–64% positive depending on K), recency is informative but far from sufficient (ROC-AUC 0.70–0.82, PR-AUC 0.69 vs 0.46 floor at K=7,H=30), so there is headroom for ML to demonstrate (or fail to demonstrate) value. Recency by itself separates well at the extremes (≤1 d since last event: 18–21% inactive; >3 d: 66–97%).
3. **H=30 vs 14:** with H=14, 22% of "inactive" users come back after the horizon (they were pausing, not leaving); H=30 cuts that to 14% (lower bound — later activity can be censored). H=30 costs ~13 more censored users (of 455) and shifts positives 49%→46%. Label validity favours H=30.
4. **Duplicates:** 2,540 rows are exact duplicates (all 7 columns; 82% `play/pause_audio`, 223 `respond`, rest video/erase); 2,545 are duplicates on the cached columns — the 5 extra differ only in `cursor_time`/`user_answer`, which the cache does not keep. Features/labels use the deduplicated view (`dedup_events`, keeps first): 1,361,768 raw → 1,359,223 events (−0.19%). Effect: 86 users' in-window counts change; **0 users change eligibility, active days or label**. Raw counts stay in the verification report; feature inputs are deduplicated. At full scale compare `key_duplicate_rows` vs `duplicate_rows` again.
5. **Missing values are structural, not corruption:** `user_answer` exists only for `respond`/`erase_choice`/`undo_erase_choice` (0% null there, 100% null elsewhere); `cursor_time` only for audio/video actions (0% null there); `source`/`platform` are null only for `pay`/`refund`/`enroll_coupon`; `item_id` never null. **No column is partially null for any action** → nothing to impute; null patterns are informative (they encode the action type).
6. **Timestamps / censoring (reassessed):** evidence — 0 users before the documented start, exactly 1 first event on the start day, strong shared diurnal cycle (peak/trough 12.9×, trough ≈20:00 UTC), weekday cycle (CV 0.12), coherent monthly seasonality. Per-user random shifts would erase the diurnal cycle, so shifts look **common up to possible whole-day/whole-week offsets**, which this sample cannot rule out. The dataset end (2019-11-29) is the *sample's* maximum, not proof of complete follow-up: final-7-day event rate is 0.79× the prior 30 days (mild drop, not a truncation signature, but unproven). Working rule: censoring guard `anchor+H ≤ max_ts − 7 d`; positive rates move <1 pt across guard margins 0/7/30 d and the no-guard variant (≤1.1 pt), so bias appears small. `timestamps_shared_clock` **stays `null`** (not claimed); re-verify on full data (true max, sharpness of the right edge). No temporal holdout is planned.
7. **Leakage:** 26 tests pass, including future-perturbation, beyond-horizon and shift-invariance tests; the baseline threshold is chosen on a validation half and reported on a disjoint test half (AUCs are computed on all eligible users because the rules have no fitted parameters).

### Recommendation (for your review; NOT yet locked — lock only after the full-data re-run)
- **Primary:** K=7 days, H=30 days, cohort = ≥5 events and ≥2 distinct active days in the first 7 days ("engaged learners: will they stay silent for 30 days?"). Chosen on descriptive grounds — balance (~46%), label validity (lowest return-rate among sensible horizons), adequate size (~45k users projected), small censoring loss — not on model score. K=7 keeps the task "early"; K=14 is larger but later and 59–64% positive.
- **Secondary:** all eligible users at K=7, H=30 (degenerate, reported honestly); sensitivity: H=14 and K=3/14.
- Caveat to state in the report: eligibility to the primary cohort is conditioned on having returned on a second day, so results describe engaged-but-fragile learners, not all users.
- Decision needed from you: approve this primary (or choose another), then Phase 3 proceeds on the desktop after the full Phase 1 run.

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
