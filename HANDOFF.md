# HANDOFF.md — cross-device continuation

This development log preserves the phase decisions and historical verification results. For current setup, data attribution and privacy safeguards, see [README.md](README.md). Local archive locations are supplied through EDNET_ZIP.

_Last updated: 2026-10-27 (desktop: release verification + final polish; see "Desktop release verification and final polish"). Deadline: **2026-10-31**. Read `CLAUDE.md` first._

## Frontend cleanup (2026-11-02, presentation only; no models, thresholds, reports or data touched)
- Removed the course tag and question-style subtitle on Overview; sidebar is now "Student Inactivity Prediction / 7-day activity window · 30-day inactivity horizon". Status badges restyled as non-interactive labels (square corners, status dot, `cursor: default`, tooltip); hero tags are plain eyebrow text.
- **Real bug fixed:** clicking the highlighted Evaluation-set segment cleared the control and silently showed test content (even when Validation had been selected). `app/views/models.py` now keeps one set selected (`on_change` restore). Switching only reads saved reports.
- Tests: `tests/test_frontend_cleanup.py` (new). Verified in a real browser: all five pages, selector, real frozen-model prediction.

## Phase 8 accuracy investigation (2026-10-28, desktop; documentation only, nothing official changed)
- **8A** (validation only, frozen models scored, nothing fitted): accuracy 0.711 at the frozen threshold; best 0.735 at thr ~0.5 (recall ~0.74); 0.726 with recall >= 0.80; majority 0.545. Code/outputs: `experiments/phase8a_val_audit/`.
- **8B** (training split only, 5-fold CV, nested thresholds, frozen HGB hyperparameters): 68 vs 68 + 18 pace features: accuracy 0.7292 -> 0.7297 (+0.0005), ROC-AUC 0.8065 -> 0.8088. Pre-specified rule (+0.005 acc and AUC, 4/5 folds) NOT met -> stopped. Code/outputs: `experiments/phase8b_pace_cv/`.
- **Decision (owner):** keep the frozen 68-feature payment-free HGB. Test accuracy stays 0.710. The ~73% numbers are validation/CV, NOT held-out results. 80% is not claimed impossible.
- Docs added: `docs/accuracy_investigation.md`, short sections in `docs/results.md`, `docs/project_report.md`, viva Q18a/Q18b, `experiments/README.md`. Documentation updates recorded in Git.

## Status
| Phase | State |
|---|---|
| 0 Setup / scaffolding | **Done & verified** (pushed state: see "Sync") |
| 1 Verification + event cache + clock-test inputs | **Done on the FULL archive** (297,915 users, 131.4 M events, 442 s, 8 workers). Cache in `data/full/` (0.88 GB, git-ignored). Results below. |
| 2 Pilot (cohort/target) | **Done and LOCKED on the FULL archive** (approved 2026-10-26: K=7, H=30, m=5, >=2 active days; config updated). `pipeline/phase2_full.py` reproduces the 3k pilot exactly. |
| 3 Cohort + features | **Done and verified** (72 features, 47,139 primary users, user-level splits, 38 tests pass). See "Phase 3 results". Models NOT trained. |
| 4 Baselines + models | **DONE.** Validation stage, payment ablation (4A), freeze (`frozen_final.json`, commit 82f4686) and the **one-time held-out test evaluation are complete** (`reports/phase5_test/`, lock `TEST_EVALUATED.json`). Primary = payment-free HistGradientBoosting. Do NOT rerun the test or change the freeze. 59 tests pass. |
| 5 Dashboard | **DONE and verified live** (5 pages, real frozen models, 91 tests; see "Phase 6 dashboard"). Run `.\tasks.ps1 app` -> http://localhost:8501 |
| 6 Tests/docs hardening | **Docs done (2026-10-27, laptop)**: `docs/{project_report,demo_guide,viva_qa}.md`, README rewritten. Tests 83 pass / 8 skip on laptop (no models/ZIP). Still open: live demo with real models on the demo machine, clean-clone check, push. See "Laptop session 2026-10-27". |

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

## FULL-archive results (desktop, 2026-10-26) — supersedes the sample numbers above where they differ
Reports (aggregate only, tracked): `reports/phase1_full/verification.json`, `reports/phase2_full/{pilot.md,pilot.json}`. Code: `pipeline/phase2_full.py`, `tests/test_phase2_full.py` (28 tests pass).

**Phase 1 (verified).** ZIP CRC clean (`testzip` = None); 297,915 CSVs, 6.10 GB uncompressed; streamed, never extracted. 60/60 chunks complete; shard rows = report exactly (131,441,538 events, 297,915 users; `user_summary.parquet` 297,915 rows). 0 bad timestamps, 0 unseen action/source/platform values, 0 `respond` rows without an answer, no user with a single event. Missing values are structural (0 columns partially null per action), as in the pilot. Exact-duplicate rows 461,237 (0.35%; key-duplicates 461,508); after dedup 130,980,030 events; in the K=7,H=14 illustration 8,528 users' counts change, 14 change min-event eligibility, **0 change active days or label**.
*Full vs 3k sample:* events/user median 31 / p95 1,845 vs 1,990 (identical median; sample lacked the extreme tail: max 203,338 vs 46,075, which is why duplicate share is 0.35% vs 0.19%); median span 0.0033 d both; active days median 1, p75 2 both; null shares within 2.2 pt; vocabulary identical. The sample was representative except for the heavy tail.

**Timestamps / right edge (new, important).** Real data end is **2019-11-27**: daily events ~360 k until 11-23, 254 k on 11-26, 64 k on 11-27, then only 24-68 events/day on 11-28..12-01 (stragglers). First-time users per day collapse the same way (255 on 11-26, 4 on 11-27). The global max (2019-12-01 21:15 UTC) is therefore a few stray events; the "final-7d vs prior-30d = 0.30" ratio is an artifact of that edge (the sample's 0.79 was not meaningful). A sharp common end date, 0 users before 2018-08-27, 42 first events on that start day, diurnal peak/trough 9.5x and weekday CV 0.085 are **strong evidence for a shared calendar** (random per-user shifts would blur the edge). `timestamps_shared_clock` is still `null` in config — recommend setting `true`, awaiting your approval. Censoring guard `anchor+H <= max-7d` = 2019-11-24, which is >= 2 days inside the fully observed range, so it is safe (slightly conservative). Positive-rate shift across guard variants: <= 0.3 pt (margins 0-30 d), +0.8 pt only with no guard.

**Phase 2 full grid** (all 12 configs have >= 1,000 per class; K in {3,7,14} x H in {14,30}; guard 7 d):
| K | H | cohort | eligible | % inactive | recency ROC-AUC [95% CI] | recency PR-AUC (floor) | inactive who return later |
|---|---|---|---|---|---|---|---|
| **7** | **30** | **>=2 days** | **47,139** (21,461 pos : 25,678 neg) | **45.5%** | **0.767 [.763-.770]** | **0.691 (0.455)** | **13.3%** |
| 7 | 14 | >=2 days | 48,075 | 49.7% | 0.777 | 0.738 (0.50) | 20.6% |
| 14 | 30 | >=2 days | 52,681 | 57.8% | 0.805 | 0.817 (0.58) | 13.3% |
| 3 | 30 | >=2 days | 36,873 | 31.4% | 0.681 | 0.459 (0.31) | 12.8% |
| 7 | 30 | all eligible | 267,645 | 86.4% | 0.877 | 0.966 (0.864) | 4.0% |
Primary funnel (K=7,H=30): 297,915 users -> -9,593 (<5 events in window) -> -238,305 (single active day) -> -2,878 (insufficient follow-up) = 47,139. Baseline threshold (chosen on a validation half, reported on the test half): recency F1 0.710 (P 0.621, R 0.829); "low recent activity" AUC 0.679. In the all-eligible cohort always-predict-inactive already gives F1 ~0.93 and recency F1 is 0.948 — degenerate, keep secondary.
*Full vs pilot:* every config's eligible share, % inactive and recency AUC agree within ~2 pt / 0.02 AUC (e.g. primary 45.9% -> 45.5%, AUC 0.750 -> 0.767; projected 45k eligible vs 47.1k actual). Pilot conclusions hold. `phase2_full` reproduced the committed 3k pilot with **0 differences** (12 configs, dedup effect, shared clock keys; bootstrap CIs excluded because n_boot 100 vs 300).

### FINAL configuration — APPROVED and written to `config/default.yaml` (2026-10-26)
Shared clock: kept as a **documented working assumption** (`timestamps_shared_clock: true`, `shared_clock_status: working_assumption`), used only for the censoring guard; explained in `docs/methodology.md` §3.
(Original recommendation text follows.)
Primary: **K=7 d, H=30 d, m=5 events, >=2 distinct active days in the window** (active day = `floor((ts-first)/1 day)`), target = future inactivity in `(anchor, anchor+H]`, user-level 70/15/15 split, ~47 k users. Secondary: all-eligible K=7,H=30 (degenerate; judge by PR-AUC vs prevalence floor, not accuracy). Sensitivity: H=14, K=3/14. Stated limits: results describe engaged-but-fragile learners (conditioned on a second active day); 13.3% of "inactive" users return after the horizon (lower bound); no confirmed dropout labels; recency alone is a strong baseline (AUC 0.767) so ML gains must be shown against it by paired bootstrap. Config needs: `observation_days: 7` (currently 14), add `min_active_days: 2`, `timestamps_shared_clock: true`.

## Phase 3 results (features; 2026-10-26)
Code: `features/behavior.py` (pure `window_table`), `features/splits.py`, `pipeline/phase3_features.py` (parallel, resumable per shard, progress log; **60 shards in ~20 s with 8 workers**, reads the cache, no ZIP rescan). Tests: `tests/test_behavior.py` (38 tests total pass). Run: `.\tasks.ps1 run -m ednet_risk.pipeline.phase3_features --cache data/full --workers 8` -> `data/features/{features,cohort}.parquet` (git-ignored) + `reports/phase3_features/summary.json` (tracked).
- **Tables:** `features.parquet` = user_id + 72 window features (no label inputs); `cohort.parquet` = user_id, first_ts, anchor_ts, n_window, active_days_window, n_future, n_after, label, censored, in_primary, in_secondary, split. Rows = secondary cohort (267,645, one per user); primary = `in_primary` (47,139, subset).
- **Verified against Phase 2:** primary 47,139 (21,461 inactive : 25,678 active, 45.527%); secondary 267,645 (231,314 : 36,331, 86.426%). Sample dry run reproduced the pilot (455 / 2,688).
- **Splits (user-level, stratified, seed 42, nested):** primary train/val/test = 32,997 / 7,071 / 7,071 with 45.53 / 45.52 / 45.52% inactive; secondary 187,351 / 40,147 / 40,147 with 86.43 / 86.43 / 86.43%. Every user has exactly one split; primary users keep it in the secondary cohort.
- **Numerical validity:** 0 NaN, 0 inf, 0 constant features, `user_id` unique; ranges and shares checked in tests. Exact rebuild from scratch gives identical features/cohort/summary/hash.
- **Leakage checks:** unit tests (future rewrite leaves features identical, beyond-horizon events leave label unchanged, per-user time shift, shard independence, row-order independence, agreement with `user_windows`). Data check on the *train split only*: strongest single feature is `recency_days` (AUC 0.767 = the baseline); nothing above 0.77, so no leak signature. Dropped `window_span_days` (corr 1.00 with recency). 21 feature pairs have |corr|>0.95 (e.g. n_enter/n_submit/n_quit, play/pause audio) — harmless for trees, handled by L2 for LR.
- **Not done by design:** no calendar/hour-of-day features; no correctness features (no contents file).

## Phase 4 validation results (2026-10-27; primary cohort; train 32,997 / val 7,071; run: `.\tasks.ps1 run -m ednet_risk.pipeline.phase4_train`, ~1 min)
Code: `modeling/{data,models,evaluate,predict}.py`, `pipeline/phase4_train.py`, `tests/test_modeling.py`. Outputs: `models/primary_v1/{logreg,random_forest,hist_gb}.joblib` (git-ignored; bundle = pipeline + feature order + frozen threshold + provenance), tracked small reports in `reports/phase4_validation/{metrics.json,grid_results.json,comparison.md,frozen.json}`. `load_primary` raises unless `allow_test=True`; this phase never loads test rows. Models are fit on train only (no train+val refit) so frozen thresholds stay valid.

| Validation (positive = future-inactive) | PR-AUC | ROC-AUC | thr | precision | recall | F1 | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| recency baseline | 0.692 | 0.763 | 1.73 d | 0.614 | 0.836 | 0.708 | - | - |
| low-recent-activity | 0.566 | 0.672 | 0 | 0.570 | 0.896 | 0.697 | - | - |
| Logistic Regression (C=0.01) | 0.766 | 0.819 | 0.340 | 0.647 | 0.878 | 0.745 | 0.172 | 0.009 |
| Random Forest (300, depth 16, leaf 20) | 0.772 | 0.822 | 0.412 | 0.683 | 0.823 | 0.746 | 0.171 | 0.018 |
| **HistGradientBoosting (lr .05, 31 leaves, l2 0)** | **0.776** | **0.825** | 0.395 | 0.676 | 0.837 | 0.748 | 0.169 | 0.015 |
| always-predict-inactive | 0.455 | 0.500 | - | 0.455 | 1.000 | 0.626 | - | - |
| majority class (predict active) | 0.455 | 0.500 | - | 0 | 0 | 0 | - | - |
- **Honest comparison vs recency (paired bootstrap on val, 1000 resamples):** all three models beat it, CIs exclude 0: PR-AUC +0.074 (LR), +0.079 (RF), +0.084 (HGB); ROC-AUC +0.056/+0.059/+0.062; F1 +0.037/+0.038/+0.040. Gains are real but modest (+0.04 F1). The three models are within ~0.01 PR-AUC of each other (model-vs-model differences not tested; do on test). Hyperparameter grids were flat (PR-AUC spread <=0.005 within a model), so tuning barely mattered.
- **Caveat:** selection and thresholds used this same val split => these numbers are optimistic; the test split gives the unbiased figure.
- **Threshold trade-off (HGB, val):** frozen max-F1 threshold flags 56% of students (P 0.68, R 0.84). Flagging fewer raises precision and lowers recall: top 10% flagged P 0.87/R 0.19; top 30% P 0.78/R 0.51; top 50% P 0.71/R 0.78; top 70% P 0.61/R 0.93. F1 is flat (0.74-0.75) between 40% and 60% flagged, so the choice is a policy decision (intervention cost vs missed students), not a modelling one. Full tables per model in `metrics.json`.
- **Calibration:** all three are well calibrated (ECE 0.009-0.018; reliability bins within ~0.03). No recalibration applied.
- **Drivers (val permutation importance, HGB; LR coefficients agree):** `recency_days` (0.066), `n_payment_events` (0.049), `active_minutes`, `n_active_days`. **Note:** 27.9% of primary users paid within the first week; payers are inactive 22.5% vs 54.4%, and the gap persists within every recency band (e.g. recency<1 d: 7.6% vs 19.9%). Timestamp <= anchor, so legitimate, but it is a commitment signal rather than engagement behaviour — worth stating in the report; an ablation without payment features is available if you want it (not run).
- **Integrity checks (all pass):** train/val users disjoint; 0 test rows loaded; scaler mean equals train mean and differs from val mean; double label permutation (train and val shuffled) gives val ROC-AUC 0.501/0.505/0.505 (LR/RF/HGB; ~0.5 expected, and the unit test shows the check detects contamination); refit reproducibility max |diff| 0 (LR, HGB) and 2.2e-16 (RF, parallel summation order); each saved model loaded in a fresh Python process predicts identically (max diff <= 2.2e-16) — the dashboard can load `models/primary_v1/*.joblib` via `modeling.predict.load_bundle/predict`. Single-feature scan (train) found nothing above the baseline's AUC. These checks do not prove absence of leakage; the feature-level future-perturbation tests are the main control.
- Reproducibility lesson: an earlier permutation check (only train labels shuffled) was invalid — validation labels still depend on features, so a noise-trained model scores on either side of 0.5 (LR ranged 0.31-0.70). Replaced by the double permutation above.

## Phase 4A payment ablation (2026-10-27; validation only; `reports/phase4a_payment_ablation/`)
Code: `pipeline/phase4a_ablation.py`, `phase3_features --exclude-payment` (new optional `exclude_actions` in `window_table`; default output verified byte-identical to the frozen table), tests (56 pass). Artifacts: `data/features_nopay/` and `models/ablation_nopay/*.joblib` (git-ignored). **Originals untouched:** model SHA-256s still match `frozen.json`; their validation metrics reproduce to 1e-9; cohort, labels and splits of the payment-free table are identical to the originals (asserted). Test split never loaded. Hyperparameters = originals (no new search); variants got their own max-F1 val threshold (NOT frozen).
- **Payment features:** direct = `n_pay`, `n_refund`, `n_enroll_coupon`, `n_payment_events`. Indirect: payment events also feed `n_events`, shares, `recency_days`, sessions, `n_distinct_items` etc. (13,151 of 47,139 primary users change `n_events` when payment events are removed; 710 change recency). Variant A = drop the 4 columns (68 features); Variant B = payment events removed from all features (68 features).
- **Eligibility note:** min-events eligibility counts payment events too; one eligible user (not in primary) has a window of payments only (given an empty-window row).

| Val | PR-AUC | ROC-AUC | P | R | F1 | dPR-AUC vs original [95% CI] |
|---|---|---|---|---|---|---|
| HGB original (72) | 0.776 | 0.825 | 0.676 | 0.837 | 0.748 | - |
| HGB A (68) | 0.768 | 0.817 | 0.652 | 0.862 | 0.742 | -0.008 [-0.013, -0.003] |
| HGB B (68) | 0.748 | 0.804 | 0.633 | 0.867 | 0.732 | -0.028 [-0.035, -0.020] |
| RF original / A / B | 0.772 / 0.763 / 0.748 | 0.822 / 0.814 / 0.804 | | | 0.746 / 0.740 / 0.733 | A -0.008, B -0.023 |
| LR original / A / B | 0.766 / 0.748 / 0.733 | 0.819 / 0.807 / 0.799 | | | 0.745 / 0.737 / 0.729 | A -0.018, B -0.033 |
| recency (original / learning events only) | 0.692 / 0.684 | 0.763 / 0.761 | | | 0.708 / 0.708 | |
- **Dependence on payment:** removing it costs 0.023-0.033 PR-AUC (about 3-4%) in variant B; every drop is statistically clear (CI excludes 0) but small. **Payment-free models still beat the matching payment-free recency baseline:** HGB B dPR-AUC +0.064 [+0.050, +0.079], dROC +0.043, dF1 +0.024 [+0.017, +0.031] (RF B +0.064, LR B +0.049). The ML advantage over recency shrinks from +0.084 to +0.064 PR-AUC (HGB). Hyperparameters were not re-tuned for the payment-free set (slightly favours originals).
- **What payment is:** among payers in the window, 69% pay at their very first event and 84% on day 0 (median 0 h after first event) — an onboarding-time status, not behaviour that evolves in the window.
- **Fairness / who is flagged (val; payers 27.8%, inactive 22.1% vs 54.5% for non-payers):** original HGB flags 20% of payers vs 70% of non-payers; recall for truly inactive students is 49% (payers) vs 89% (non-payers), precision 0.54 vs 0.69. Payment-free HGB: flagged 43% vs 70%, recall 77% vs 88%. Within-group ROC-AUC is similar (0.76-0.80), so the disparity comes from the payment signal and the single global threshold, not from poor ranking inside a group. Payment-free model over-predicts inactivity for payers (mean predicted 0.32 vs observed 0.22) because it cannot see their status; the original is group-calibrated (0.23 vs 0.22).
- **Drivers without payment (HGB B, val permutation):** `recency_days` 0.111, `active_minutes` 0.010, `n_distinct_items`, `mean_intersession_gap_hours`, `n_active_days` — all learning behaviour.

### Recommendation (for your decision)
**Use the payment-free variant B as the primary final model; keep the original 72-feature models only as a labelled reference.** Reasons: (1) it costs ~0.028 PR-AUC and is still clearly better than recency; (2) every driver is a learning behaviour an instructor can act on, whereas payment is not actionable and plausibly proxies socioeconomic status; (3) it halves the flagged-rate gap between payers and non-payers and removes the under-detection of inactive payers (recall 49% -> 77%); (4) payment is an onboarding status rather than early *disengagement*, so it answers a different question. Within B, HistGradientBoosting is nominally best (val PR-AUC 0.7483 vs RF 0.7481 vs LR 0.7326); RF and HGB are indistinguishable, LR is lower but the simplest to explain. Trade-off if you prefer the original: higher accuracy (+0.028 PR-AUC) at the cost of the points above.

## Phase 5 FINAL TEST RESULTS (primary cohort test, n=7,071, prevalence 45.5%; executed once; `reports/phase5_test/{metrics.json,comparison.md,TEST_EVALUATED.json}`; summary also in `docs/results.md`)
Decision (owner-approved): Variant B (payment events removed, 68 features) is primary; primary model = HistGradientBoosting; LR and RF preserved; 72-feature models are labelled references only. Secondary-cohort models and K/H sensitivity deferred (if done later: proper train/val/test protocol; never val-only training). Freeze written and committed (82f4686) before test access; script (4ed7197) validated on a validation dry run; the test run verified the freeze is committed/unmodified, all SHA-256s, split fingerprints and the feature list. No `--force` exists; the lock file blocks reruns.

| Test | PR-AUC | ROC-AUC | P | R | F1 | Acc | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| **HGB (primary)** | **0.750** | **0.808** | 0.629 | 0.888 | 0.736 | 0.710 | 0.177 | 0.011 |
| RF | 0.747 | 0.806 | 0.645 | 0.852 | 0.734 | 0.719 | 0.178 | 0.018 |
| LR | 0.728 | 0.801 | 0.633 | 0.870 | 0.733 | 0.711 | 0.180 | 0.013 |
| recency | 0.681 | 0.767 | 0.614 | 0.851 | 0.713 | 0.689 | - | - |
| low-activity | 0.570 | 0.678 | 0.573 | 0.913 | 0.704 | 0.651 | - | - |
| always-inactive / majority | 0.455 / 0.455 | 0.5 / 0.5 | 0.455 / 0 | 1 / 0 | 0.626 / 0 | 0.455 / 0.545 | - | - |
| REFERENCE 72-feature HGB / RF / LR | 0.769 / 0.766 / 0.758 | 0.825 / 0.822 / 0.819 | | | 0.749 / 0.742 / 0.746 | | 0.169 | 0.015 |
- HGB confusion (tn/fp/fn/tp) 2,163 / 1,689 / 361 / 2,858; flags 64% at the frozen threshold 0.3512. Thresholds: LR 0.3575, RF 0.3885, HGB 0.3512.
- Paired bootstrap (2,000) vs recency: HGB dPR-AUC +0.068 [+0.053, +0.083], dROC +0.041 [+0.034, +0.048], dF1 +0.023 [+0.016, +0.029]; RF +0.065/+0.039/+0.021; LR +0.046/+0.034/+0.020 — all CIs exclude 0. HGB vs RF: dPR-AUC -0.003 (RF) [-0.008, +0.002] indistinguishable; LR -0.022 [-0.032, -0.012]. Primary vs 72-feature HGB reference: dPR-AUC -0.019 [-0.026, -0.012], dF1 -0.013 [-0.019, -0.006].
- Validation vs test (HGB): PR-AUC 0.748 -> 0.750, ROC 0.804 -> 0.808: no optimism gap. Calibration good (ECE 0.011; reliability bins within ~0.02).
- Honest reading: ML beats recency, but the F1 gain is small (+0.02); the value is ranking. RF ~ HGB; LR lower. Payment-free costs ~0.02 PR-AUC vs reference.
- Fairness (test; payers 28%, inactive 23.2% vs 54.3%): primary flags 46% of payers vs 71% of non-payers; recall 81% vs 90%; precision 0.41 vs 0.69; over-predicts payers' inactivity (0.33 predicted vs 0.23 observed). 72-feature reference recall for payers only 49%. Removing payment information does NOT prove fairness; no other groups are available to audit.
- Loadable: `models/final/{logreg,random_forest,hist_gb}_nopay.joblib` + `manifest.json` (git-ignored; hashes match the freeze); fresh-process load + prediction verified; `tests/test_frozen_final.py` checks this.

## Phase 6 dashboard (2026-10-27; DONE) — code `app/Home.py` (router) + `app/views/{overview,engagement,models,fairness,predict}.py`; support `src/ednet_risk/app_support/{reports,loaders,inference,charts,theme}.py`; `.streamlit/config.toml` (light theme); `pipeline/phase6_aggregates.py` -> `reports/phase6_dashboard/aggregates.json` (37 KB: population histograms from all 297,915 students, primary-cohort tables from the TRAIN split only, validation PR/ROC curve points; no test row read). Tests: `tests/test_dashboard.py` (31 tests).
- **Pages:** Overview (KPI cards, funnel 297,915 -> 47,139, class balance, future-inactivity-vs-dropout, headline test result); Engagement Analytics (3 tabs: population, eligibility & K/H grid, primary-cohort behaviour); Model Comparison (test/validation switch with badges, metric table, bootstrap forest, confusion matrices, test reliability, threshold trade-off, validation PR/ROC curves; says plainly that test curves were not stored); Fairness & Limitations (ablation, payer/non-payer test results, false alarms, "does not prove fairness"); Student Risk Prediction (real frozen models).
- **Predict page:** strict upload validation (header, timestamps in epoch ms, action vocabulary, size/rows), eligibility rules identical to training (>=5 events, >=2 active days, window confirmation), same `compact_events` -> `dedup_events` -> `window_table(exclude payments)` path, frozen 68 features in frozen order, three hash-checked bundles from `models/final/` (`load_models` refuses a tampered/missing/version-mismatched file), primary + all-model comparison with each model's frozen threshold, engagement indicators, daily-activity chart, comparison to real cohort medians, expandable 68-feature view. Uploaded data is processed in memory only, never cached or written. Synthetic demo (seeded generator, two profiles) is badged "SYNTHETIC DEMO — NOT A REAL STUDENT" everywhere it appears.
- **Verification:** (1) 91 tests pass (90 + 1 skip without `EDNET_ZIP`). (2) Parity test: 30 real train-split students read from the ZIP through the dashboard upload path reproduce the stored batch features (rtol 1e-9) and the saved bundles' predictions. (3) Live server (http://localhost:8501) driven in headless Edge via DevTools: every page renders with 0 JS errors; the real-student upload parity check matched direct inference; unticked confirmation -> "No prediction" with reason; bad header -> clear error; synthetic demo scored and badged. (4) Bugs found by the live check and fixed: numeric-looking bin labels ("1","2","3") made Plotly drop the text bins (now categorical axes + regression test); text "None" in metric table; overlapping chart labels; a cut-off comparison table.
- **Known limits:** light theme only (fixed by config); test PR/ROC curves not shown (per-student test scores were never saved and the test set is not re-scored); AppTest cannot drive `file_uploader`, so the upload path is covered by unit tests + the live browser run; screenshots are local artifacts.

## Dashboard plan (executed above; kept for reference)
Real-data rule: every number is read from `reports/*` JSON; badge each panel "real frozen model / held-out test" or "synthetic demo input"; no hard-coded metrics.
1. **App skeleton + support (`src/ednet_risk/app_support/`, `app/Home.py`, `app/pages/`)**: loaders for `reports/phase1_full`, `phase2_full`, `phase4_validation`, `phase4a_payment_ablation`, `phase5_test`, `models/final/manifest.json`; clear "artifact missing" messages (models/data are git-ignored).
2. **Pages (5):** (1) Overview: problem, target definition (future inactivity, not dropout), cohort funnel 297,915 -> 47,139, key limits; (2) Data & cohort: verification numbers, class balance, K/H grid, timestamp assumption; (3) Model results: test table, baselines, bootstrap deltas, confusion matrices, calibration plot, threshold trade-off slider (read from `primary_tradeoff`); (4) Fairness & payment ablation: variant table, payer vs non-payer table, explicit "does not prove fairness" text; (5) **Predict**: upload one student's KT4 CSV (EdNet schema) or load a clearly badged synthetic example -> `compact_events` + `window_table(exclude payment)` -> 68 features -> primary HGB probability + frozen-threshold flag + the three models side by side + eligibility check (>=5 events, >=2 active days, >=7 days of history) with warnings otherwise.
3. **Tests:** pure-function tests for the feature path from a CSV (equals the batch table for real users in the cache), `streamlit.testing.v1.AppTest` smoke test for each page with synthetic fixtures, a test that no metrics literal appears outside `reports/`.
4. **Schedule:** Tue 27 (today): support layer + pages 1-4; Wed 28: Predict page + tests; Thu 29: docs (README run steps, methodology/results polish, limitations, screenshots); Fri 30: final QA on a clean clone, rehearsal; Sat 31: buffer / push (review before remote synchronization). Cut order if slipping: threshold slider, screenshots, then page-2 K/H grid chart (never the real-metrics rule or the limitations text).

### (Executed) one-time test-evaluation procedure
0. **Choose the final configuration** (recommended: B). Freeze it in `reports/phase4_validation/frozen_final.json` and commit *before* the test run: feature list (68), model bundle paths + SHA-256 (`models/ablation_nopay/*B_payment_events_removed.joblib`), val max-F1 thresholds (LR/RF/HGB B = already computed, in `metrics.json`), baseline thresholds (recency on learning events, low-activity), designated primary model (HGB B unless you pick otherwise), and the original 72-feature models as a labelled reference.
1. **Secondary cohort first (validation only):** train the three models on the *secondary* train split with the same frozen hyperparameters and payment-free features, choose max-F1 thresholds on secondary val, freeze them in the same file. (Not done yet; ~1 min.)
2. **Single test run** (`phase4_test_eval`): verifies every SHA-256 and the frozen file hash; loads test rows once via `allow_test=True`; writes `reports/phase4_test/metrics.json`; refuses to rerun without `--force`; no tuning of any kind afterwards.
3. **Reported on the primary test split (n=7,071):** PR-AUC (primary), ROC-AUC, precision, recall, F1, accuracy, balanced accuracy, confusion matrices, Brier, ECE and reliability bins, for 3 models + recency, low-activity, always-inactive, majority; paired bootstrap (2,000 resamples, same rows for all) of each model vs recency and HGB vs RF/LR; payer vs non-payer table; the 72-feature reference models shown separately.
4. **Secondary cohort test split** (n=40,147; 86% inactive): same metrics, judged against prevalence PR-AUC floor and always-inactive F1.
5. **Cut for time unless you want it:** sensitivity settings (H=14, K=3, K=14) — priority after test is the dashboard, tests and docs.
6. Whatever the test shows is reported as is.

## Training plan (approved; validation stage executed above, test stage pending)
Data: `features.parquet` + `cohort.parquet`; primary cohort train/val/test as above. Secondary cohort repeated with its own splits for the comparison.
1. **Baselines (no fitting except a threshold):** recency rule (`recency_days`), `low_recent_activity`, always-predict-inactive. Threshold = max-F1 on val, frozen.
2. **Preprocessing (fit on train only):** LR gets `log1p` on count/skewed columns + `StandardScaler`; RF and HistGradientBoosting use raw features (no NaNs exist).
3. **Models + small bounded validation grids (selection by val ROC-AUC, tie-break PR-AUC; seeds from config):**
   - Logistic Regression: C in {0.01, 0.1, 1, 10}, L2, lbfgs.
   - Random Forest: 300 trees, max_depth {8, 16, None} x min_samples_leaf {5, 20, 50} (<=9 fits).
   - HistGradientBoosting: learning_rate {0.05, 0.1} x max_leaf_nodes {15, 31} x l2 {0, 1}, early stopping on a train-internal fraction (val untouched by stopping).
4. **Threshold:** max-F1 on validation per model, frozen to JSON *before* test is read.
5. **Single test evaluation** (the script refuses to rerun without `--force`): ROC-AUC, PR-AUC, F1, precision, recall, accuracy, balanced accuracy, Brier, confusion matrix, for each model and baseline.
6. **Paired bootstrap on the test set (2,000 resamples, same resampled users for all models):** delta ROC-AUC, PR-AUC and F1 vs the recency baseline with 95% CI, plus model-vs-model; report whether each ML model beats recency **or not**.
7. **Secondary cohort:** same models, judged by PR-AUC vs prevalence floor and by F1 vs always-positive; plus 3 sensitivity settings (H=14, K=3, K=14: rebuild features by config override, ~20 s each) for the best model.
8. **Interpretation (val only):** LR coefficients, permutation importance on the validation split; save the best model to `models/` (git-ignored) and `reports/<run>/metrics.json` (the only source for dashboard numbers).
Cost: CPU sklearn only; estimated 10-20 min total (not measured). GPU not needed.

## Laptop session 2026-10-27 (final documentation + demo prep; nothing retrained, no test rerun, no data touched)
- **State:** commit 3923f58 on `main`, in sync with origin at session start; Python 3.13.15; `.venv` has numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, streamlit 1.66.1, plotly 7.1.0, pyarrow 26, pytest 9.1.1 (all match the desktop).
- **Missing here (git-ignored, not regenerated):** `models/` entirely (so `models/final/` is absent), `EDNET_ZIP` unset, `data/` holds only the 3k sample cache (`data/sample_n3000_seed42`, 9.9 MB). Frozen reports under `reports/` are intact and unmodified.
- **Tests (laptop, git on PATH via GitHub Desktop):** 83 passed, 8 skipped (7 need `models/final/`, 1 needs `EDNET_ZIP` + the local feature table). Before the fixes: 74 passed, 17 skipped, plus 1 failure when git is not on PATH.
- **Fixes:** `test_source_package_named_data_is_not_ignored` now skips when git is missing (as its siblings do); the report-only page tests (every page, router, model page, overview numbers, fairness wording) no longer require models, so the laptop covers them (Predict is checked for the "unavailable" notice instead).
- **Dashboard smoke test (AppTest, no models):** all 5 view scripts run with 0 exceptions and 0 errors; Predict shows "model files are not available", no buttons, no prediction. NOT done on this laptop: live browser run and real-model predictions (needs `models/final/`).
- **Docs added:** `docs/project_report.md` (full write-up), `docs/demo_guide.md`, `docs/viva_qa.md`; README setup per machine and artifact transfer. Numbers were checked against `reports/phase5_test/metrics.json`.
- **Remaining:** (1) run the app once with real `models/final/` on the demo machine (copy from desktop) and click through all 5 pages; (2) clean-clone check (clone, `setup`, `test`, `app`); (3) review the release; (4) optional, deferred by design: secondary-cohort models and K/H sensitivity (need a proper train/val/test protocol); (5) rehearse with `docs/demo_guide.md`.
- **Evidence-based completion: ~94%.** Not 100% because the live demo with real models and the clean-clone check have not been verified since the last desktop session and the work is unpushed.

## Clean-clone verification 2026-10-27 (laptop; commit 7fef472; no code changes needed)
- **Clone:** An isolated checkout of the committed repository was used for the reproducibility check.
- **Files:** 87 tracked files; all checked source, config, docs, reports (phase1-6 incl. `phase5_test`, `frozen_final.json`, `aggregates.json`), tests (10 test modules), 5 view scripts + `Home.py` present. No `models/`, `data/`, ZIP.
- **Setup:** `.\tasks.ps1 setup` in a fresh `.venv` OK in 235 s (BelowNormal priority; most wheels came from the pip cache, so a fully cold install time is untested). Python 3.13.15; numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, streamlit 1.66.1, plotly 7.1.0, pyarrow 26.0.0, pytest 9.1.1.
- **Tests (`.\tasks.ps1 test`, no EDNET_ZIP, no models):** 83 passed, 8 skipped, 14 s. Skips: `test_dashboard.py` lines 80/113/123/132/145/237 and `test_frozen_final.py:32` (model artifacts git-ignored); `test_dashboard.py:153` (needs EDNET_ZIP + local feature table).
- **Dashboard:** `.\tasks.ps1 app --server.headless true --server.port 8512` started; `/_stcore/health` = ok, `/` = 200, no tracebacks in the log; server stopped afterwards. Page rendering checked with Streamlit AppTest in the clone's venv (router + 5 views): 0 exceptions, 0 errors; overview shows 297,915 / 131,441,538 / 47,139 / 45.5%; Model Comparison's first row (HistGradientBoosting 0.750 / 0.808 / F1 0.736) equals `reports/phase5_test/metrics.json`; Fairness contains "does not prove"; Predict shows "not available on this machine", no buttons and no probability text. Not done: a real browser session (headless Edge click-through), and the Predict page with real models.
- **Docs vs code:** the only transfer needed for the demo is `models/final/` (`manifest.json` + `hist_gb_nopay.joblib`, `random_forest_nopay.joblib`, `logreg_nopay.joblib`), read by `app_support/inference.py` and hash-checked against `frozen_final.json`; no `data/` or ZIP is read by the app. README matches. Size of `models/final/` unknown here (absent).
- **Unresolved:** real-model live run on the demo machine; the Linux/macOS setup line in the README is untested; fully cold dependency install untested.
- **Evidence-based completion: ~96%** (clean-clone install, tests and dashboard startup now verified). Remaining: real-model run, review before remote synchronization, rehearsal.

## Release hardening 2026-10-27 (laptop; no models, no retraining, no test rerun, frozen reports untouched)
**Audit findings fixed** (`app_support/inference.py`, `app/views/predict.py`):
- `load_models` used `assert` for the feature-list check (stripped under `python -O`, and a failure surfaced as an uncaught `AssertionError`), never compared the bundle's **threshold** with the freeze, and let a malformed manifest (`KeyError`, bad JSON) or a corrupt/odd pickle escape as a raw exception that would crash the Predict page. Now every failure is a `ModelsUnavailable` with a clear message: unreadable/incomplete manifest or freeze, missing file, hash mismatch, unloadable bundle, scikit-learn version, different feature list/order, different threshold (tolerance 1e-12). `load_models(root=None)` accepts a root for testing.
- `prepare`: `assert` on feature presence replaced by an explicit error (never a placeholder); non-finite feature values now block the prediction with a reason instead of reaching the model.
- `predict_all` refuses a NaN/out-of-range probability; the Predict page wraps scoring so a failure shows "No prediction could be made" instead of a stack trace.
- `read_upload`: UTF-8 BOM (spreadsheet exports) no longer corrupts the first header name; any `ValueError` while parsing (binary garbage) gives a clean error.
- Predict hero badge said "REAL FROZEN MODELS" even when none were loaded; it now reads "MODEL FILES NOT LOADED" in that case.
- `scipy` is imported directly but was undeclared; added to `requirements.txt`.
**Checked and found correct (no change):** feature path = training path (same `compact_events -> dedup_events -> window_table(K=7,H=30, session gap, payment codes excluded)`; window inclusive at exactly 7 d; eligibility counts all event types like training); no hard-coded metrics in `app/` or `app_support/`; no machine paths; all text I/O has `encoding=`; duplicates/out-of-order rows give identical features.
**New tests (`tests/test_release_hardening.py`, 30; plus the eligibility test no longer needs models):** loader failure modes (8 tamper cases), invalid probability, verifier logic (fixture models), CRLF-tolerant freeze hash, BOM/garbage/extra-column/float-timestamp uploads, window boundary, duplicates + shuffle invariance, non-finite features, missing frozen feature, Predict page with fixture models / scoring failure / no models, and a **real-data parity test**: 60 real EdNet sample students (local 3k cache) -> raw CSV strings -> upload path -> `prepare()` == `window_table()` on the cache (rtol 1e-9). Loader/page tests use tiny FIXTURE models trained on random numbers and test logic only; they are not evidence about the real frozen models.
**New command:** `.\tasks.ps1 verify [--out DIR] [--no-pytest] [--require-real-parity]` (`pipeline/verify_release.py`). Checks: freeze file == file hashed by the held-out test (CRLF-tolerant), test report vs freeze (primary, n, 68 features, 3 thresholds), feature path invariances, model files/hashes/load/feature order/thresholds, dashboard inference == direct inference for 3 synthetic students x 3 models, flags vs frozen thresholds, model-dependent pytest (fails if any model test is skipped), optional real-data parity. Verdict PASS 0 / FAIL 1 / INCOMPLETE 2. **On this laptop it returns INCOMPLETE (exit 2)**: freeze_file, report_consistency and feature_path PASS; the 4 model checks BLOCKED. That is the honest state until `models/final/` is present.
**Tests (laptop):** 114 passed, 7 skipped (6 need `models/final/`, 1 needs `EDNET_ZIP` + features). Was 83 / 8.
**Blockers that need the desktop (or `models/final/` copied):** (1) `.\tasks.ps1 verify --out reports\release_verification` -> expect PASS; (2) with `EDNET_ZIP` set, `verify --require-real-parity`; (3) a live click-through of Predict with real models; (4) review/commit the generated verification report if wanted. Review before remote synchronization.
**Not changed:** models, thresholds, metrics, splits, reports, test evaluation.
**Evidence-based completion: ~97%.** Remaining 3% = items (1)-(3) above, which can only be verified with the real binaries.

## Desktop release verification and final polish (2026-10-27, desktop; no retraining, no test rerun, nothing pushed)
**Verification of HEAD `2acee2e` with the real artifacts** (`models/final/`, `EDNET_ZIP=path/to/EdNet-KT4.zip`):
- `.\tasks.ps1 verify --require-real-parity`: **PASS, exit 0** (freeze file, report consistency, feature path, model files + load, inference match, sanity, 35 model tests, real-ZIP parity: 30 real train students reproduce stored features and predictions). Reports written to the session scratchpad, not the repo.
- Full pytest: **121 passed, 0 skipped** with the ZIP; 120 passed + 1 skipped (ZIP-only parity test) without it.
- Independent integrity check (own script, raw joblib, not the app loader): SHA-256 of the 3 files == manifest == freeze; each equals its ablation source; feature order (68, no payment) and thresholds (HGB 0.3512, RF 0.3885, LR 0.3575) equal freeze and test report; scikit-learn 1.9.1; **validation** split rescored (test rows filtered out first): PR-AUC/ROC-AUC reproduce the freeze to 1e-9; dashboard `predict_all` == raw `predict_proba` on 250 validation students x 3 models (max diff 5.6e-16, 0 flag mismatches); train/val/test user-id fingerprints equal the freeze.
- Real browser (headless Edge over DevTools, fresh server): **84/84 assertions** (87/87 after the polish below): all 5 pages, no Streamlit exception or uncaught JS error; synthetic steady 21% / fading 75% equal raw sklearn and are badged SYNTHETIC; 3 real train-split students scored 67% / 19% / 52% == stored-feature inference; payment events, post-day-7 events, row shuffling and a UTF-8 BOM leave the score unchanged; 9 bad uploads (seconds timestamps, extra column, unknown action, header only, empty, binary, plain text, 3 events, 1 active day) give clear errors/refusals and never a score. Only console noise: two 404s for `/predict/_stcore/host-config|health` on direct deep links (Streamlit frontend, not an app fault).
- 398 protected files (all `models/`, all `reports/` incl. `TEST_EVALUATED.json`, both feature tables, `config/default.yaml`) hashed before and after: **0 changed, 0 added, 0 removed.**
- Review note, not changed: the verifier's `inference_matches_direct` compares `predict_all` with `predict()`, and `predict_all` calls `predict()`, so on its own it cannot catch a scoring bug; the independent check above covers that.

**Final polish (source + tests only):**
1. Model Comparison table printed **"nan"** for Brier/ECE of the rule-based baselines (pandas turns a missing value into NaN, so the old `v is None` test never matched). New `theme.fmt_metric` (None or NaN -> "N/A", otherwise the value to 3 decimals) used in `app/views/models.py`; the caption now says "N/A for the rule-based baselines". Saved reports untouched; the baselines genuinely have no Brier/ECE in `metrics.json`.
2. PR-AUC chart legend showed a stray **"trace 0"**: the bar trace is now named and `showlegend=False` (`charts.metric_bars`); the legend lists only the no-skill line; every plotted value unchanged.
3. `verify_release.check_feature_path`: a synthetic student with no features (ineligible, or a variant that comes back without features) raised an `AttributeError`; new `_features` helper records "<what>: no features computed (<reasons>)", and any exception in the feature path becomes a FAIL with the exception type and message. The healthy path still PASSes.
4. **Tests:** new `tests/test_release_polish.py` (17 tests). Run against the pre-polish source, 14 fail and 3 (values preserved, chart without floor, healthy feature path) pass, so they are real regression tests. Full suite after the polish: **138 passed, 0 skipped** with the ZIP; 137 passed + 1 skipped without it. `verify --require-real-parity` is **PASS** again; browser 87/87 on a fresh server (table shows N/A, legend has no "trace" entry, screenshot checked).
5. Not changed: models, thresholds, splits, features, reports, held-out evaluation, any other UI.

**Servers (nothing was stopped; awaiting the owner's approval):** port 8501 = stale `streamlit run` (python3.13 PID 97600, launcher PID 49936, started 09:41, i.e. before today's hardening); 8502 = session verification server (PID 109188, launcher 114480); 8503 = server on the polished code (PID 111224, launcher 86712). For the demo: stop 8501 and 8502, keep or restart one server (`.\tasks.ps1 app`) on a fresh start.
**Remaining before the professor demo:** owner's timed rehearsal (10-12 min) with `docs/demo_guide.md`; stop the stale servers; review before remote synchronization; if demoing on another machine copy `models/final/` (needs scikit-learn 1.9.1, else the loader refuses by design). **Evidence-based completion: ~98%.**

### Completion estimate (verified items only; earlier estimate, superseded by the line above)
~92% (dashboard done and verified live; remaining ~8% = final documentation, demo rehearsal, clean-clone reliability check, push): Phases 0-6 incl. the frozen test evaluation and the dashboard are done and verified (cache, cohort lock, features, splits, 3 trained + frozen models, 51 tests, methodology). Remaining: one-time test evaluation + bootstrap vs recency + secondary cohort/sensitivity (~6%), Streamlit dashboard (~12%), final docs/results/hardening (~7%). Percentages are my weighting of the remaining work, not a measurement.

### Schedule (ahead of plan: Phase 3 finished Mon 26)
| Day | Goal |
|---|---|
| Tue 27 | Approve plan -> `phase4_train` + tests; baselines, three models on val; frozen thresholds |
| Wed 28 | Single test evaluation, bootstrap vs recency, secondary cohort, sensitivity; `metrics.json`; save model |
| Thu 29 | Dashboard (5 pages on real `metrics.json`, provenance badges, Predict page) |
| Fri 30 | Results/limitations docs, README run steps, tests, screenshots |
| Sat 31 | Rehearsal, buffer, final push |

### Next steps
1. Your approval of the training plan above (or edits).
2. Commit is local only; review before remote synchronization.
3. Efficiency rule kept: large steps run over cached shards in parallel with per-shard progress logs and resumable outputs.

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
- Timestamp clock is a **working assumption** (`timestamps_shared_clock: true`, status `working_assumption`), not an established fact; used only for the censoring guard (docs/methodology.md §3).
- Archive location is configured via $env:EDNET_ZIP; `.venv` created and tests pass here; derived data in `data/full`, `data/features` (git-ignored).
- No blockers. Risk is calendar time: 5 days left, models + dashboard + docs remain.
