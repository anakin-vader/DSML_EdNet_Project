# Methodology

Early student disengagement prediction on EdNet-KT4. Numbers below come from `reports/phase1_full/`,
`reports/phase2_full/` and `reports/phase3_features/`; nothing here is a model result.

## 1. What is predicted
EdNet has **no dropout labels**. The target is **future inactivity**: a student has *no learning event* in
`(anchor, anchor + H]`, where `anchor = first_event + K days`. It is a behavioural proxy for disengagement. It is **not**
confirmed academic dropout: a student may return after the horizon (13.3% of future-inactive users in the primary
cohort do, a lower bound) or may have finished learning elsewhere.

## 2. Locked configuration
K = 7 days (observation window), H = 30 days (horizon), at least m = 5 events and at least 2 distinct active days in the
window (active day = `floor((ts - first_event) / 1 day)`). Chosen from descriptive criteria on the full archive
(class balance, label validity, cohort size, censoring loss), never from model test performance.

| Cohort | Role | Eligible | Future-inactive |
|---|---|---|---|
| Primary: >=5 events and >=2 active days in the first 7 days | main analysis | 47,139 | 45.5% |
| Secondary: >=5 events in the first 7 days | comparison | 267,645 | 86.4% |

Funnel (primary): 297,915 users -> 9,593 with <5 window events -> 238,305 with a single active day -> 2,878 without
enough follow-up -> 47,139. The secondary cohort is degenerate (always predicting "inactive" already gives F1 ~ 0.93), so it
is judged by PR-AUC against its prevalence floor and against the always-positive F1, never by accuracy.
Limitation: the primary cohort is conditioned on the student having returned on a second day within a week, so results
describe *engaged-but-fragile* learners, not all users.

## 3. Timestamp assumption and its limits
EdNet's authors state that timestamps are shifted; the scope of the shift is not specified. Supporting evidence for a
common calendar: no event before the documented start (2018-08-27), 42 first events on that day, a sharp common data end
(daily events ~360 k until 2019-11-23, 64 k on 2019-11-27, then a few dozen per day), and shared diurnal (peak/trough
9.5x) and weekday cycles. This is **supportive, not conclusive** (a whole-day or whole-week offset per user cannot be
excluded). It is therefore a **working assumption** (`timestamps_shared_clock: true`, `shared_clock_status:
working_assumption`) and is used for exactly one thing: the **right-censoring guard**. A user is excluded when
`anchor + H > data_max - 7 days`; data_max is 2019-12-01 (a few stray events; the effective end is 2019-11-27), so the
guard cuts off at 2019-11-24, inside the fully observed range.
Safeguards that stay in force:
- All features and labels use time **relative to the user's own first event**; per-user constant shifts change nothing
  (tested). No hour-of-day, weekday, month or other calendar feature is built.
- No temporal (calendar) holdout; splits are by user.
- Sensitivity checks of the positive rate to the guard (`reports/phase2_full/pilot.json`): changes are <= 0.3 pt across
  margins 0-30 days and +0.8 pt with no guard at all. If the assumption were wrong the effect is bounded by this range for
  the censoring decision only.

## 4. Leakage controls
- One row per user; **user-level** train/val/test (70/15/15, seed 42), stratified on the label and nested across cohorts
  (a user has one split; primary users keep it in the secondary cohort).
- Features use only events with `ts <= anchor`; the label inputs (`n_future`, `n_after`) live in a separate table
  (`cohort.parquet`) and are never in the feature table. Tests perturb the future, shift users in time, shuffle rows and
  re-shard to confirm features do not change.
- Preprocessing (scaling, imputation if any) is fit on train only; hyperparameters and the decision threshold are chosen
  on validation; the test split is evaluated once.
- Exact duplicate rows (0.35% of events) are dropped before feature construction; this changes no label or active-day
  count.
- Always compared with the recency baseline (days since the last event at the anchor) using a paired bootstrap.

## 5. Features (72, per user, window only)
Volume and intensity; recency and trend (first vs second half, last 24 h / 72 h); per-day structure (events per active day,
largest day, gaps between active days); sessions (30-minute gap rule: count, length, events per session, first session,
inter-session gaps, active minutes); interaction types (counts and shares of the 13 action types, source mix, platform mix,
item-type mix, respond/submit/quit/erase ratios); content breadth (distinct items, questions, lectures, revisit ratio).
Not available: answer correctness (the contents file with correct answers is not part of KT4), so features are
engagement-only.

## 5a. Payment information: ablation, relevance and fairness
`pay`, `refund` and `enroll_coupon` events are commercial status, not learning behaviour. Four features count them
(`n_pay`, `n_refund`, `n_enroll_coupon`, `n_payment_events`), and payment events also feed many other features
(event counts, shares, recency, sessions). Descriptively, 27.8% of validation students pay within the first week; 69% of
payers do so at their very first event and 84% on day 0, so payment is largely an onboarding-time status. Payers go
inactive 22.1% of the time against 54.5% for non-payers, and the gap persists within every recency band.
`reports/phase4a_payment_ablation/` quantifies the dependence (validation only): dropping the four columns costs
0.008-0.018 PR-AUC; removing payment events from every feature costs 0.023-0.033 PR-AUC, yet every payment-free model still
beats a payment-free recency baseline with confidence intervals excluding zero.
Educational relevance: an instructor cannot act on payment status, and a model that leans on it mostly says "non-payers
are at risk". Fairness: payment is plausibly a proxy for socioeconomic circumstances. With payment features the model
flags 70% of non-payers but 20% of payers, and detects only 49% of payers who do go inactive (89% for non-payers); without
payment events the gap narrows (recall 77% vs 88%). Group-wise calibration shows the same pattern. These are
validation-set descriptions on one platform, not a fairness audit, and no causal claim is made.

## 6. Data handling
The archive is streamed from the ZIP into a compact Parquet event cache (0.88 GB, git-ignored). The pipeline validates the schema, normalises event categories, removes exact duplicate events and builds features in one parallel pass with resumable shards (~20 s). The relative-time feature and cohort transformations, train/validation/test protocol and payment-event ablation are documented above.

The original dataset is [EdNet-KT4 by Riiid AI Research](https://github.com/riiid/ednet), licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); the research citation is in the [README](../README.md#data-provenance-and-licence). The public repository distributes only reviewed aggregate outputs and synthetic demonstration/test inputs. The archive, event cache, user-level cohort and feature tables, individual predictions and model weights remain local.
