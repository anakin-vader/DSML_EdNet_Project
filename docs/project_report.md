# Early Student Disengagement and Dropout-Risk Prediction on EdNet-KT4 — Project Report

DS&ML end-semester project. Every figure below is copied from a saved, genuine run output in `reports/`
(`phase5_test/metrics.json` for held-out test results). Where a number is not in a report it is not claimed.
Companion documents: `methodology.md` (method detail and leakage controls), `results.md` (result tables),
`demo_guide.md` (how to present), `viva_qa.md` (likely questions).

## 1. Problem statement and objectives
Online learning platforms lose many students after a brief start. If an instructor could tell, after a student's first week,
who is likely to go silent, they could intervene early. EdNet has **no dropout labels**, so the project predicts a
behavioural proxy, **future inactivity**, and says so everywhere: it is *not* confirmed academic dropout.

Objectives
1. Define a leakage-safe, reproducible future-inactivity target and a sensible cohort from raw click-stream data.
2. Engineer early-behaviour features that use only the first week of a student's activity.
3. Train and compare Logistic Regression, Random Forest and Gradient Boosting against a simple recency baseline.
4. Evaluate honestly (validation for choices, one held-out test run, paired bootstrap against the baseline).
5. Examine reliance on payment information (ablation) and what it means for fairness.
6. Present everything in a Streamlit dashboard whose numbers come only from saved reports and frozen models.

## 2. Dataset: EdNet-KT4
EdNet, provided by Riiid AI Research, is a large click-stream log from the Santa TOEIC learning app. KT4 is the most detailed
level: one CSV per student, one row per interaction. Dataset source: [official EdNet repository](https://github.com/riiid/ednet),
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Cite Choi et al. (2020), *EdNet: A Large-Scale Hierarchical
Dataset in Education*, AIED 2020 ([arXiv:1912.03072](https://arxiv.org/abs/1912.03072)). The preprocessing below describes this
project’s transformations of KT4.

| Column | Meaning |
|---|---|
| `timestamp` | event time, epoch milliseconds (shifted by the dataset authors) |
| `action_type` | 13 values: enter, respond, submit, erase_choice, undo_erase_choice, play/pause_audio, play/pause_video, pay, refund, enroll_coupon, quit |
| `item_id` | question / bundle / lecture / explanation / payment id |
| `cursor_time`, `user_answer` | present only for some action types (structural, not corruption) |
| `source` | where the item came from (diagnosis, sprint, my_note, archive, review_quiz, tutor, adaptive_offer, review) |
| `platform` | mobile or web |

Verified on the full archive (`reports/phase1_full/verification.json`): 297,915 students, 131,441,538 events, ZIP CRC
clean, no bad timestamps, no unseen vocabulary values. The archive is streamed from the ZIP and never extracted.
Activity is extremely heavy-tailed: the median student has 31 events and spans about five minutes; most students use the
app in a single sitting. The contents file (correct answers) is not part of KT4, so **answer correctness is not available**
and the features describe engagement, not knowledge.

## 3. Data preprocessing
- Schema/vocabulary check, integrity check (sorted timestamps, parseable rows), then a compact per-event cache (user,
  time, action, source, platform codes) in Parquet shards (0.88 GB, git-ignored).
- **Exact duplicate rows** (461,237 = 0.35%) are dropped before feature construction; this changes no label or
  active-day count.
- Missing values are structural (e.g. `user_answer` exists only for answer actions), so nothing is imputed; the pipeline still
  contains an imputer fitted on train only as a safeguard.
- Timestamps are shifted by the authors. A shared calendar is only a **documented working assumption**, used solely for the
  right-censoring guard. All features use time relative to the student's own first event; no calendar or hour-of-day feature
  exists and there is no temporal holdout.

## 4. Target and cohort (locked from descriptive analysis, not model scores)
- `anchor = first_event + K`, K = 7 days. Target = **1 if the student has no event in `(anchor, anchor + H]`**, H = 30 days.
- **Primary cohort:** at least 5 events and at least 2 distinct active days within the first 7 days, with enough follow-up
  (censoring guard `anchor + H <= data_end - 7 d`). Funnel: 297,915 → 288,322 (≥5 events) → 50,017 (≥2 active days) →
  **47,139** (follow-up available). Class balance: 21,461 future-inactive (45.5%) vs 25,678 active.
- **Why this cohort:** the all-eligible cohort is 86% "inactive", so always predicting inactive already scores F1 ≈ 0.93 and a
  model could look good for no reason. Requiring a second active day gives a balanced, meaningful task. The price: results
  describe *engaged-but-fragile* learners, not one-session users.
- 13.3% of future-inactive students return after the 30-day horizon, so the label is a lower-bound proxy.

## 5. Feature engineering
72 features per student from the first 7 days only (`ts <= anchor`): volume and intensity; recency and trend (last 24 h/72 h,
first vs second half); per-day structure and gaps between active days; sessions (30-minute gap rule); action-type, source,
platform and item-type counts and shares; ratios such as respond/enter, submit/enter, quit/enter; content breadth (distinct
items, questions, lectures, revisit ratio). The final models use **68** of them: the four payment counts are dropped and
payment events are removed from every other feature (Section 8). The labels' inputs live in a separate table so they can
never enter the features. Tests perturb the future, shift users in time, shuffle rows and re-shard to prove features do
not change.

## 6. Models
| Model | Preprocessing | Frozen settings (chosen on validation grids) |
|---|---|---|
| Logistic Regression | log1p on 44 skewed columns, standard scaling (fit on train) | L2, C = 0.01 |
| Random Forest | none needed | 300 trees, max depth 16, min leaf 20 |
| Gradient Boosting (sklearn `HistGradientBoostingClassifier`) | none needed | learning rate 0.05, 31 leaves, early stopping on a train-internal 10% |

Baselines (fit nothing but a threshold): **recency** (days since the last event at day 7; the main yardstick),
low-recent-activity, always-predict-inactive, majority-class. Small bounded grids were fixed before fitting; they were flat
(PR-AUC spread ≤ 0.005 per model), so tuning mattered little.

## 7. Training, validation and testing methodology
- **User-level split**, one row per student, stratified on the label: train 32,997 / validation 7,071 / test 7,071 (70/15/15,
  seed 42). Split fingerprints (SHA-256 of user ids) are recorded in `reports/phase4_validation/frozen_final.json`.
- Models fit on **train only**. Hyperparameters and the decision threshold (maximum F1) chosen on **validation**.
- The final configuration (features, models, thresholds, SHA-256 of every model file) was **frozen and committed before the
  test split was touched** (commit 82f4686). The test split was then evaluated **once**; a lock file
  (`reports/phase5_test/TEST_EVALUATED.json`) blocks reruns and no `--force` option exists.
- Comparison with the baseline uses a **paired bootstrap** (2,000 resamples, same students for every model).
- Integrity checks: train/val disjoint; double label-permutation gives AUC ≈ 0.5 (no leakage signal); reload in a fresh process
  reproduces predictions; single-feature scan found nothing stronger than the recency baseline.

## 8. Payment ablation
`pay`, `refund` and `enroll_coupon` events are commercial status, not learning behaviour; 28% of the cohort pays in week 1 (84% of
payers on day 0) and payers go inactive 23% vs 54% for non-payers. Validation ablation (`reports/phase4a_payment_ablation/`):
dropping the four payment columns costs 0.008–0.018 PR-AUC; removing payment events from all features costs 0.023–0.033. Every
payment-free model still beats the payment-free recency baseline with CIs excluding zero. The project owner therefore chose
the **payment-free (68-feature) HistGradientBoosting model as primary**; the 72-feature models are kept only as labelled references.

## 9. Final evaluation (held-out test, n = 7,071, 45.5% future-inactive; evaluated once)
| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| **HistGradientBoosting (primary)** | **0.750** | **0.808** | 0.629 | 0.888 | 0.736 | 0.710 | 0.177 | 0.011 |
| Random Forest | 0.747 | 0.806 | 0.645 | 0.852 | 0.734 | 0.719 | 0.178 | 0.018 |
| Logistic Regression | 0.728 | 0.801 | 0.633 | 0.870 | 0.733 | 0.711 | 0.180 | 0.013 |
| Recency baseline | 0.681 | 0.767 | 0.614 | 0.851 | 0.713 | 0.689 | – | – |
| Always predict inactive | 0.455 | 0.500 | 0.455 | 1.000 | 0.626 | 0.455 | – | – |

Primary confusion matrix (TN/FP/FN/TP): 2,163 / 1,689 / 361 / 2,858; the frozen threshold (0.351) flags 64% of students.
Reference 72-feature HGB: PR-AUC 0.769, ROC-AUC 0.825, F1 0.749.

## 10. Model comparison
- All three ML models beat recency; paired-bootstrap deltas for the primary model: PR-AUC +0.068 [0.053, 0.083], ROC-AUC +0.041
  [0.034, 0.048], F1 +0.023 [0.016, 0.029]. Random Forest and HistGradientBoosting are statistically indistinguishable; Logistic
  Regression is lower (ΔPR-AUC −0.022 [−0.032, −0.012]) but the simplest to explain.
- Validation and test agree (PR-AUC 0.748 → 0.750): no optimism gap. All models are well calibrated (ECE ≤ 0.018).
- **Honest reading:** the gain over a one-feature rule is real but modest (+0.02 F1). The value is better *ranking* of who is
  at risk. Strongest drivers are learning behaviours: recency, active minutes, distinct items, gaps between sessions, active days.
- The threshold is a policy choice: flagging fewer students raises precision and lowers recall (see the dashboard slider/table).

## 11. Fairness considerations
Payment status plausibly proxies socioeconomic circumstances. The payment-aware 72-feature model flagged 20% of payers vs 70%
of non-payers (validation) and, on the test set, detected only 49% of the payers who did go inactive. The payment-free primary model on the test set flags 46%
vs 71%, with recall 81% vs 90% and precision 0.41 vs 0.69; it over-predicts payers' inactivity (0.33 predicted vs 0.23 observed).
So removing payment **reduces but does not remove** the disparity, and it does **not prove fairness**. No other attributes
(country, age, gender, device) are available, so no wider audit was possible.

### Accuracy investigation (Phase 8, after the freeze)
The frozen primary model scores 0.710 test accuracy because its max-F1 threshold favours recall (0.888). A validation-only sweep
reached about 0.735 validation accuracy near threshold 0.5 (recall about 0.74), and a 5-fold training-split cross-validation of 18
extra pace-relative features changed accuracy by +0.0005 and ROC-AUC by +0.002, below the pre-specified minimum. The official model was
kept unchanged. These figures are validation or cross-validation numbers, not held-out test results. Details: `docs/accuracy_investigation.md`.

## 12. Limitations
- Target is future inactivity, not dropout; 13% of "inactive" students return later.
- Cohort conditioned on a second active day in week 1; not representative of single-session users.
- Engagement-only features (no correctness); single platform and period; no causal claims.
- Timestamp calendar is a working assumption (bounded effect on the censoring guard: ≤ 0.3 pt in the positive rate).
- Secondary-cohort models and K/H sensitivity experiments were not run (deferred for time); K/H were locked from descriptive
  analysis, and the descriptive grid is in `reports/phase2_full/`.
- Test-set ROC/PR curves are not shown: per-student test scores were deliberately not stored and the test set is not re-scored.
- The Predict page needs the git-ignored model files from the desktop machine.

## 13. Streamlit dashboard workflow
`.\tasks.ps1 app` → http://localhost:8501. Five pages: **Overview** (problem, funnel, class balance, headline result);
**Student Engagement Analytics** (population, eligibility and K/H grid, behaviour of the primary cohort — training split only);
**Model Comparison** (test/validation switch with provenance badges, metric table, bootstrap forest, confusion matrices,
calibration, threshold trade-off); **Fairness & Limitations** (ablation, payer vs non-payer, false alarms, what is *not* shown);
**Student Risk Prediction** (upload one student's KT4 CSV or a badged synthetic demo → eligibility check → same feature path
as training → three frozen models, each with its frozen threshold). Uploads are processed in memory only. If the model files are
missing the page says so and shows no prediction; the other four pages work from the reports alone.

## 14. Reproducibility
Python ≥ 3.11, seeds from `config/default.yaml`, user-level splits fingerprinted, model files hash-checked on load. 83 tests
pass without data (8 skip when git-ignored models / the ZIP are unavailable). See the README for desktop and laptop setup.
