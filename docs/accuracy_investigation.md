# Accuracy investigation (Phase 8A and 8B)

**Outcome:** the official model is unchanged: payment-free HistGradientBoosting, 68 features, frozen thresholds. Held-out test
accuracy is **0.710**. Two controlled follow-up experiments did not produce a meaningful improvement. Neither experiment touched the
held-out test split, and no official model, threshold, feature table, split or report was modified.

## Three kinds of evidence (do not mix them)
| Evidence | Data | Number | What it is |
|---|---|---|---|
| **Held-out test** (official) | primary test split, n = 7,071, evaluated once | accuracy **0.710**, recall 0.888, precision 0.629, F1 0.736, ROC-AUC 0.808, PR-AUC 0.750 | the only unbiased performance estimate for the frozen model |
| **Validation-only threshold sweep** (Phase 8A) | primary validation split, n = 7,071 | accuracy 0.711 at the frozen threshold, up to 0.735 at the best accuracy threshold (about 0.5); 0.726 if recall must stay >= 0.80 | optimistic: the threshold was chosen on the same split; not a test result |
| **Training-split cross-validation** (Phase 8B) | 32,997 training users, 5-fold, nested thresholds | accuracy about 0.73 for both configurations | development evidence only; not a held-out result |

The roughly 73% figures are validation or cross-validation numbers. No held-out test accuracy exists for any threshold other than
the frozen one, and none was computed.

## 1. Why the frozen model scores about 71% accuracy
The threshold (0.351) was chosen to maximise F1 on validation. F1 rewards catching inactive students, so the model flags 64% of
test students although 45.5% are inactive. The result is high recall (0.888) and many false alarms (1,689 false positives against
2,163 true negatives). Accuracy counts both kinds of error equally, so a recall-oriented operating point scores lower on accuracy. The
ranking quality is unchanged by this choice (ROC-AUC 0.808, against 0.767 for the recency baseline).

## 2. Phase 8A: validation-only threshold analysis
Frozen Logistic Regression, Random Forest and HistGradientBoosting were scored on the validation split (nothing was fitted) and
swept over thresholds 0.05-0.95.
- Best accuracy by threshold alone: LR 0.733, RF 0.734, HGB 0.735, at thresholds near 0.48-0.51. Choosing the threshold on one half of
  validation and scoring the other half gives about 0.733, so this is not much inflated by selection.
- Moving there raises accuracy by about 2.4 points and lowers recall from 0.867 to 0.738 (HGB), because fewer students are flagged
  (48% instead of 62%). Requiring recall >= 0.80 gives 0.726.
- Majority-class accuracy is 0.545. The payment-inclusive reference reaches at most 0.756 on validation, and it is not eligible as primary.
- Accuracy depends strongly on recency: about 0.86 for students seen within a day of the anchor, and about 0.64-0.65 for the 2-3 and 3-5 day bands.
- A rough yardstick suggests that 80% accuracy at this class balance needs a ranking quality (AUC) near 0.88, against 0.80 here.
  This is an approximation, not a proof; it only explains why threshold changes alone cannot get there.

## 3. Phase 8B: pace-relative features, 5-fold cross-validation
**Idea.** The 68 features describe how active a student was in week 1, but only crudely how a student's *current silence compares with
their own rhythm*. Eighteen features were added, all computed only from events at or before the anchor, relative to the student's own
first event and anchor, with payment events excluded as in the primary model:
- last-session size, duration and share of all events; hours between the last session's start and the anchor; gap before the last session;
- change between the two most recent sessions (events, minutes);
- current recency divided by the student's own mean and maximum session gap, whether recency exceeds the largest earlier gap, and
  recency relative to the mean gap between active days;
- recent (last 2 days) versus earlier activity rate;
- events per day for each of the last 7 days (days 1-6 before the anchor; day 0 already exists as `n_last24h`).

**Method.** Training split only (32,997 primary users; validation and test users were never loaded). Stratified 5-fold CV with one row
per user, identical folds for both configurations, HistGradientBoosting with the frozen hyperparameters and no tuning. Thresholds were
selected without bias: inside each outer fold, an inner 4-fold CV on the outer-training rows produced out-of-fold probabilities, the
threshold was chosen on those, and then applied to the outer test fold. Learned preprocessing (imputer) sits inside the model
pipeline, so it is fit on training rows only. The decision rule was fixed before running: the features count as an improvement only if
the mean accuracy gain at the selected threshold is at least +0.005, ROC-AUC gain at least +0.005, and both improve in at least 4 of 5 folds.

**Checks.** The new code reproduces five quantities of the stored 68-feature table exactly; five leakage and invariance tests pass
(rewriting or adding future events, per-user time shifts, row order, payment events, hand-checked values); shuffled labels give
ROC-AUC 0.49-0.50; no single new feature exceeds AUC 0.77 on its own.

**Result (pooled out-of-fold, thresholds chosen on inner folds).**
| | 68 features | 68 + 18 pace | mean paired change (SD over folds) |
|---|---|---|---|
| Accuracy, best-accuracy threshold | 0.7292 | 0.7297 | +0.0005 (0.0011); 4 of 5 folds up |
| Accuracy, recall >= 0.80 | 0.7262 | 0.7267 | +0.0006 (0.0013); 3 of 5 |
| Accuracy, max-F1 threshold (frozen rule) | 0.7103 | 0.7104 | +0.0001 (0.0085); 2 of 5 |
| ROC-AUC | 0.8065 | 0.8088 | +0.0024 (0.0007); 5 of 5 |
| PR-AUC | 0.7533 | 0.7585 | +0.0052 (0.0030); 5 of 5 |

The paired bootstrap 95% interval for the accuracy change at the best-accuracy threshold is -0.17 to +0.29 points (includes zero).
The ROC-AUC gain is statistically detectable (interval +0.0013 to +0.0034) but small, and most of it comes from one recency-like feature
(`last_session_start_hours_before_anchor`).

## 4. Why the improvement was insufficient and the model stays
The accuracy change is about a tenth of the pre-specified minimum and well inside fold-to-fold variation, so the rule was not met and the
investigation stopped, as planned, without further tuning. A new candidate would also require a second look at the test split for a gain
of roughly 0.002 AUC. The official model therefore stays unchanged, and its recall-oriented operating point is a deliberate, documented choice.

## 5. What this does and does not show
- It shows that, for this target and these engagement features, accuracy sits at about 71% (recall-oriented threshold) to about 73%
  (accuracy-oriented threshold), and that a reasonable set of rhythm-based features and threshold tuning do not change that materially.
- It does **not** show that 80% is impossible, and it does not show the labels are invalid. Other information (for example answer
  correctness, which the available files do not contain), a different target definition, or a different cohort could behave differently.
  Some students labelled inactive do return after the 30-day horizon, which makes the label an imperfect proxy for disengagement; that
  is a stated limitation, not a reason to discard the results.
- Limits of the experiments: cross-validation folds share training data, so fold-level spread understates uncertainty; hyperparameters were
  frozen from the 68-feature model, which slightly favours it; the 18 features were a single pre-chosen set, not an exhaustive search.

## Files
Experiment code and aggregate outputs: `experiments/phase8a_val_audit/` and `experiments/phase8b_pace_cv/` (see `experiments/README.md`).
