# Results

All numbers come from `reports/phase5_test/metrics.json` (held-out test, evaluated once from the configuration frozen in
`reports/phase4_validation/frozen_final.json`) and the validation-stage reports named below. Target: **future inactivity**
(no event in the 30 days after day 7), not confirmed dropout. Primary cohort: first-week students with at least 5 events on
at least 2 active days; test split n = 7,071 (45.5% future-inactive).

## Held-out test results (payment-free models, thresholds frozen on validation)
| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Brier | ECE |
|---|---|---|---|---|---|---|---|---|
| **HistGradientBoosting (primary)** | **0.750** | **0.808** | 0.629 | 0.888 | 0.736 | 0.710 | 0.177 | 0.011 |
| Random Forest | 0.747 | 0.806 | 0.645 | 0.852 | 0.734 | 0.719 | 0.178 | 0.018 |
| Logistic Regression | 0.728 | 0.801 | 0.633 | 0.870 | 0.733 | 0.711 | 0.180 | 0.013 |
| Recency baseline | 0.681 | 0.767 | 0.614 | 0.851 | 0.713 | 0.689 | - | - |
| Low recent activity | 0.570 | 0.678 | 0.573 | 0.913 | 0.704 | 0.651 | - | - |
| Always predict inactive | 0.455 | 0.500 | 0.455 | 1.000 | 0.626 | 0.455 | - | - |
| Majority class (predict active) | 0.455 | 0.500 | 0 | 0 | 0 | 0.545 | - | - |

Primary confusion matrix (tn / fp / fn / tp): 2,163 / 1,689 / 361 / 2,858. The frozen threshold flags 64% of students.

## Does machine learning beat the recency baseline?
Yes, modestly. Paired bootstrap (2,000 resamples, same students for every model), delta vs recency:
HistGradientBoosting PR-AUC +0.068 [+0.053, +0.083], ROC-AUC +0.041 [+0.034, +0.048], F1 +0.023 [+0.016, +0.029];
Random Forest +0.065 / +0.039 / +0.021; Logistic Regression +0.046 / +0.034 / +0.020. All intervals exclude zero.
Random Forest and HistGradientBoosting are statistically indistinguishable (delta PR-AUC -0.003, CI includes 0);
Logistic Regression is lower on PR-AUC (-0.022 [-0.032, -0.012]). The F1 gain over a one-feature rule is small
(+0.02), so the practical value is better ranking of who is at risk, not a different decision for most students.
Validation and test agree (PR-AUC 0.748 vs 0.750 for the primary model), so selection on validation did not inflate the
estimate noticeably.

## Trade-off against the payment-aware reference models
The original 72-feature models (pre-specified references; they did not influence model selection) score higher:
HistGradientBoosting PR-AUC 0.769, ROC-AUC 0.825, F1 0.749. The primary payment-free model gives up
0.019 PR-AUC [0.012, 0.026] and 0.013 F1 [0.006, 0.019]. We chose the payment-free model because payment is an onboarding-time
commercial status that an instructor cannot act on and that plausibly proxies socioeconomic circumstances (see
`docs/methodology.md` section 5a).

## Accuracy investigation (not a new result)
Test accuracy of the frozen primary model is 0.710 because its threshold favours recall (0.888). Two follow-ups were run without
touching the test split and without changing any official artifact: a validation-only threshold sweep (best validation accuracy about
0.735 at a threshold near 0.5, with recall about 0.74) and a 5-fold cross-validation on the training split comparing the 68 features with
68 + 18 pace-relative features (accuracy about 0.73 for both, ROC-AUC +0.002, accuracy change +0.0005, below the pre-specified
+0.005). These are validation and training-split numbers, not held-out test results. See `docs/accuracy_investigation.md`.

## Fairness and limitations
- **Removing payment information does not prove fairness.** On the test split payers (28%) are inactive 23.2% of the time,
  non-payers 54.3%. The primary model flags 46% of payers and 71% of non-payers, with recall for truly inactive students of
  81% (payers) versus 90% (non-payers) and precision 0.41 versus 0.69; it over-predicts inactivity for payers (mean
  predicted 0.33 vs observed 0.23). The 72-feature reference detects only 49% of inactive payers, so payment-free is
  clearly better on that axis, but the gaps remain. Other groups (country, age, device) are not available or not audited.
- **Target:** future inactivity within 30 days, not dropout; 13% of future-inactive students return later (a lower bound).
- **Cohort:** conditioned on a second active day within the first week; results do not describe single-session users.
  A secondary all-eligible cohort (86% inactive) is degenerate and has not been modelled yet.
- **Timestamps:** shifted by the dataset authors; a shared calendar is a working assumption used only for the right-censoring
  guard. Features use within-user relative time.
- **Features:** engagement-only (no answer correctness); a single platform and period; no causal claims.
- **Not done:** secondary-cohort models and K/H sensitivity experiments (deferred for time; if performed they need their own
  train/validation/test protocol).
