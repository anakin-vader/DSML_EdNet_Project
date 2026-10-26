# Phase 5 HELD-OUT TEST evaluation: primary cohort, n=7071, prevalence 0.455

Frozen configuration evaluated once; no value was changed after seeing these results. Variant B reduces dependence on payment information; it does not prove fairness.

Positive class = future inactivity. Thresholds frozen on validation. Primary model: HistGradientBoosting (payment-free).

| model | PR-AUC | ROC-AUC | precision | recall | F1 | accuracy | balanced acc | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| hist_gb | 0.750 | 0.808 | 0.629 | 0.888 | 0.736 | 0.710 | 0.725 | 0.177 | 0.011 |
| random_forest | 0.747 | 0.806 | 0.645 | 0.852 | 0.734 | 0.719 | 0.730 | 0.178 | 0.018 |
| logreg | 0.728 | 0.801 | 0.633 | 0.870 | 0.733 | 0.711 | 0.724 | 0.180 | 0.013 |
| recency | 0.681 | 0.767 | 0.614 | 0.851 | 0.713 | 0.689 | 0.702 | - | - |
| low_recent_activity | 0.570 | 0.678 | 0.573 | 0.913 | 0.704 | 0.651 | 0.673 | - | - |
| always_predict_inactive | 0.455 | 0.500 | 0.455 | 1.000 | 0.626 | 0.455 | 0.500 | - | - |
| majority_class_predict_active | 0.455 | 0.500 | 0.000 | 0.000 | 0.000 | 0.545 | 0.500 | - | - |
| hist_gb__REFERENCE_72_features | 0.769 | 0.825 | 0.671 | 0.846 | 0.749 | 0.741 | 0.750 | 0.169 | 0.015 |
| random_forest__REFERENCE_72_features | 0.766 | 0.822 | 0.672 | 0.828 | 0.742 | 0.738 | 0.745 | 0.171 | 0.018 |
| logreg__REFERENCE_72_features | 0.758 | 0.819 | 0.644 | 0.885 | 0.746 | 0.725 | 0.738 | 0.172 | 0.012 |
| recency__REFERENCE_original | 0.691 | 0.768 | 0.615 | 0.847 | 0.713 | 0.689 | 0.702 | - | - |

## Paired bootstrap, 2000 resamples: payment-free models vs recency baseline (delta = model - recency)

| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |
|---|---|---|---|
| logreg | +0.046 [+0.034, +0.059] | +0.034 [+0.028, +0.040] | +0.020 [+0.012, +0.027] |
| random_forest | +0.065 [+0.050, +0.080] | +0.039 [+0.032, +0.046] | +0.021 [+0.014, +0.028] |
| hist_gb | +0.068 [+0.053, +0.083] | +0.041 [+0.034, +0.048] | +0.023 [+0.016, +0.029] |

## Paired bootstrap, 2000 resamples: among payment-free models (reference: HistGB) (delta = model - hist_gb)

| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |
|---|---|---|---|
| random_forest | -0.003 [-0.008, +0.002] (CI includes 0) | -0.002 [-0.004, +0.000] (CI includes 0) | -0.002 [-0.007, +0.003] (CI includes 0) |
| logreg | -0.022 [-0.032, -0.012] | -0.007 [-0.011, -0.004] | -0.003 [-0.008, +0.002] (CI includes 0) |

## Paired bootstrap, 2000 resamples: primary vs its 72-feature reference (reference: 72-feature HistGB) (delta = model - hist_gb__REFERENCE_72)

| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |
|---|---|---|---|
| hist_gb | -0.019 [-0.026, -0.012] | -0.017 [-0.021, -0.013] | -0.013 [-0.019, -0.006] |

Primary confusion matrix (tn/fp/fn/tp): 2163 / 1689 / 361 / 2858
