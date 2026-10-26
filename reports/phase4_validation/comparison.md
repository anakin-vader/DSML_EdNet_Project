# Phase 4 validation results (primary cohort; val n=7071, prevalence 0.455)

Hyperparameters and thresholds were selected on this same validation split, so these numbers are optimistic estimates; the held-out test split gives the unbiased figure.

Positive class = future inactivity. Thresholds maximise F1 on validation and are frozen.

| model | PR-AUC | ROC-AUC | threshold | precision | recall | F1 | accuracy | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| recency | 0.692 | 0.763 | 1.731 | 0.614 | 0.836 | 0.708 | 0.686 | - | - |
| low_recent_activity | 0.566 | 0.672 | -0.000 | 0.570 | 0.896 | 0.697 | 0.645 | - | - |
| logreg | 0.766 | 0.819 | 0.340 | 0.647 | 0.878 | 0.745 | 0.726 | 0.172 | 0.009 |
| random_forest | 0.772 | 0.822 | 0.412 | 0.683 | 0.823 | 0.746 | 0.745 | 0.171 | 0.018 |
| hist_gb | 0.776 | 0.825 | 0.395 | 0.676 | 0.837 | 0.748 | 0.743 | 0.169 | 0.015 |
| always_predict_inactive | 0.455 | 0.500 | - | 0.455 | 1.000 | 0.626 | 0.455 | - | - |
| majority_class_predict_active | 0.455 | 0.500 | - | 0.000 | 0.000 | 0.000 | 0.545 | - | - |

## Paired bootstrap vs recency (validation, 1000 resamples; informational)

| model | delta PR-AUC [95% CI] | delta ROC-AUC [95% CI] | delta F1 [95% CI] |
|---|---|---|---|
| logreg | +0.074 [+0.061, +0.087] | +0.056 [+0.049, +0.063] | +0.037 [+0.029, +0.044] |
| random_forest | +0.079 [+0.065, +0.093] | +0.059 [+0.052, +0.067] | +0.038 [+0.030, +0.047] |
| hist_gb | +0.084 [+0.070, +0.098] | +0.062 [+0.054, +0.070] | +0.040 [+0.032, +0.048] |
