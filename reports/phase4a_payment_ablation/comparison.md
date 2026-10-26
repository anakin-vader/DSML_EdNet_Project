# Phase 4A payment ablation (validation split only)

Validation-only comparison; variant thresholds are their own max-F1 on validation and are NOT frozen. Test split untouched.

Direct payment features removed: n_pay, n_refund, n_enroll_coupon, n_payment_events (72 -> 68 features).

| model | variant | PR-AUC | ROC-AUC | precision | recall | F1 | Brier | ECE | dPR-AUC vs original [95% CI] | dROC-AUC vs original [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| logreg | original (72) | 0.766 | 0.819 | 0.647 | 0.878 | 0.745 | 0.172 | 0.009 | - | - |
| logreg | A: 4 columns dropped (68) | 0.748 | 0.807 | 0.636 | 0.876 | 0.737 | 0.178 | 0.011 | -0.0175 [-0.0237, -0.0117] | -0.0121 [-0.0154, -0.0091] |
| logreg | B: payment events removed (68) | 0.733 | 0.799 | 0.636 | 0.853 | 0.729 | 0.181 | 0.017 | -0.0329 [-0.0421, -0.0242] | -0.0202 [-0.0244, -0.0162] |
| random_forest | original (72) | 0.772 | 0.822 | 0.683 | 0.823 | 0.746 | 0.171 | 0.018 | - | - |
| random_forest | A: 4 columns dropped (68) | 0.763 | 0.814 | 0.665 | 0.834 | 0.740 | 0.175 | 0.014 | -0.0082 [-0.0113, -0.0054] | -0.0077 [-0.0096, -0.0057] |
| random_forest | B: payment events removed (68) | 0.748 | 0.804 | 0.650 | 0.838 | 0.733 | 0.179 | 0.012 | -0.0233 [-0.0296, -0.0175] | -0.0185 [-0.0221, -0.0147] |
| hist_gb | original (72) | 0.776 | 0.825 | 0.676 | 0.837 | 0.748 | 0.169 | 0.015 | - | - |
| hist_gb | A: 4 columns dropped (68) | 0.768 | 0.817 | 0.652 | 0.862 | 0.742 | 0.173 | 0.010 | -0.0079 [-0.0130, -0.0029] | -0.0081 [-0.0109, -0.0054] |
| hist_gb | B: payment events removed (68) | 0.748 | 0.804 | 0.633 | 0.867 | 0.732 | 0.179 | 0.010 | -0.0275 [-0.0351, -0.0199] | -0.0206 [-0.0250, -0.0162] |
| baseline | recency (original) | 0.692 | 0.763 | 0.614 | 0.836 | 0.708 | - | - | - | - |
| baseline | recency on learning events only | 0.684 | 0.761 | 0.612 | 0.839 | 0.708 | - | - | - | - |

## Payers vs non-payers (validation; payers 27.8%, inactive 22.1% vs 54.5%)

| model | group | n | flagged | precision | recall | within-group ROC-AUC | mean predicted |
|---|---|---|---|---|---|---|---|
| hist_gb | payers | 1964 | 0.202 | 0.543 | 0.494 | 0.801 | 0.231 |
| hist_gb | non_payers | 5107 | 0.703 | 0.691 | 0.891 | 0.791 | 0.538 |
| hist_gb__B_payment_events_removed | payers | 1964 | 0.433 | 0.393 | 0.768 | 0.764 | 0.323 |
| hist_gb__B_payment_events_removed | non_payers | 5107 | 0.697 | 0.690 | 0.883 | 0.788 | 0.504 |
| recency | payers | 1964 | 0.473 | 0.360 | 0.768 | 0.746 | nan |
| recency | non_payers | 5107 | 0.676 | 0.683 | 0.846 | 0.753 | nan |
| recency_B | payers | 1964 | 0.491 | 0.359 | 0.795 | 0.764 | nan |
| recency_B | non_payers | 5107 | 0.676 | 0.683 | 0.846 | 0.753 | nan |
